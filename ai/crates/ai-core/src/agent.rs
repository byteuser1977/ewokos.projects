//! AgentLoop (§4.2): max_steps defaults to 4, the tool loop terminates in a controlled way, and all events are written to the session.

use crate::context::Context;
use crate::http::HttpClient;
use crate::llm::{LlmAdapter, LlmEvent};
use crate::platform::Platform;
use crate::session::{Session, SessionEvent};
use crate::tools::{parse_tool_args, ToolPolicy, ToolOutput};
use crate::types::{AgentOptions, AiError, Message};
use alloc::string::{String, ToString};
use alloc::vec::Vec;

const MAX_TOOL_CALLS_PER_STEP: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// The model returned plain text (no tool_calls).
    FinalAnswer,
    /// The shell proposal passed the guardrail and the proposal tool executed; the proposal was recorded and this turn ends.
    ShellProposal,
    /// The shell proposal was rejected by the guardrail; the rejection reason was recorded and this turn ends (no infinite loop).
    GuardRejected,
    /// Reached `max_steps` while the tool loop was still running; aborted.
    MaxSteps,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AgentOutcome {
    pub answer: String,
    pub proposal: Option<String>,
    pub steps: usize,
    pub stop_reason: StopReason,
}

/// Lifecycle events exposed by `AgentLoop` for optional interactive progress rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentEvent {
    /// A model completion request is about to start.
    ModelStarted { step: usize, max_steps: usize },
    /// A model reasoning fragment arrived (or was produced by a non-streaming/mock adapter).
    ReasoningDelta(String),
    /// The model response for the current step completed.
    ModelFinished,
    /// A tool call is about to run through the fixed guardrail pipeline (shell only records a proposal).
    ToolStarted { name: String, arguments: String },
    /// A tool call through the pipeline finished.
    ToolFinished { name: String, is_error: bool, output_bytes: usize },
}

/// Observer for agent progress; callbacks must never execute commands or mutate session history.
pub trait AgentObserver {
    /// Whether the observer wants streaming notifications (false avoids incremental SSE overhead).
    fn enabled(&self) -> bool {
        true
    }

    /// Receives one agent lifecycle event; `p` is only provided for platform clock/stderr access.
    fn on_event(&mut self, p: &mut dyn Platform, event: &AgentEvent);
}

struct NoopObserver;

impl AgentObserver for NoopObserver {
    fn enabled(&self) -> bool {
        false
    }

    fn on_event(&mut self, _p: &mut dyn Platform, _event: &AgentEvent) {}
}

pub struct AgentLoop {
    pub max_steps: usize,
    pub options: AgentOptions,
}

impl AgentLoop {
    pub fn new(mut options: AgentOptions) -> Self {
        if options.max_steps == 0 {
            options.max_steps = 4;
        }
        Self {
            max_steps: options.max_steps,
            options,
        }
    }

    /// Run one agent turn without progress notifications.
    pub fn run(
        &self,
        ctx: &Context,
        p: &mut dyn Platform,
        http: &mut dyn HttpClient,
        adapter: &mut dyn LlmAdapter,
        session: &mut Session,
        prompt: &str,
    ) -> Result<AgentOutcome, AiError> {
        self.run_with_observer(
            ctx,
            p,
            http,
            adapter,
            session,
            prompt,
            &mut NoopObserver,
        )
    }

    /// Run one agent turn and report model/tool lifecycle events to `observer`.
    #[allow(clippy::too_many_arguments)] // Mirrors `run` parameter list while keeping the public `run` signature unchanged.
    pub fn run_with_observer(
        &self,
        ctx: &Context,
        p: &mut dyn Platform,
        http: &mut dyn HttpClient,
        adapter: &mut dyn LlmAdapter,
        session: &mut Session,
        prompt: &str,
        observer: &mut dyn AgentObserver,
    ) -> Result<AgentOutcome, AiError> {
        let user_ev = SessionEvent::User {
            ts: p.time_ms(),
            text: prompt.to_string(),
        };
        if let Err(e) = session.append(p, user_ev) {
            let _ = p.write_stderr(alloc::format!("ai: warning: {}\n", e).as_bytes());
        }

        let policy = ToolPolicy::from(&ctx.config);
        let tool_specs = ctx.tools.specs();

        for step in 0..self.max_steps {
            let mut req_messages: Vec<Message> =
                alloc::vec![Message::system_msg(&ctx.system_prompt_text())];
            req_messages.extend(session.derive_messages());

            if observer.enabled() {
                observer.on_event(
                    p,
                    &AgentEvent::ModelStarted {
                        step: step + 1,
                        max_steps: self.max_steps,
                    },
                );
            }
            let resp = if observer.enabled() {
                let mut forward = |event: LlmEvent| match event {
                    LlmEvent::ReasoningDelta(text) => {
                        observer.on_event(p, &AgentEvent::ReasoningDelta(text));
                    }
                };
                adapter.complete_with_events(
                    http,
                    &req_messages,
                    &tool_specs,
                    &self.options,
                    &mut forward,
                )?
            } else {
                adapter.complete(http, &req_messages, &tool_specs, &self.options)?
            };
            if observer.enabled() {
                observer.on_event(p, &AgentEvent::ModelFinished);
            }

            let assistant_ev = SessionEvent::Assistant {
                ts: p.time_ms(),
                content: resp.content.clone(),
                reasoning: resp.reasoning.clone(),
                tool_calls: resp.tool_calls.clone(),
            };
            if let Err(e) = session.append(p, assistant_ev) {
                let _ = p.write_stderr(alloc::format!("ai: warning: {}\n", e).as_bytes());
            }

            if resp.tool_calls.is_empty() {
                let answer = if resp.content.trim().is_empty() {
                    "(model returned no text content)".to_string()
                } else {
                    resp.content
                };
                return Ok(AgentOutcome {
                    answer,
                    proposal: None,
                    steps: step + 1,
                    stop_reason: StopReason::FinalAnswer,
                });
            }

            let n_calls = resp.tool_calls.len();
            let mut answered = alloc::vec![false; n_calls];

            // Process tool calls in order: read-only tools are executed and their results fed back to continue; the shell tool decides whether to end this turn based on the guardrail result
            for (i, tc) in resp.tool_calls.iter().enumerate() {
                if i >= MAX_TOOL_CALLS_PER_STEP {
                    break;
                }
                if observer.enabled() {
                    observer.on_event(
                        p,
                        &AgentEvent::ToolStarted {
                            name: tc.name.clone(),
                            arguments: tc.arguments.clone(),
                        },
                    );
                }
                let out: ToolOutput = match parse_tool_args(&tc.arguments) {
                    Ok(args_json) => ctx.tools.execute_pipeline(&tc.name, &args_json, p, &policy),
                    Err(e) => ToolOutput::err(e.message().to_string()),
                };
                if observer.enabled() {
                    let tool_failed = if tc.name == "shell" {
                        out.is_error || out.proposal.is_none()
                    } else {
                        out.is_error
                    };
                    observer.on_event(
                        p,
                        &AgentEvent::ToolFinished {
                            name: tc.name.clone(),
                            is_error: tool_failed,
                            output_bytes: out.content.len(),
                        },
                    );
                }

                if tc.name == "shell" {
                    // Record the tool result for the current shell call
                    let content_for_session = if out.proposal.is_some() {
                        alloc::format!("Command proposal recorded; pending user confirmation in the shell before execution: {}", out.content)
                    } else {
                        out.content.clone()
                    };
                    let is_err = out.is_error || out.proposal.is_none();
                    self.push_tool_result(
                        p,
                        session,
                        &tc.id,
                        &tc.name,
                        content_for_session,
                        is_err,
                    );
                    answered[i] = true;

                    // Fill ToolResult for the remaining unanswered tool_calls in this turn to keep subsequent message sequences valid
                    self.fill_unanswered(p, session, &resp.tool_calls, &mut answered);

                    if let Some(cmd) = out.proposal {
                        if !out.is_error && !cmd.trim().is_empty() {
                            let answer = if resp.content.trim().is_empty() {
                                alloc::format!("Suggested command: {}", cmd)
                            } else {
                                resp.content
                            };
                            return Ok(AgentOutcome {
                                answer,
                                proposal: Some(cmd),
                                steps: step + 1,
                                stop_reason: StopReason::ShellProposal,
                            });
                        }
                    }

                    let reason = if out.content.trim().is_empty() {
                        "Command did not pass the safety guardrail".to_string()
                    } else {
                        out.content
                    };
                    return Ok(AgentOutcome {
                        answer: alloc::format!(
                            "The proposed command was rejected by the safety guardrail; the command proposal has been cancelled (it will not be executed). Reason: {}",
                            reason
                        ),
                        proposal: None,
                        steps: step + 1,
                        stop_reason: StopReason::GuardRejected,
                    });
                }

                // Non-shell tool (read-only tool or unknown/disabled tool): feed the execution result back as a tool message
                self.push_tool_result(
                    p,
                    session,
                    &tc.id,
                    &tc.name,
                    out.content,
                    out.is_error,
                );
                answered[i] = true;
            }

            self.fill_unanswered(p, session, &resp.tool_calls, &mut answered);
            // Only read-only tool calls in this turn: after filling results, proceed to the next step (strictly bounded by max_steps)
        }

        Ok(AgentOutcome {
            answer: alloc::format!(
                "Reached the maximum step limit (max_steps={}); the tool-call loop was aborted without generating a command proposal.",
                self.max_steps
            ),
            proposal: None,
            steps: self.max_steps,
            stop_reason: StopReason::MaxSteps,
        })
    }

    fn push_tool_result(
        &self,
        p: &mut dyn Platform,
        session: &mut Session,
        tool_call_id: &str,
        name: &str,
        content: String,
        is_error: bool,
    ) {
        let ev = SessionEvent::ToolResult {
            ts: p.time_ms(),
            tool_call_id: tool_call_id.to_string(),
            name: name.to_string(),
            content,
            is_error,
        };
        if let Err(e) = session.append(p, ev) {
            let _ = p.write_stderr(alloc::format!("ai: warning: {}\n", e).as_bytes());
        }
    }

    fn fill_unanswered(
        &self,
        p: &mut dyn Platform,
        session: &mut Session,
        calls: &[crate::types::ToolCall],
        answered: &mut [bool],
    ) {
        for (i, tc) in calls.iter().enumerate() {
            if !answered.get(i).copied().unwrap_or(true) {
                self.push_tool_result(
                    p,
                    session,
                    &tc.id,
                    &tc.name,
                    "Turn ended; this tool was not executed".to_string(),
                    true,
                );
                if let Some(slot) = answered.get_mut(i) {
                    *slot = true;
                }
            }
        }
    }
}
