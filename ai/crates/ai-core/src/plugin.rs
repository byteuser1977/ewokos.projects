//! Compile-time static plugins (with simplified Cordis `inject`/`provide` semantics), no dynamic loading.

use crate::context::Context;
use crate::prompt;
use crate::tools::builtin::{GlobTool, GrepTool, ReadFileTool, ShellTool};
use alloc::boxed::Box;
use alloc::vec;

/// `inject`: declare the service dependencies required by the plugin; `provide`: contribute tools, prompt sections, and other capabilities to `Context`.
pub trait Plugin {
    fn name(&self) -> &'static str;
    fn inject(&self) -> &'static [&'static str] {
        &[]
    }
    fn provide(&self, ctx: &mut Context);
}

pub struct PromptPlugin;

impl Plugin for PromptPlugin {
    fn name(&self) -> &'static str {
        "base-prompt"
    }

    fn inject(&self) -> &'static [&'static str] {
        &["system-prompt"]
    }

    fn provide(&self, ctx: &mut Context) {
        ctx.system_prompt
            .add_section("Role", prompt::role_section());
        ctx.system_prompt.add_section(
            "Environment",
            prompt::environment_section(&ctx.cwd.clone(), &ctx.path_env.clone()),
        );
        ctx.system_prompt
            .add_section("Tool Rules", prompt::tool_rules_section());
        ctx.system_prompt
            .add_section("Safety Rules", prompt::safety_section());
    }
}

pub struct ReadOnlyToolsPlugin;

impl Plugin for ReadOnlyToolsPlugin {
    fn name(&self) -> &'static str {
        "readonly-tools"
    }

    fn inject(&self) -> &'static [&'static str] {
        &["tools"]
    }

    fn provide(&self, ctx: &mut Context) {
        ctx.tools.register(Box::new(ReadFileTool));
        ctx.tools.register(Box::new(GrepTool));
        ctx.tools.register(Box::new(GlobTool));
    }
}

pub struct ShellProposalPlugin;

impl Plugin for ShellProposalPlugin {
    fn name(&self) -> &'static str {
        "shell-proposal-tool"
    }

    fn inject(&self) -> &'static [&'static str] {
        &["tools"]
    }

    fn provide(&self, ctx: &mut Context) {
        ctx.tools.register(Box::new(ShellTool));
    }
}

/// Built-in base plugin bundle: prompt sections + read-only tools + shell proposal tool.
pub fn base_bundle() -> vec::Vec<Box<dyn Plugin>> {
    vec![
        Box::new(PromptPlugin),
        Box::new(ReadOnlyToolsPlugin),
        Box::new(ShellProposalPlugin),
    ]
}
