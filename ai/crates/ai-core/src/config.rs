//! Five-source config merge (§5.3), API key permission validation, and `mock_script` parsing.

use crate::json::{self, JsonValue};
use crate::pathutil::{expand_home, home_dir, join_path, normalize_path, path_is_within};
use crate::platform::Platform;
use crate::types::AiError;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const DEFAULT_PROVIDER: &str = "deepseek";
pub const DEFAULT_BASE_URL: &str = "https://api.deepseek.com/v1";
pub const DEFAULT_MODEL: &str = "deepseek-chat";
pub const DEFAULT_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_MAX_TOKENS: u32 = 512;
pub const DEFAULT_MAX_STEPS: usize = 4;
pub const ETC_AI_JSON: &str = "/etc/ai/ai.json";
pub const ETC_POLICY_JSON: &str = "/etc/ai/policy.json";

pub const DEFAULT_ALLOWED_ROOTS: [&str; 2] = ["$HOME", "/tmp"];
pub const DEFAULT_DENY_READ_PATHS: [&str; 3] = [
    "$HOME/.ai/key",
    "$HOME/.ai/sessions",
    "$HOME/.ai/audit.jsonl",
];
pub const DEFAULT_DISABLED_TOOLS: [&str; 2] = ["write_file", "edit_file"];
pub const DEFAULT_DENY_COMMANDS: [&str; 10] = [
    "reboot", "halt", "poweroff", "shutdown", "mkfs", "passwd", "su", "sudo", "mount", "umount",
];

const MAX_CONFIG_FILE_BYTES: usize = 1024 * 1024;

/// Validate that the configured model endpoint is an HTTPS URL without whitespace/control characters.
/// Plain HTTP is rejected so the Bearer API key can never be sent unencrypted by mistake.
pub fn validate_base_url(url: &str) -> Result<(), AiError> {
    if url.is_empty() {
        return Err(AiError::Config("base_url is empty".to_string()));
    }
    if url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(AiError::Config(
            "base_url must not contain whitespace or control characters".to_string(),
        ));
    }
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| AiError::Config("base_url must use the https:// scheme".to_string()))?;
    if rest.is_empty() || rest.starts_with('/') {
        return Err(AiError::Config(
            "base_url must include a non-empty host after https://".to_string(),
        ));
    }
    Ok(())
}

/// A single `mock_script` step: a string or `{"command":"..."}` is a command proposal; `{"text":"..."}` is a plain-text answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MockStep {
    Command(String),
    Text(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    pub api_key_file: String,
    pub timeout_ms: u64,
    pub max_tokens: u32,
    pub temperature: f64,
    pub max_steps: usize,
    pub session_dir: String,
    pub allowed_roots: Vec<String>,
    pub deny_read_paths: Vec<String>,
    pub disabled_tools: Vec<String>,
    pub deny_commands: Vec<String>,
    /// Fixed to `true` in code; cannot be disabled via configuration.
    pub require_confirmation: bool,
    /// Mock script (`Vec<MockStep>`: command proposal `MockStep::Command` or plain text `MockStep::Text`).
    pub mock_script: Vec<MockStep>,
    /// Non-fatal warnings produced during merging (e.g. out-of-bounds `allowed_roots` entries were dropped), for audit logging.
    pub warnings: Vec<String>,
}

impl Config {
    /// Raw built-in defaults containing unexpanded `$HOME` placeholders (for `Config::load` to expand using the actual HOME).
    fn raw_defaults() -> Self {
        Self {
            provider: DEFAULT_PROVIDER.to_string(),
            base_url: DEFAULT_BASE_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            api_key_file: "$HOME/.ai/key".to_string(),
            timeout_ms: DEFAULT_TIMEOUT_MS,
            max_tokens: DEFAULT_MAX_TOKENS,
            temperature: 0.0,
            max_steps: DEFAULT_MAX_STEPS,
            session_dir: "$HOME/.ai/sessions".to_string(),
            allowed_roots: DEFAULT_ALLOWED_ROOTS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            deny_read_paths: DEFAULT_DENY_READ_PATHS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            disabled_tools: DEFAULT_DISABLED_TOOLS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            deny_commands: DEFAULT_DENY_COMMANDS
                .iter()
                .map(|s| s.to_string())
                .collect(),
            require_confirmation: true,
            mock_script: Vec::new(),
            warnings: Vec::new(),
        }
    }
}

impl Default for Config {
    /// Static default config that does not read the platform environment: `$HOME` in paths is expanded using the `/home/root` fallback,
    /// ensuring guardrail paths are equally valid when constructing a default `ToolPolicy` directly (`Config::load` merges using the actual `$HOME`).
    fn default() -> Self {
        let fallback_home = "/home/root";
        let mut cfg = Self::raw_defaults();
        cfg.api_key_file = normalize_path(
            &expand_home(&cfg.api_key_file, fallback_home),
            fallback_home,
        );
        cfg.session_dir =
            normalize_path(&expand_home(&cfg.session_dir, fallback_home), fallback_home);
        cfg.allowed_roots = cfg
            .allowed_roots
            .iter()
            .map(|s| normalize_path(&expand_home(s, fallback_home), fallback_home))
            .collect();
        cfg.deny_read_paths = cfg
            .deny_read_paths
            .iter()
            .map(|s| normalize_path(&expand_home(s, fallback_home), fallback_home))
            .collect();
        cfg
    }
}

fn read_json_file(
    p: &dyn Platform,
    path: &str,
) -> Result<Option<BTreeMap<String, JsonValue>>, AiError> {
    if p.is_symlink(path) {
        return Err(AiError::Config(alloc::format!(
            "config file is a symbolic link; rejected: {}",
            path
        )));
    }
    if p.file_mode(path).is_err() {
        return Ok(None);
    }
    let data = p.read_file(path, MAX_CONFIG_FILE_BYTES).map_err(|e| {
        AiError::Config(alloc::format!(
            "cannot read config file {}: {}",
            path,
            e.message()
        ))
    })?;
    let text = core::str::from_utf8(&data)
        .map_err(|_| AiError::Config(alloc::format!("config file {} is not UTF-8", path)))?;
    let val = json::parse(text).map_err(|e| {
        AiError::Config(alloc::format!(
            "config file {} contains invalid JSON: {}",
            path,
            e
        ))
    })?;
    match val {
        JsonValue::Object(map) => Ok(Some(map)),
        _ => Err(AiError::Config(alloc::format!(
            "config file {} top level must be a JSON object",
            path
        ))),
    }
}

fn json_str_array(v: Option<&JsonValue>) -> Option<Vec<String>> {
    match v.and_then(|x| x.as_array()) {
        Some(arr) => {
            let mut out = Vec::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push(s.to_string());
                }
            }
            Some(out)
        }
        None => None,
    }
}

fn push_unique(list: &mut Vec<String>, item: String) {
    if !list.iter().any(|x| x == &item) {
        list.push(item);
    }
}

fn apply_scalars(
    map: &BTreeMap<String, JsonValue>,
    cfg: &mut Config,
    provider_explicit: &mut bool,
) {
    if let Some(s) = map.get("provider").and_then(|v| v.as_str()) {
        cfg.provider = s.to_string();
        *provider_explicit = true;
    }
    if let Some(s) = map.get("base_url").and_then(|v| v.as_str()) {
        cfg.base_url = s.to_string();
    }
    if let Some(s) = map.get("model").and_then(|v| v.as_str()) {
        cfg.model = s.to_string();
    }
    if let Some(s) = map.get("api_key_file").and_then(|v| v.as_str()) {
        cfg.api_key_file = s.to_string();
    }
    if let Some(s) = map.get("session_dir").and_then(|v| v.as_str()) {
        cfg.session_dir = s.to_string();
    }
    if let Some(n) = map.get("timeout_ms").and_then(|v| v.as_u64()) {
        if n > 0 {
            cfg.timeout_ms = n;
        }
    }
    if let Some(n) = map.get("max_tokens").and_then(|v| v.as_u64()) {
        if n > 0 && n <= u32::MAX as u64 {
            cfg.max_tokens = n as u32;
        }
    }
    if let Some(n) = map.get("max_steps").and_then(|v| v.as_u64()) {
        if n > 0 && n <= usize::MAX as u64 {
            cfg.max_steps = n as usize;
        }
    }
    if let Some(n) = map.get("temperature").and_then(|v| v.as_f64()) {
        if n.is_finite() {
            cfg.temperature = n;
        }
    }
}

fn extract_mock_script(v: Option<&JsonValue>) -> Result<Option<Vec<MockStep>>, AiError> {
    let val = match v {
        None => return Ok(None),
        Some(v) => v,
    };
    let arr = val
        .as_array()
        .ok_or_else(|| AiError::Config("mock_script must be a JSON array".to_string()))?;
    if arr.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        match item {
            JsonValue::String(s) => out.push(MockStep::Command(s.clone())),
            JsonValue::Object(map) => {
                if let Some(c_val) = map.get("command") {
                    match c_val.as_str() {
                        Some(c) => out.push(MockStep::Command(c.to_string())),
                        None => {
                            return Err(AiError::Config(
                                "the command field of a mock_script element must be a string"
                                    .to_string(),
                            ))
                        }
                    }
                } else if let Some(t_val) = map.get("text") {
                    match t_val.as_str() {
                        Some(t) => out.push(MockStep::Text(t.to_string())),
                        None => {
                            return Err(AiError::Config(
                                "the text field of a mock_script element must be a string"
                                    .to_string(),
                            ))
                        }
                    }
                } else {
                    return Err(AiError::Config(
                        "a mock_script object element must contain a command or text field"
                            .to_string(),
                    ));
                }
            }
            _ => {
                return Err(AiError::Config(
                    "a mock_script element must be a string or an object containing command/text"
                        .to_string(),
                ))
            }
        }
    }
    Ok(Some(out))
}

impl Config {
    /// Load and merge configuration from 5 sources according to the single rule in §5.3.
    pub fn load(p: &dyn Platform) -> Result<Self, AiError> {
        let home = home_dir(p);
        let cwd = p.getcwd().unwrap_or_else(|_| home.clone());

        let home_ai = join_path(&home, ".ai/ai.json");
        let home_policy = join_path(&home, ".ai/policy.json");

        let m_etc_ai = read_json_file(p, ETC_AI_JSON)?;
        let m_etc_policy = read_json_file(p, ETC_POLICY_JSON)?;
        let m_home_ai = read_json_file(p, &home_ai)?;
        let m_home_policy = read_json_file(p, &home_policy)?;

        let layers: Vec<&BTreeMap<String, JsonValue>> = [
            m_etc_ai.as_ref(),
            m_etc_policy.as_ref(),
            m_home_ai.as_ref(),
            m_home_policy.as_ref(),
        ]
        .into_iter()
        .flatten()
        .collect();

        let mut cfg = Config::raw_defaults();
        let mut provider_explicit = false;

        for layer in &layers {
            apply_scalars(layer, &mut cfg, &mut provider_explicit);
        }

        // allowed_roots: the last non-empty list in the chain, filtered to the allowed_roots of /etc/ai/ai.json
        let mut candidate_roots: Vec<String> = cfg.allowed_roots.clone();
        for layer in &layers {
            if let Some(arr) = json_str_array(layer.get("allowed_roots")) {
                if !arr.is_empty() {
                    candidate_roots = arr;
                }
            }
        }
        // Bound roots: distinguish a missing key (None, falls back to the built-in default bound) from an explicit empty array (Some([]), empty bound -> filter result is necessarily empty)
        let bound_roots: Vec<String> = match m_etc_ai
            .as_ref()
            .and_then(|m| m.get("allowed_roots"))
            .and_then(|v| v.as_array())
        {
            Some(arr) => arr
                .iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect(),
            None => DEFAULT_ALLOWED_ROOTS
                .iter()
                .map(|s| s.to_string())
                .collect(),
        };
        let bound_norm: Vec<String> = bound_roots
            .iter()
            .map(|r| {
                let expanded = expand_home(r, &home);
                normalize_path(&expanded, &cwd)
            })
            .collect();

        let mut merged_roots: Vec<String> = Vec::new();
        for r in &candidate_roots {
            let expanded = expand_home(r, &home);
            let norm = normalize_path(&expanded, &cwd);
            if bound_norm.iter().any(|b| path_is_within(&norm, b)) {
                push_unique(&mut merged_roots, norm);
            } else {
                cfg.warnings.push(alloc::format!(
                    "allowed_roots entry {} is outside the roots allowed by /etc/ai/ai.json and was dropped",
                    norm
                ));
            }
        }
        cfg.allowed_roots = merged_roots;

        // deny_read_paths: union of 5 sources (including built-in defaults), with $HOME expanded and normalized
        let mut deny_read: Vec<String> = Vec::new();
        let push_deny_expanded = |raw: &str, deny_read: &mut Vec<String>| {
            let expanded = expand_home(raw, &home);
            let norm = normalize_path(&expanded, &cwd);
            push_unique(deny_read, norm);
        };
        for d in DEFAULT_DENY_READ_PATHS {
            push_deny_expanded(d, &mut deny_read);
        }
        for layer in &layers {
            if let Some(arr) = json_str_array(layer.get("deny_read_paths")) {
                for d in arr {
                    push_deny_expanded(&d, &mut deny_read);
                }
            }
        }

        // disabled_tools: union of 5 sources
        let mut disabled: Vec<String> = Vec::new();
        for t in DEFAULT_DISABLED_TOOLS {
            push_unique(&mut disabled, t.to_string());
        }
        for layer in &layers {
            if let Some(arr) = json_str_array(layer.get("disabled_tools")) {
                for t in arr {
                    push_unique(&mut disabled, expand_home(&t, &home));
                }
            }
        }

        // deny_commands: default list + union of all sources
        let mut deny_cmds: Vec<String> = Vec::new();
        for c in DEFAULT_DENY_COMMANDS {
            push_unique(&mut deny_cmds, c.to_string());
        }
        for layer in &layers {
            if let Some(arr) = json_str_array(layer.get("deny_commands")) {
                for c in arr {
                    push_unique(&mut deny_cmds, c);
                }
            }
        }

        // mock_script: the last non-empty array in the chain
        for layer in &layers {
            if let Some(script) = extract_mock_script(layer.get("mock_script"))? {
                cfg.mock_script = script;
            }
        }

        // Expand $HOME in string and array entries
        cfg.provider = expand_home(&cfg.provider, &home);
        cfg.base_url = expand_home(&cfg.base_url, &home);
        validate_base_url(&cfg.base_url)?;
        cfg.model = expand_home(&cfg.model, &home);
        let expanded_key_file = expand_home(&cfg.api_key_file, &home);
        cfg.api_key_file = if expanded_key_file.is_empty() {
            String::new()
        } else {
            normalize_path(&expanded_key_file, &cwd)
        };
        cfg.session_dir = normalize_path(&expand_home(&cfg.session_dir, &home), &cwd);

        // Protect the whole .ai state directory, the configured key file, and any custom session directory
        // from read-only tools regardless of allowed_roots or path overrides.
        push_deny_expanded("$HOME/.ai", &mut deny_read);
        if !cfg.api_key_file.is_empty() {
            push_unique(&mut deny_read, cfg.api_key_file.clone());
        }
        if !cfg.session_dir.is_empty() {
            push_unique(&mut deny_read, cfg.session_dir.clone());
        }
        cfg.deny_read_paths = deny_read;
        cfg.disabled_tools = disabled;
        cfg.deny_commands = deny_cmds;
        cfg.require_confirmation = true;

        // §8.2: when provider is not explicitly set but a non-empty mock_script is configured, enable the mock provider by default
        if !provider_explicit && !cfg.mock_script.is_empty() {
            cfg.provider = "mock".to_string();
        }

        if cfg.provider != "deepseek" && cfg.provider != "openai" && cfg.provider != "mock" {
            return Err(AiError::Config(alloc::format!(
                "unsupported provider: {} (only deepseek/openai/mock are supported)",
                cfg.provider
            )));
        }

        Ok(cfg)
    }

    pub fn api_key_source_label(&self, p: &dyn Platform) -> String {
        if self.provider == "mock" {
            return "mock".to_string();
        }
        if let Some(k) = p.getenv("EWOK_AI_API_KEY") {
            if !k.trim().is_empty() {
                return "env:EWOK_AI_API_KEY".to_string();
            }
        }
        if !self.api_key_file.is_empty() {
            alloc::format!("file:{}", self.api_key_file)
        } else {
            "none".to_string()
        }
    }

    /// Read and validate the API key. Returns `(key, source_label)`. The mock provider does not read a key.
    pub fn load_api_key(&self, p: &dyn Platform) -> Result<(String, String), AiError> {
        if self.provider == "mock" {
            return Ok((String::new(), "mock".to_string()));
        }
        if let Some(env_key) = p.getenv("EWOK_AI_API_KEY") {
            let trimmed = env_key.trim();
            if !trimmed.is_empty() {
                return Ok((trimmed.to_string(), "env:EWOK_AI_API_KEY".to_string()));
            }
        }

        if self.api_key_file.is_empty() {
            return Err(AiError::Key(
                "EWOK_AI_API_KEY is not set and api_key_file is empty".to_string(),
            ));
        }
        if p.is_symlink(&self.api_key_file) {
            return Err(AiError::Key(alloc::format!(
                "API key file is a symbolic link; rejected: {}",
                self.api_key_file
            )));
        }
        let mode = p.file_mode(&self.api_key_file).map_err(|_| {
            AiError::Key(alloc::format!(
                "API key file does not exist or is inaccessible: {}",
                self.api_key_file
            ))
        })?;
        if mode & 0o077 != 0 {
            return Err(AiError::Key(alloc::format!(
                "insecure API key file permissions ({:o}): must be 0600 or 0400 (group/other permission bits must be 0)",
                mode & 0o7777
            )));
        }
        let data = p.read_file(&self.api_key_file, 8192).map_err(|_| {
            AiError::Key("failed to read API key file (unexpected size or unreadable)".to_string())
        })?;
        let text = core::str::from_utf8(&data)
            .map_err(|_| AiError::Key("API key file is not UTF-8".to_string()))?;
        let key = text.trim();
        if key.is_empty() {
            return Err(AiError::Key("API key is empty".to_string()));
        }
        if key.len() > 4096 {
            return Err(AiError::Key("API key has an abnormal length".to_string()));
        }
        Ok((
            key.to_string(),
            alloc::format!("file:{}", self.api_key_file),
        ))
    }

    /// Safe JSON for `ai config` (never includes the API key value).
    pub fn to_public_json(&self, api_key_source: &str) -> JsonValue {
        JsonValue::object(alloc::vec![
            ("provider", self.provider.clone().into()),
            ("base_url", self.base_url.clone().into()),
            ("model", self.model.clone().into()),
            ("api_key_source", api_key_source.into()),
            ("timeout_ms", self.timeout_ms.into()),
            ("max_tokens", self.max_tokens.into()),
            ("temperature", self.temperature.into()),
            ("max_steps", self.max_steps.into()),
            ("session_dir", self.session_dir.clone().into()),
            (
                "allowed_roots",
                JsonValue::Array(
                    self.allowed_roots
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "deny_read_paths",
                JsonValue::Array(
                    self.deny_read_paths
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            (
                "disabled_tools",
                JsonValue::Array(
                    self.disabled_tools
                        .iter()
                        .cloned()
                        .map(JsonValue::String)
                        .collect(),
                ),
            ),
            ("require_confirmation", self.require_confirmation.into()),
        ])
    }
}
