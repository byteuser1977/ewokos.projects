//! Service container `Context` (holds config, SystemPrompt, ToolRegistry, plugins, and the service registry).

use crate::config::Config;
use crate::plugin::{base_bundle, Plugin};
use crate::prompt::SystemPrompt;
use crate::tools::ToolRegistry;
use crate::types::AiError;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub struct Context {
    pub config: Config,
    pub system_prompt: SystemPrompt,
    pub tools: ToolRegistry,
    pub cwd: String,
    pub path_env: String,
    services: Vec<String>,
    pub plugins: Vec<String>,
}

impl Context {
    pub fn new(config: Config, cwd: String, path_env: String) -> Self {
        Self {
            config,
            system_prompt: SystemPrompt::new(),
            tools: ToolRegistry::new(),
            cwd,
            path_env,
            services: alloc::vec![
                "config".to_string(),
                "tools".to_string(),
                "system-prompt".to_string(),
            ],
            plugins: Vec::new(),
        }
    }

    /// Create a Context and statically load the built-in plugins from `base_bundle()`.
    pub fn with_base_bundle(config: Config, cwd: String, path_env: String) -> Self {
        let mut ctx = Self::new(config, cwd, path_env);
        for plugin in base_bundle() {
            // base_bundle's built-in plugins depend only on base services and must succeed
            let _ = ctx.register_plugin(plugin.as_ref());
        }
        ctx
    }

    pub fn provide_service(&mut self, name: &str) {
        if !self.services.iter().any(|s| s == name) {
            self.services.push(name.to_string());
        }
    }

    pub fn has_service(&self, name: &str) -> bool {
        self.services.iter().any(|s| s == name)
    }

    /// Register a plugin with simplified Cordis semantics: first validate the dependency services declared by `inject`, then call `provide` to inject capabilities.
    pub fn register_plugin(&mut self, plugin: &dyn Plugin) -> Result<(), AiError> {
        for dep in plugin.inject() {
            if !self.has_service(dep) {
                return Err(AiError::Config(alloc::format!(
                    "plugin {} is missing injected dependency service {}",
                    plugin.name(),
                    dep
                )));
            }
        }
        plugin.provide(self);
        self.plugins.push(plugin.name().to_string());
        Ok(())
    }

    pub fn system_prompt_text(&self) -> String {
        self.system_prompt.render()
    }
}
