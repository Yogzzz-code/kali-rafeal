use std::fs;
use std::path::PathBuf;

use crate::config::AppConfig;
use crate::gemini::{Content, Part, UsageMetadata};
use crate::llm::BackendKind;
use crate::memory::{derive_title, utc_now_string, ChatSession, SessionStore};
use crate::tools::FileCheckpoint;

#[derive(Debug, Default, Clone)]
pub struct TokenTotals {
    pub prompt: u64,
    pub output: u64,
    pub total: u64,
}

impl TokenTotals {
    pub fn record(&mut self, usage: &UsageMetadata) {
        self.prompt += usage.prompt_token_count.unwrap_or(0);
        self.output += usage.candidates_token_count.unwrap_or(0);
        self.total += usage.total_token_count.unwrap_or(0);
    }
}

pub struct SessionState {
    pub backend: BackendKind,
    pub local_model: String,
    pub gemini_model: String,
    pub auto_approve: bool,
    pub max_tool_steps: usize,
    pub session: ChatSession,
    pub store: SessionStore,
    pub config: AppConfig,
    pub tokens: TokenTotals,
    pub checkpoints: Vec<FileCheckpoint>,
    pub has_project_instructions: bool,
}

impl SessionState {
    pub fn new(
        backend: BackendKind,
        local_model: String,
        gemini_model: String,
        store: SessionStore,
        config: AppConfig,
        has_project_instructions: bool,
    ) -> Self {
        let active_model = match backend {
            BackendKind::Local => local_model.clone(),
            BackendKind::Gemini => gemini_model.clone(),
        };
        let session = store.new_session(&active_model);
        Self {
            backend,
            local_model,
            gemini_model,
            auto_approve: false,
            max_tool_steps: 25,
            session,
            store,
            config,
            tokens: TokenTotals::default(),
            checkpoints: Vec::new(),
            has_project_instructions,
        }
    }

    pub fn active_model(&self) -> &str {
        match self.backend {
            BackendKind::Local => &self.local_model,
            BackendKind::Gemini => &self.gemini_model,
        }
    }

    pub fn set_active_model(&mut self, model: String) {
        match self.backend {
            BackendKind::Local => self.local_model = model.clone(),
            BackendKind::Gemini => self.gemini_model = model.clone(),
        }
        self.session.model = model;
    }

    pub fn set_backend(&mut self, backend: BackendKind) {
        self.backend = backend;
        self.session.model = self.active_model().to_string();
    }

    pub fn history(&self) -> &[Content] {
        &self.session.history
    }

    pub fn push_user_text(&mut self, text: impl Into<String>) {
        let text = text.into();
        if self.session.history.is_empty() {
            self.session.title = derive_title(&text);
        }
        self.session.history.push(Content {
            role: Some("user".to_string()),
            parts: vec![Part::text(text)],
        });
        self.session.updated_at = utc_now_string();
    }

    pub fn push_content(&mut self, content: Content) {
        self.session.history.push(content);
        self.session.updated_at = utc_now_string();
    }

    pub fn push_function_responses(&mut self, parts: Vec<Part>) {
        self.session.history.push(Content {
            role: Some("user".to_string()),
            parts,
        });
        self.session.updated_at = utc_now_string();
    }

    pub fn pop_last(&mut self) {
        self.session.history.pop();
    }

    pub fn save_current(&self) -> Result<(), String> {
        self.store.save(&self.session)
    }

    pub fn start_new_session(&mut self) -> Result<(), String> {
        self.save_current()?;
        self.session = self.store.new_session(self.active_model());
        Ok(())
    }

    pub fn clear_history(&mut self) {
        self.session = self.store.new_session(self.active_model());
    }

    pub fn load_session(&mut self, session_id: &str) -> Result<(), String> {
        if self.session.id != session_id {
            self.save_current()?;
        }
        let loaded = self.store.load(session_id)?;
        self.session = loaded;
        Ok(())
    }

    pub fn replace_with_compacted(&mut self, summary: String) -> Result<(), String> {
        self.session.history = vec![
            Content {
                role: Some("user".to_string()),
                parts: vec![Part::text(format!(
                    "[Compacted conversation memory]\n{summary}\n\nContinue assisting based on this context."
                ))],
            },
            Content {
                role: Some("model".to_string()),
                parts: vec![Part::text(
                    "Understood. I have the compacted session context and am ready to continue.",
                )],
            },
        ];
        self.session.updated_at = utc_now_string();
        self.save_current()
    }

    pub fn undo_last_file_change(&mut self) -> Result<String, String> {
        let Some(cp) = self.checkpoints.pop() else {
            return Err("No file changes to undo in this session.".to_string());
        };
        let path: PathBuf = cp.path;
        match cp.previous_content {
            Some(bytes) => {
                fs::write(&path, bytes)
                    .map_err(|e| format!("Failed to restore '{}': {e}", path.display()))?;
                Ok(format!("restored '{}'", path.display()))
            }
            None => {
                if path.exists() {
                    fs::remove_file(&path)
                        .map_err(|e| format!("Failed to remove '{}': {e}", path.display()))?;
                }
                Ok(format!("removed newly created '{}'", path.display()))
            }
        }
    }

    pub fn toggle_auto_approve(&mut self) -> bool {
        self.auto_approve = !self.auto_approve;
        self.auto_approve
    }
}
