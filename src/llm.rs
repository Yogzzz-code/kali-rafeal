use crate::gemini::{Content, GeminiClient, StreamResult};
use crate::local::LocalClient;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Local,
    Gemini,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Local => "local",
            BackendKind::Gemini => "gemini",
        }
    }
}

pub struct LlmRouter {
    pub local: LocalClient,
    pub gemini: Option<GeminiClient>,
}

impl LlmRouter {
    pub async fn generate_stream<F>(
        &self,
        backend: BackendKind,
        model: &str,
        contents: &[Content],
        on_text: F,
    ) -> Result<StreamResult, String>
    where
        F: FnMut(&str),
    {
        match backend {
            BackendKind::Local => self.local.generate_stream(model, contents, on_text).await,
            BackendKind::Gemini => {
                let Some(client) = &self.gemini else {
                    return Err(
                        "GEMINI_API_KEY is not set. Export GEMINI_API_KEY or switch to offline mode with `/backend local`."
                            .to_string(),
                    );
                };
                client.generate_stream(model, contents, on_text).await
            }
        }
    }

    pub async fn summarize_for_compact(
        &self,
        backend: BackendKind,
        model: &str,
        transcript: &str,
    ) -> Result<String, String> {
        match backend {
            BackendKind::Local => self.local.summarize_for_compact(model, transcript).await,
            BackendKind::Gemini => {
                let Some(client) = &self.gemini else {
                    return Err("GEMINI_API_KEY is not set.".to_string());
                };
                client.summarize_for_compact(model, transcript).await
            }
        }
    }
}
