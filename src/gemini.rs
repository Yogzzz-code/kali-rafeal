use std::path::Path;
use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

const GEMINI_API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Content {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default)]
    pub parts: Vec<Part>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Part {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(rename = "functionCall", skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,
    #[serde(rename = "functionResponse", skip_serializing_if = "Option::is_none")]
    pub function_response: Option<FunctionResponse>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought: Option<bool>,
    #[serde(rename = "thoughtSignature", skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

impl Part {
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            text: Some(text.into()),
            function_call: None,
            function_response: None,
            thought: None,
            thought_signature: None,
        }
    }

    pub fn function_response(id: Option<String>, name: String, response: Value) -> Self {
        Self {
            text: None,
            function_call: None,
            function_response: Some(FunctionResponse { id, name, response }),
            thought: None,
            thought_signature: None,
        }
    }
}

fn default_empty_object() -> Value {
    json!({})
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    #[serde(default = "default_empty_object")]
    pub args: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub response: Value,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct UsageMetadata {
    #[serde(rename = "promptTokenCount")]
    pub prompt_token_count: Option<u64>,
    #[serde(rename = "candidatesTokenCount")]
    pub candidates_token_count: Option<u64>,
    #[serde(rename = "totalTokenCount")]
    pub total_token_count: Option<u64>,
}

pub struct StreamResult {
    pub content: Content,
    pub usage: Option<UsageMetadata>,
    pub streamed_text: bool,
}

#[derive(Debug, Clone, Serialize)]
struct Tool {
    #[serde(rename = "functionDeclarations")]
    function_declarations: Vec<FunctionDeclaration>,
}

#[derive(Debug, Clone, Serialize)]
struct FunctionDeclaration {
    name: String,
    description: String,
    parameters: Value,
}

#[derive(Debug, Serialize)]
struct GenerateContentRequest<'a> {
    contents: &'a [Content],
    #[serde(rename = "systemInstruction", skip_serializing_if = "Option::is_none")]
    system_instruction: Option<&'a Content>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Tool>,
}

#[derive(Debug, Deserialize)]
struct GenerateContentResponse {
    #[serde(default)]
    candidates: Vec<Candidate>,
    #[serde(rename = "promptFeedback", default)]
    prompt_feedback: Option<PromptFeedback>,
    #[serde(rename = "usageMetadata", default)]
    usage_metadata: Option<UsageMetadata>,
}

#[derive(Debug, Deserialize)]
struct Candidate {
    content: Option<Content>,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PromptFeedback {
    #[serde(rename = "blockReason")]
    block_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ApiErrorEnvelope {
    error: ApiErrorDetail,
}

#[derive(Debug, Deserialize)]
struct ApiErrorDetail {
    code: Option<u16>,
    message: Option<String>,
    status: Option<String>,
}

pub struct GeminiClient {
    http: Client,
    api_key: String,
    tools: Vec<Tool>,
    system_instruction: Content,
}

impl GeminiClient {
    pub fn new(
        api_key: String,
        project_instructions: Option<&str>,
        custom_prompt: Option<&str>,
        repo_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let http = Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .map_err(|e| format!("Failed to initialize HTTP client: {e}"))?;

        let mut base_prompt = String::from(
            "You are Rafeal (Proto v4), a fast, minimalist terminal AI coding and system assistant \
             with persistent chat memory and self-update capability. Be concise, direct, and accurate. \
             Prefer `edit_file` over `write_file` when modifying existing files, and prefer `search_text` \
             / `find_files` over shell grep/find when exploring repositories. Use `fetch_url` when reading \
             web docs or raw GitHub files. When the user references earlier chats, use `list_past_chats` \
             and `read_past_chat`. When the user asks you to update or modify yourself, inspect your own \
             source code, apply targeted edits with `edit_file`, then call `self_update` to rebuild (or \
             pull from GitHub and rebuild) and tell the user to run `/restart` to switch to the new binary. \
             If a user declines a tool action, respect their decision and ask how they want to proceed.",
        );

        if let Some(repo) = repo_dir {
            base_prompt.push_str(&format!(
                "\n\nYour own Rust source repository is located at: {}",
                repo.display()
            ));
        }

        if let Some(custom) = custom_prompt {
            base_prompt.push_str("\n\nUser config instructions:\n");
            base_prompt.push_str(custom);
        }

        if let Some(extra) = project_instructions {
            base_prompt.push_str("\n\nProject instructions from RAFEAL.md:\n");
            base_prompt.push_str(extra);
        }

        let system_instruction = Content {
            role: None,
            parts: vec![Part::text(base_prompt)],
        };

        Ok(Self {
            http,
            api_key,
            tools: tool_declarations(),
            system_instruction,
        })
    }

    pub async fn generate_stream<F>(
        &self,
        model: &str,
        contents: &[Content],
        mut on_text: F,
    ) -> Result<StreamResult, String>
    where
        F: FnMut(&str),
    {
        let url = format!("{GEMINI_API_BASE}/{model}:streamGenerateContent?alt=sse");
        let payload = GenerateContentRequest {
            contents,
            system_instruction: Some(&self.system_instruction),
            tools: self.tools.clone(),
        };

        let mut response = self
            .http
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Network request failed: {e}"))?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| String::from("<unreadable error body>"));
            return Err(format_api_error(status.as_u16(), &body));
        }

        let mut raw_buf: Vec<u8> = Vec::new();
        let mut parts: Vec<Part> = Vec::new();
        let mut usage: Option<UsageMetadata> = None;
        let mut block_reason: Option<String> = None;
        let mut finish_reason: Option<String> = None;
        let mut streamed_text = false;

        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| format!("Stream interrupted: {e}"))?
        {
            raw_buf.extend_from_slice(&chunk);
            while let Some(nl_pos) = raw_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = raw_buf.drain(..=nl_pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                process_sse_line(
                    &line,
                    &mut parts,
                    &mut usage,
                    &mut block_reason,
                    &mut finish_reason,
                    &mut streamed_text,
                    &mut on_text,
                );
            }
        }

        if !raw_buf.is_empty() {
            let line = String::from_utf8_lossy(&raw_buf);
            process_sse_line(
                &line,
                &mut parts,
                &mut usage,
                &mut block_reason,
                &mut finish_reason,
                &mut streamed_text,
                &mut on_text,
            );
        }

        if parts.is_empty() {
            if let Some(block) = block_reason {
                return Err(format!("Request was blocked by safety filters ({block})."));
            }
            if let Some(reason) = finish_reason {
                return Err(format!("Model returned no content (finishReason: {reason})."));
            }
            return Err("Gemini returned an empty stream with no content.".to_string());
        }

        Ok(StreamResult {
            content: Content {
                role: Some("model".to_string()),
                parts,
            },
            usage,
            streamed_text,
        })
    }

    pub async fn summarize_for_compact(
        &self,
        model: &str,
        transcript: &str,
    ) -> Result<String, String> {
        let url = format!("{GEMINI_API_BASE}/{model}:generateContent");
        let prompt = format!(
            "Summarize this terminal assistant session into a compact, dense continuation brief \
             (under 250 words). Preserve key goals, files created or modified, commands run, \
             decisions made, and any open next steps:\n\n{transcript}"
        );
        let contents = vec![Content {
            role: Some("user".to_string()),
            parts: vec![Part::text(prompt)],
        }];
        let payload = GenerateContentRequest {
            contents: &contents,
            system_instruction: None,
            tools: Vec::new(),
        };

        let response = self
            .http
            .post(&url)
            .header("x-goog-api-key", &self.api_key)
            .json(&payload)
            .send()
            .await
            .map_err(|e| format!("Network request failed: {e}"))?;

        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| format!("Failed to read response body: {e}"))?;

        if !status.is_success() {
            return Err(format_api_error(status.as_u16(), &body));
        }

        let parsed: GenerateContentResponse = serde_json::from_str(&body)
            .map_err(|e| format!("Failed to parse Gemini summary JSON: {e}"))?;

        let text: String = parsed
            .candidates
            .into_iter()
            .next()
            .and_then(|c| c.content)
            .map(|c| {
                c.parts
                    .into_iter()
                    .filter(|p| p.thought != Some(true))
                    .filter_map(|p| p.text)
                    .collect::<Vec<_>>()
                    .join("")
            })
            .unwrap_or_default();

        let trimmed = text.trim();
        if trimmed.is_empty() {
            Err("Model returned an empty compaction summary.".to_string())
        } else {
            Ok(trimmed.to_string())
        }
    }
}

fn process_sse_line<F>(
    line: &str,
    parts: &mut Vec<Part>,
    usage: &mut Option<UsageMetadata>,
    block_reason: &mut Option<String>,
    finish_reason: &mut Option<String>,
    streamed_text: &mut bool,
    on_text: &mut F,
) where
    F: FnMut(&str),
{
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return;
    };
    let payload = data.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return;
    }

    let Ok(parsed) = serde_json::from_str::<GenerateContentResponse>(payload) else {
        return;
    };

    if let Some(u) = parsed.usage_metadata {
        *usage = Some(u);
    }
    if let Some(block) = parsed.prompt_feedback.and_then(|f| f.block_reason) {
        *block_reason = Some(block);
    }

    if let Some(candidate) = parsed.candidates.into_iter().next() {
        if let Some(reason) = candidate.finish_reason {
            *finish_reason = Some(reason);
        }
        if let Some(content) = candidate.content {
            for part in content.parts {
                if part.thought != Some(true) {
                    if let Some(text) = &part.text {
                        if !text.is_empty() {
                            on_text(text);
                            *streamed_text = true;
                        }
                    }
                }
                append_part_preserving_signatures(parts, part);
            }
        }
    }
}

fn append_part_preserving_signatures(parts: &mut Vec<Part>, incoming: Part) {
    let incoming_is_plain_text = incoming.text.is_some()
        && incoming.function_call.is_none()
        && incoming.function_response.is_none()
        && incoming.thought_signature.is_none();

    if incoming_is_plain_text {
        if let Some(last) = parts.last_mut() {
            let last_is_compatible = last.text.is_some()
                && last.function_call.is_none()
                && last.function_response.is_none()
                && last.thought_signature.is_none()
                && last.thought == incoming.thought;
            if last_is_compatible {
                if let (Some(prev), Some(next)) = (&mut last.text, &incoming.text) {
                    prev.push_str(next);
                    return;
                }
            }
        }
    }

    parts.push(incoming);
}

fn format_api_error(status_code: u16, body: &str) -> String {
    if let Ok(parsed) = serde_json::from_str::<ApiErrorEnvelope>(body) {
        let code = parsed.error.code.unwrap_or(status_code);
        let kind = parsed.error.status.unwrap_or_else(|| "API_ERROR".to_string());
        let msg = parsed
            .error
            .message
            .unwrap_or_else(|| "Unknown API error".to_string());
        format!("Gemini API error ({code} {kind}): {msg}")
    } else {
        format!("Gemini API error (HTTP {status_code}): {body}")
    }
}

fn tool_declarations() -> Vec<Tool> {
    vec![Tool {
        function_declarations: vec![
            FunctionDeclaration {
                name: "run_command".to_string(),
                description: "Execute a shell command on the local machine with a timeout and return stdout, stderr, and exit code."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The shell command to execute."
                        },
                        "timeout_secs": {
                            "type": "integer",
                            "description": "Optional timeout in seconds (default from config, max 300)."
                        }
                    },
                    "required": ["command"]
                }),
            },
            FunctionDeclaration {
                name: "read_file".to_string(),
                description: "Read and return the UTF-8 contents of a file at the given path."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative or absolute path to the file."
                        }
                    },
                    "required": ["path"]
                }),
            },
            FunctionDeclaration {
                name: "edit_file".to_string(),
                description: "Make a targeted search-and-replace edit in an existing file. `old_text` must match exactly once."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path to the existing file."
                        },
                        "old_text": {
                            "type": "string",
                            "description": "Exact existing text block to replace (must appear uniquely)."
                        },
                        "new_text": {
                            "type": "string",
                            "description": "Replacement text."
                        }
                    },
                    "required": ["path", "old_text", "new_text"]
                }),
            },
            FunctionDeclaration {
                name: "write_file".to_string(),
                description: "Create a new file or completely overwrite a file, creating parent directories if needed."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Relative or absolute path to the file."
                        },
                        "content": {
                            "type": "string",
                            "description": "The full text content to write to the file."
                        }
                    },
                    "required": ["path", "content"]
                }),
            },
            FunctionDeclaration {
                name: "move_file".to_string(),
                description: "Move or rename a file or directory from source to destination."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "source": {
                            "type": "string",
                            "description": "Existing file or directory path."
                        },
                        "destination": {
                            "type": "string",
                            "description": "Target file or directory path."
                        }
                    },
                    "required": ["source", "destination"]
                }),
            },
            FunctionDeclaration {
                name: "list_dir".to_string(),
                description: "List files and directories inside a directory path."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path to list (use '.' for current directory)."
                        }
                    },
                    "required": ["path"]
                }),
            },
            FunctionDeclaration {
                name: "find_files".to_string(),
                description: "Recursively find files under a directory (skipping .git, target, node_modules). Optionally filter by substring."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Root directory to search (default '.')."
                        },
                        "pattern": {
                            "type": "string",
                            "description": "Optional case-insensitive filename/path substring filter."
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Optional max file paths to return (default 100)."
                        }
                    }
                }),
            },
            FunctionDeclaration {
                name: "search_text".to_string(),
                description: "Search for a text string across files in a directory (case-insensitive, skipping .git/target/node_modules)."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Text to search for."
                        },
                        "path": {
                            "type": "string",
                            "description": "Root directory to search (default '.')."
                        },
                        "max_results": {
                            "type": "integer",
                            "description": "Optional max matching lines to return (default 50)."
                        }
                    },
                    "required": ["query"]
                }),
            },
            FunctionDeclaration {
                name: "fetch_url".to_string(),
                description: "Fetch a public HTTP/HTTPS URL (documentation, raw GitHub file, JSON, or webpage) and return readable text."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "url": {
                            "type": "string",
                            "description": "The http:// or https:// URL to fetch."
                        }
                    },
                    "required": ["url"]
                }),
            },
            FunctionDeclaration {
                name: "list_past_chats".to_string(),
                description: "List or search saved past chat sessions stored on disk."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Optional keyword to search across past chat titles and messages."
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Optional maximum number of sessions to return (default 10)."
                        }
                    }
                }),
            },
            FunctionDeclaration {
                name: "read_past_chat".to_string(),
                description: "Read the conversation transcript of a specific saved past chat session by its session_id (or prefix)."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "session_id": {
                            "type": "string",
                            "description": "The session ID (from list_past_chats) to review."
                        }
                    },
                    "required": ["session_id"]
                }),
            },
            FunctionDeclaration {
                name: "self_update".to_string(),
                description: "Rebuild Rafeal from its local Rust repository (action: 'rebuild') or pull latest commits from GitHub and rebuild (action: 'pull_and_rebuild')."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["rebuild", "pull_and_rebuild"],
                            "description": "Use 'rebuild' after local self-edits, or 'pull_and_rebuild' to git pull from GitHub and rebuild."
                        }
                    },
                    "required": ["action"]
                }),
            },
        ],
    }]
}
