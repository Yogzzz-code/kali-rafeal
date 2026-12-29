use std::time::Duration;

use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::gemini::{all_tool_specs, Content, Part, StreamResult, UsageMetadata};

pub struct LocalClient {
    http: Client,
    base_url: String,
    api_key: Option<String>,
    system_prompt: String,
    tools_json: Vec<Value>,
}

#[derive(Debug, Default)]
struct ToolCallAcc {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Debug, Deserialize)]
struct ChatChunk {
    #[serde(default)]
    choices: Vec<ChunkChoice>,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct ChunkChoice {
    #[serde(default)]
    delta: ChunkDelta,
}

#[derive(Debug, Default, Deserialize)]
struct ChunkDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChunkToolCall>>,
}

#[derive(Debug, Deserialize)]
struct ChunkToolCall {
    #[serde(default)]
    index: Option<usize>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<ChunkToolFunction>,
}

#[derive(Debug, Deserialize)]
struct ChunkToolFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    total_tokens: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct ModelsListResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    id: String,
}

#[derive(Debug, Deserialize)]
struct NonStreamResponse {
    #[serde(default)]
    choices: Vec<NonStreamChoice>,
}

#[derive(Debug, Deserialize)]
struct NonStreamChoice {
    message: Option<NonStreamMessage>,
}

#[derive(Debug, Deserialize)]
struct NonStreamMessage {
    content: Option<String>,
}

impl LocalClient {
    pub fn new(
        base_url: String,
        api_key: Option<String>,
        system_prompt: String,
    ) -> Result<Self, String> {
        let http = Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .map_err(|e| format!("Failed to initialize local HTTP client: {e}"))?;

        let tools_json = all_tool_specs()
            .into_iter()
            .map(|spec| {
                json!({
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": spec.parameters
                    }
                })
            })
            .collect();

        Ok(Self {
            http,
            base_url: normalize_base_url(&base_url),
            api_key,
            system_prompt,
            tools_json,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn set_base_url(&mut self, url: String) {
        self.base_url = normalize_base_url(&url);
    }

    pub async fn list_models(&self) -> Result<Vec<String>, String> {
        let url = format!("{}/models", self.base_url);
        let mut req = self.http.get(&url);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().await.map_err(|e| {
            format!(
                "Could not reach local server at '{}': {e}\n  Hint: start Ollama (`ollama serve`) or llama-server (`llama-server -m <model.gguf> --port 8080 --jinja`).",
                self.base_url
            )
        })?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| format!("Failed to read /models response: {e}"))?;

        if !status.is_success() {
            return Err(format!("Local server error (HTTP {status}): {body}"));
        }

        let parsed: ModelsListResponse = serde_json::from_str(&body)
            .map_err(|e| format!("Failed to parse /models JSON: {e}"))?;

        Ok(parsed.data.into_iter().map(|m| m.id).collect())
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
        let url = format!("{}/chat/completions", self.base_url);
        let messages = contents_to_openai_messages(&self.system_prompt, contents);

        let payload = json!({
            "model": model,
            "messages": messages,
            "tools": self.tools_json,
            "stream": true,
            "stream_options": { "include_usage": true }
        });

        let mut req = self.http.post(&url).json(&payload);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let mut response = req.send().await.map_err(|e| {
            format!(
                "Could not connect to local LLM at '{url}': {e}\n  Start Ollama (`ollama serve`) or llama-server (`llama-server -m <model.gguf> --port 8080 --jinja`), or switch with `/endpoint <url>` or `/backend gemini`."
            )
        })?;

        let status = response.status();
        if !status.is_success() {
            let body = response
                .text()
                .await
                .unwrap_or_else(|_| String::from("<unreadable error body>"));
            return Err(format!("Local LLM error (HTTP {status}): {body}"));
        }

        let mut raw_buf: Vec<u8> = Vec::new();
        let mut full_text = String::new();
        let mut tool_calls: Vec<ToolCallAcc> = Vec::new();
        let mut usage: Option<UsageMetadata> = None;
        let mut streamed_text = false;

        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| format!("Local stream interrupted: {e}"))?
        {
            raw_buf.extend_from_slice(&chunk);
            while let Some(nl_pos) = raw_buf.iter().position(|&b| b == b'\n') {
                let line_bytes: Vec<u8> = raw_buf.drain(..=nl_pos).collect();
                let line = String::from_utf8_lossy(&line_bytes);
                process_openai_sse_line(
                    &line,
                    &mut full_text,
                    &mut tool_calls,
                    &mut usage,
                    &mut streamed_text,
                    &mut on_text,
                );
            }
        }

        if !raw_buf.is_empty() {
            let line = String::from_utf8_lossy(&raw_buf);
            process_openai_sse_line(
                &line,
                &mut full_text,
                &mut tool_calls,
                &mut usage,
                &mut streamed_text,
                &mut on_text,
            );
        }

        let mut parts: Vec<Part> = Vec::new();

        // Fallback parser for Qwen-style <tool_call>{"name":...,"arguments":...}</tool_call> tags
        // when a local runtime doesn't convert them into structured `tool_calls`.
        if tool_calls.is_empty() && full_text.contains("<tool_call>") {
            let (cleaned_text, extracted) = extract_xml_tool_calls(&full_text);
            if !cleaned_text.trim().is_empty() {
                parts.push(Part::text(cleaned_text));
            }
            for (idx, (name, args)) in extracted.into_iter().enumerate() {
                parts.push(Part::function_call(
                    Some(format!("local_call_{}", idx + 1)),
                    name,
                    args,
                ));
            }
        } else {
            if !full_text.is_empty() {
                parts.push(Part::text(full_text));
            }
            for (idx, acc) in tool_calls.into_iter().enumerate() {
                if acc.name.is_empty() {
                    continue;
                }
                let id = if acc.id.is_empty() {
                    format!("local_call_{}", idx + 1)
                } else {
                    acc.id
                };
                let args = serde_json::from_str::<Value>(&acc.arguments)
                    .unwrap_or_else(|_| json!({}));
                parts.push(Part::function_call(Some(id), acc.name, args));
            }
        }

        if parts.is_empty() {
            return Err("Local LLM returned an empty response.".to_string());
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
        let url = format!("{}/chat/completions", self.base_url);
        let prompt = format!(
            "Summarize this terminal assistant session into a compact, dense continuation brief \
             (under 250 words). Preserve key goals, files created or modified, commands run, \
             decisions made, and any open next steps:\n\n{transcript}"
        );
        let payload = json!({
            "model": model,
            "messages": [
                { "role": "user", "content": prompt }
            ],
            "stream": false
        });

        let mut req = self.http.post(&url).json(&payload);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .map_err(|e| format!("Local compaction request failed: {e}"))?;

        let status = resp.status();
        let body = resp
            .text()
            .await
            .map_err(|e| format!("Failed to read compaction body: {e}"))?;

        if !status.is_success() {
            return Err(format!("Local LLM error (HTTP {status}): {body}"));
        }

        let parsed: NonStreamResponse = serde_json::from_str(&body)
            .map_err(|e| format!("Failed to parse compaction JSON: {e}"))?;

        let text = parsed
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message)
            .and_then(|m| m.content)
            .unwrap_or_default();

        let trimmed = text.trim();
        if trimmed.is_empty() {
            Err("Local model returned an empty compaction summary.".to_string())
        } else {
            Ok(trimmed.to_string())
        }
    }
}

fn normalize_base_url(raw: &str) -> String {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.ends_with("/v1") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/v1")
    }
}

fn process_openai_sse_line<F>(
    line: &str,
    full_text: &mut String,
    tool_calls: &mut Vec<ToolCallAcc>,
    usage: &mut Option<UsageMetadata>,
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

    let Ok(parsed) = serde_json::from_str::<ChatChunk>(payload) else {
        return;
    };

    if let Some(u) = parsed.usage {
        *usage = Some(UsageMetadata {
            prompt_token_count: u.prompt_tokens,
            candidates_token_count: u.completion_tokens,
            total_token_count: u.total_tokens,
        });
    }

    if let Some(choice) = parsed.choices.into_iter().next() {
        if let Some(text) = choice.delta.content {
            if !text.is_empty() {
                on_text(&text);
                full_text.push_str(&text);
                *streamed_text = true;
            }
        }
        if let Some(tcs) = choice.delta.tool_calls {
            for tc in tcs {
                let idx = tc.index.unwrap_or(0);
                while tool_calls.len() <= idx {
                    tool_calls.push(ToolCallAcc::default());
                }
                let acc = &mut tool_calls[idx];
                if let Some(id) = tc.id {
                    if !id.is_empty() {
                        acc.id = id;
                    }
                }
                if let Some(func) = tc.function {
                    if let Some(name) = func.name {
                        if !name.is_empty() {
                            acc.name.push_str(&name);
                        }
                    }
                    if let Some(args) = func.arguments {
                        acc.arguments.push_str(&args);
                    }
                }
            }
        }
    }
}

fn contents_to_openai_messages(system_prompt: &str, contents: &[Content]) -> Vec<Value> {
    let mut messages = vec![json!({
        "role": "system",
        "content": system_prompt
    })];

    let mut fallback_call_counter = 0usize;

    for content in contents {
        let role = content.role.as_deref().unwrap_or("model");

        if role == "user" {
            let mut user_texts = Vec::new();
            for part in &content.parts {
                if let Some(fr) = &part.function_response {
                    let call_id = fr
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", fr.name));
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": fr.name,
                        "content": fr.response.to_string()
                    }));
                } else if let Some(text) = &part.text {
                    if !text.is_empty() {
                        user_texts.push(text.as_str());
                    }
                }
            }
            if !user_texts.is_empty() {
                messages.push(json!({
                    "role": "user",
                    "content": user_texts.join("\n")
                }));
            }
        } else {
            let mut assistant_texts = Vec::new();
            let mut oai_tool_calls = Vec::new();

            for part in &content.parts {
                if part.thought == Some(true) {
                    continue;
                }
                if let Some(text) = &part.text {
                    if !text.is_empty() {
                        assistant_texts.push(text.as_str());
                    }
                }
                if let Some(fc) = &part.function_call {
                    fallback_call_counter += 1;
                    let id = fc
                        .id
                        .clone()
                        .unwrap_or_else(|| format!("call_{fallback_call_counter}"));
                    oai_tool_calls.push(json!({
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": fc.name,
                            "arguments": fc.args.to_string()
                        }
                    }));
                }
            }

            let joined = assistant_texts.join("");
            if !oai_tool_calls.is_empty() {
                let content_val = if joined.is_empty() {
                    Value::Null
                } else {
                    Value::String(joined)
                };
                messages.push(json!({
                    "role": "assistant",
                    "content": content_val,
                    "tool_calls": oai_tool_calls
                }));
            } else if !joined.is_empty() {
                messages.push(json!({
                    "role": "assistant",
                    "content": joined
                }));
            }
        }
    }

    messages
}

fn extract_xml_tool_calls(text: &str) -> (String, Vec<(String, Value)>) {
    let mut remaining = text;
    let mut cleaned = String::new();
    let mut calls = Vec::new();

    while let Some(start) = remaining.find("<tool_call>") {
        cleaned.push_str(&remaining[..start]);
        let after_open = &remaining[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            cleaned.push_str(&remaining[start..]);
            remaining = "";
            break;
        };
        let inner = after_open[..end].trim();
        if let Ok(val) = serde_json::from_str::<Value>(inner) {
            if let Some(name) = val.get("name").and_then(Value::as_str) {
                let args = val
                    .get("arguments")
                    .or_else(|| val.get("args"))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                calls.push((name.to_string(), args));
            }
        }
        remaining = &after_open[end + "</tool_call>".len()..];
    }
    cleaned.push_str(remaining);

    (cleaned, calls)
}
