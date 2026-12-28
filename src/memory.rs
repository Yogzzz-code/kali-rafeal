use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::gemini::Content;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: String,
    pub title: String,
    pub model: String,
    pub created_at: String,
    pub updated_at: String,
    pub history: Vec<Content>,
}

#[derive(Debug, Clone)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub model: String,
    pub updated_at: String,
    pub message_count: usize,
}

#[derive(Debug, Clone)]
pub struct TranscriptEntry {
    pub role: String,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub summary: SessionSummary,
    pub snippet: String,
}

#[derive(Debug, Clone)]
pub struct SessionStore {
    base_dir: PathBuf,
    sessions_dir: PathBuf,
}

impl SessionStore {
    pub fn new() -> Result<Self, String> {
        let base_dir = resolve_base_dir();
        let sessions_dir = base_dir.join("sessions");
        fs::create_dir_all(&sessions_dir).map_err(|e| {
            format!(
                "Failed to create session directory '{}': {e}",
                sessions_dir.display()
            )
        })?;
        Ok(Self {
            base_dir,
            sessions_dir,
        })
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    pub fn sessions_dir(&self) -> &Path {
        &self.sessions_dir
    }

    pub fn repl_history_path(&self) -> PathBuf {
        self.base_dir.join("repl_history.txt")
    }

    pub fn new_session(&self, model: &str) -> ChatSession {
        let (y, m, d, hh, mm, ss) = utc_now_parts();
        let timestamp = format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02} UTC");
        let base_id = format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}");

        let mut id = base_id.clone();
        let mut suffix = 1u32;
        while self.session_path(&id).exists() {
            id = format!("{base_id}-{suffix}");
            suffix += 1;
        }

        ChatSession {
            id,
            title: "untitled chat".to_string(),
            model: model.to_string(),
            created_at: timestamp.clone(),
            updated_at: timestamp,
            history: Vec::new(),
        }
    }

    pub fn save(&self, session: &ChatSession) -> Result<(), String> {
        if session.history.is_empty() {
            return Ok(());
        }
        let target = self.session_path(&session.id);
        let tmp = self.sessions_dir.join(format!(".{}.tmp", session.id));
        let json = serde_json::to_string_pretty(session)
            .map_err(|e| format!("Failed to serialize chat session: {e}"))?;
        fs::write(&tmp, json)
            .map_err(|e| format!("Failed to write temporary session file: {e}"))?;
        fs::rename(&tmp, &target)
            .map_err(|e| format!("Failed to save session '{}': {e}", target.display()))?;
        Ok(())
    }

    pub fn load(&self, session_id: &str) -> Result<ChatSession, String> {
        let path = self.session_path(session_id);
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("Failed to read session '{session_id}': {e}"))?;
        serde_json::from_str::<ChatSession>(&raw)
            .map_err(|e| format!("Failed to parse session '{session_id}': {e}"))
    }

    pub fn delete(&self, session_id: &str) -> Result<(), String> {
        let path = self.session_path(session_id);
        fs::remove_file(&path)
            .map_err(|e| format!("Failed to delete session '{session_id}': {e}"))
    }

    pub fn list_summaries(&self) -> Result<Vec<SessionSummary>, String> {
        let entries = fs::read_dir(&self.sessions_dir).map_err(|e| {
            format!(
                "Failed to read sessions directory '{}': {e}",
                self.sessions_dir.display()
            )
        })?;

        let mut sessions: Vec<SessionSummary> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(chat) = serde_json::from_str::<ChatSession>(&raw) else {
                continue;
            };
            sessions.push(summarize_session(&chat));
        }

        sessions.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        Ok(sessions)
    }

    pub fn resolve_selector(&self, selector: &str) -> Result<String, String> {
        let clean = selector.trim().trim_start_matches('#');
        if clean.is_empty() {
            return Err("Please provide a session number or ID (see /sessions).".to_string());
        }

        let summaries = self.list_summaries()?;
        if summaries.is_empty() {
            return Err("No saved chats found yet.".to_string());
        }

        if let Ok(index) = clean.parse::<usize>() {
            if index >= 1 && index <= summaries.len() {
                return Ok(summaries[index - 1].id.clone());
            }
        }

        if let Some(exact) = summaries.iter().find(|s| s.id == clean) {
            return Ok(exact.id.clone());
        }

        let matches: Vec<&SessionSummary> = summaries
            .iter()
            .filter(|s| s.id.starts_with(clean))
            .collect();

        match matches.len() {
            1 => Ok(matches[0].id.clone()),
            0 => Err(format!(
                "No saved chat matches '{selector}'. Run /sessions to list saved chats."
            )),
            _ => Err(format!(
                "Selector '{selector}' matches multiple sessions. Use a longer ID or #number."
            )),
        }
    }

    pub fn search(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>, String> {
        let needle = query.trim().to_ascii_lowercase();
        let summaries = self.list_summaries()?;
        let mut hits = Vec::new();

        for summary in summaries {
            if hits.len() >= limit {
                break;
            }
            if needle.is_empty() {
                hits.push(SearchHit {
                    summary,
                    snippet: String::new(),
                });
                continue;
            }

            let Ok(chat) = self.load(&summary.id) else {
                continue;
            };

            if chat.title.to_ascii_lowercase().contains(&needle) {
                hits.push(SearchHit {
                    summary,
                    snippet: format!("title: {}", chat.title),
                });
                continue;
            }

            for entry in extract_transcript(&chat.history) {
                let lower = entry.text.to_ascii_lowercase();
                if let Some(byte_pos) = lower.find(&needle) {
                    let snippet = excerpt_around(&entry.text, byte_pos, 100);
                    hits.push(SearchHit {
                        summary,
                        snippet: format!("{}: {}", entry.role, snippet),
                    });
                    break;
                }
            }
        }

        Ok(hits)
    }

    fn session_path(&self, session_id: &str) -> PathBuf {
        self.sessions_dir.join(format!("{session_id}.json"))
    }
}

pub fn utc_now_string() -> String {
    let (y, m, d, hh, mm, ss) = utc_now_parts();
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}:{ss:02} UTC")
}

pub fn derive_title(text: &str) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut title: String = collapsed.chars().take(60).collect();
    if collapsed.chars().count() > 60 {
        title.push_str("...");
    }
    if title.is_empty() {
        "untitled chat".to_string()
    } else {
        title
    }
}

pub fn extract_transcript(history: &[Content]) -> Vec<TranscriptEntry> {
    let mut entries = Vec::new();

    for content in history {
        let role = content.role.as_deref().unwrap_or("model");
        for part in &content.parts {
            if part.thought == Some(true) {
                continue;
            }
            if let Some(text) = &part.text {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    let label = if role == "user" { "you" } else { "rafeal" };
                    entries.push(TranscriptEntry {
                        role: label.to_string(),
                        text: trimmed.to_string(),
                    });
                }
            }
            if let Some(fc) = &part.function_call {
                entries.push(TranscriptEntry {
                    role: "tool".to_string(),
                    text: format!("{}({})", fc.name, compact_args(&fc.args)),
                });
            }
        }
    }

    entries
}

pub fn load_project_instructions() -> Option<(PathBuf, String)> {
    let candidate = PathBuf::from("RAFEAL.md");
    let raw = fs::read_to_string(&candidate).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    const MAX_BYTES: usize = 16 * 1024;
    let body = if trimmed.len() <= MAX_BYTES {
        trimmed.to_string()
    } else {
        let mut end = MAX_BYTES;
        while end > 0 && !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}\n...[RAFEAL.md truncated]", &trimmed[..end])
    };
    Some((candidate, body))
}

fn summarize_session(chat: &ChatSession) -> SessionSummary {
    let message_count = extract_transcript(&chat.history)
        .iter()
        .filter(|e| e.role == "you" || e.role == "rafeal")
        .count();

    SessionSummary {
        id: chat.id.clone(),
        title: chat.title.clone(),
        model: chat.model.clone(),
        updated_at: chat.updated_at.clone(),
        message_count,
    }
}

fn compact_args(args: &serde_json::Value) -> String {
    let raw = args.to_string();
    if raw.chars().count() <= 80 {
        raw
    } else {
        let cut: String = raw.chars().take(80).collect();
        format!("{cut}...")
    }
}

fn excerpt_around(text: &str, match_byte: usize, max_chars: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }

    let approx_char = text
        .get(..match_byte.min(text.len()))
        .map(|s| s.chars().count())
        .unwrap_or(0);
    let half = max_chars / 2;
    let start = approx_char.saturating_sub(half);
    let slice: String = collapsed.chars().skip(start).take(max_chars).collect();

    match (start > 0, start + max_chars < collapsed.chars().count()) {
        (true, true) => format!("...{slice}..."),
        (true, false) => format!("...{slice}"),
        (false, true) => format!("{slice}..."),
        (false, false) => slice,
    }
}

fn resolve_base_dir() -> PathBuf {
    if let Some(custom) = env::var_os("RAFEAL_HOME") {
        if !custom.is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
        if !home.is_empty() {
            return PathBuf::from(home).join(".rafeal");
        }
    }
    PathBuf::from(".rafeal")
}

fn utc_now_parts() -> (i64, u32, u32, u32, u32, u32) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = (rem / 3600) as u32;
    let min = ((rem % 3600) / 60) as u32;
    let sec = (rem % 60) as u32;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    (year, m as u32, d as u32, hour, min, sec)
}
