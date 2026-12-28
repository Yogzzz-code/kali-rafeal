use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use colored::Colorize;
use reqwest::Client;
use serde_json::{json, Value};

use crate::gemini::FunctionCall;
use crate::memory::{extract_transcript, SessionStore};

const MAX_COMMAND_OUTPUT_BYTES: usize = 32 * 1024;
const MAX_READ_FILE_BYTES: usize = 64 * 1024;
const MAX_FETCH_URL_BYTES: usize = 32 * 1024;
const MAX_SEARCH_FILE_BYTES: u64 = 512 * 1024;
const MAX_CHAT_TRANSCRIPT_BYTES: usize = 48 * 1024;
const PREVIEW_MAX_LINES: usize = 12;

const IGNORED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    "__pycache__",
];

#[derive(Debug, Clone)]
pub struct FileCheckpoint {
    pub path: PathBuf,
    pub previous_content: Option<Vec<u8>>,
}

pub struct ToolContext<'a> {
    pub auto_approve: bool,
    pub default_timeout_secs: u64,
    pub store: &'a SessionStore,
    pub repo_dir: Option<&'a Path>,
    pub checkpoints: &'a mut Vec<FileCheckpoint>,
}

pub async fn execute_tool(call: &FunctionCall, ctx: &mut ToolContext<'_>) -> Value {
    match call.name.as_str() {
        "run_command" => handle_run_command(&call.args, ctx.auto_approve, ctx.default_timeout_secs),
        "read_file" => handle_read_file(&call.args),
        "edit_file" => handle_edit_file(&call.args, ctx.auto_approve, ctx.checkpoints),
        "write_file" => handle_write_file(&call.args, ctx.auto_approve, ctx.checkpoints),
        "move_file" => handle_move_file(&call.args, ctx.auto_approve),
        "list_dir" => handle_list_dir(&call.args),
        "find_files" => handle_find_files(&call.args),
        "search_text" => handle_search_text(&call.args),
        "fetch_url" => handle_fetch_url(&call.args).await,
        "list_past_chats" => handle_list_past_chats(&call.args, ctx.store),
        "read_past_chat" => handle_read_past_chat(&call.args, ctx.store),
        "self_update" => handle_self_update(&call.args, ctx.auto_approve, ctx.repo_dir),
        other => json!({
            "ok": false,
            "error": format!("Unknown tool: {other}")
        }),
    }
}

pub fn run_self_update_action(
    action: &str,
    auto_approve: bool,
    repo_dir: Option<&Path>,
) -> Value {
    let Some(dir) = repo_dir else {
        return json!({
            "ok": false,
            "error": "Rafeal source directory not detected. Set repo_dir in ~/.rafeal/config.toml or RAFEAL_REPO_DIR."
        });
    };

    let cmd = match action {
        "pull_and_rebuild" => "git pull --ff-only && cargo build --release",
        "rebuild" => "cargo build --release",
        other => {
            return json!({
                "ok": false,
                "error": format!("Unsupported self_update action '{other}'. Use 'rebuild' or 'pull_and_rebuild'.")
            });
        }
    };

    let details = format!("dir: {}\ncmd: {cmd}", dir.display());
    if auto_approve {
        println!(
            "  {} {} {}",
            "·".dimmed(),
            "self_update".bold(),
            format!("{action} in {}", dir.display()).dimmed()
        );
    } else if !confirm_action("self_update", &details) {
        println!("  {} {}", "×".dimmed(), "declined by user".dimmed());
        return json!({
            "ok": false,
            "denied_by_user": true,
            "error": "User declined self-update."
        });
    }

    let result = run_shell_in_dir(cmd, Some(dir), 300);
    if result.get("ok").and_then(Value::as_bool) == Some(true) {
        println!(
            "  {} {}",
            "↳".dimmed(),
            "build succeeded — run /restart to switch to the updated binary".dimmed()
        );
    }
    result
}

pub fn confirm_action(action: &str, details: &str) -> bool {
    println!();
    println!("  {} {}", "confirm".bold().bright_white(), action.white());
    for line in details.lines() {
        println!("  {} {}", "│".dimmed(), line.dimmed());
    }
    print!("  {} ", "proceed? [y/N]:".bright_white());
    let _ = io::stdout().flush();

    let mut input = String::new();
    match io::stdin().read_line(&mut input) {
        Ok(_) => matches!(input.trim().to_ascii_lowercase().as_str(), "y" | "yes"),
        Err(_) => false,
    }
}

fn required_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, Value> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| json!({ "ok": false, "error": format!("Missing string argument '{key}'") }))
}

fn truncate_utf8(input: &str, max_bytes: usize) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_string(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    (format!("{}\n...[truncated]", &input[..end]), true)
}

fn is_high_risk_command(cmd: &str) -> bool {
    let lower = cmd.to_ascii_lowercase();
    let patterns = [
        "rm -rf",
        "rm -fr",
        "sudo ",
        "mkfs",
        "dd if=",
        "chmod -r 777",
        "> /dev/sd",
        "> /dev/nvme",
        "shutdown",
        "reboot",
        ":(){",
    ];
    patterns.iter().any(|p| lower.contains(p))
}

fn run_shell_in_dir(command: &str, cwd: Option<&Path>, timeout_secs: u64) -> Value {
    #[cfg(not(target_os = "windows"))]
    let mut builder = {
        let mut c = Command::new("sh");
        c.arg("-c").arg(command);
        c
    };

    #[cfg(target_os = "windows")]
    let mut builder = {
        let mut c = Command::new("cmd");
        c.args(["/C", command]);
        c
    };

    if let Some(dir) = cwd {
        builder.current_dir(dir);
    }

    let mut child = match builder
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            return json!({
                "ok": false,
                "error": format!("Failed to spawn shell command: {e}")
            });
        }
    };

    let stdout_handle = child.stdout.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_handle = child.stderr.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });

    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Some(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                thread::sleep(Duration::from_millis(25));
            }
            Err(_) => break None,
        }
    };

    let raw_stdout = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let raw_stderr = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    let stdout_str = String::from_utf8_lossy(&raw_stdout);
    let stderr_str = String::from_utf8_lossy(&raw_stderr);
    let (stdout, stdout_trunc) = truncate_utf8(&stdout_str, MAX_COMMAND_OUTPUT_BYTES);
    let (stderr, stderr_trunc) = truncate_utf8(&stderr_str, MAX_COMMAND_OUTPUT_BYTES);

    if timed_out {
        println!(
            "  {} {}",
            "↳".dimmed(),
            format!("timed out after {timeout_secs}s").dimmed()
        );
        return json!({
            "ok": false,
            "timed_out": true,
            "timeout_secs": timeout_secs,
            "stdout": stdout,
            "stderr": stderr,
            "error": format!("Command timed out after {timeout_secs} seconds.")
        });
    }

    let exit_code = status.and_then(|s| s.code()).unwrap_or(-1);
    let ok = status.map(|s| s.success()).unwrap_or(false);
    println!("  {} {}", "↳".dimmed(), format!("exit {exit_code}").dimmed());

    json!({
        "ok": ok,
        "exit_code": exit_code,
        "stdout": stdout,
        "stderr": stderr,
        "truncated": stdout_trunc || stderr_trunc
    })
}

fn handle_run_command(args: &Value, auto_approve: bool, default_timeout_secs: u64) -> Value {
    let command = match required_str(args, "command") {
        Ok(c) => c,
        Err(err) => return err,
    };
    let timeout_secs = args
        .get("timeout_secs")
        .and_then(Value::as_u64)
        .map(|s| s.clamp(1, 300))
        .unwrap_or(default_timeout_secs);

    let high_risk = is_high_risk_command(command);
    if high_risk {
        let details = format!("HIGH RISK (always requires approval)\n{command}");
        if !confirm_action("run_command", &details) {
            println!("  {} {}", "×".dimmed(), "declined by user".dimmed());
            return json!({
                "ok": false,
                "denied_by_user": true,
                "error": "User declined to execute this high-risk command."
            });
        }
    } else if auto_approve {
        println!(
            "  {} {} {}",
            "·".dimmed(),
            "run_command".bold(),
            command.dimmed()
        );
    } else if !confirm_action("run_command", command) {
        println!("  {} {}", "×".dimmed(), "declined by user".dimmed());
        return json!({
            "ok": false,
            "denied_by_user": true,
            "error": "User declined to execute this command."
        });
    }

    run_shell_in_dir(command, None, timeout_secs)
}

fn handle_read_file(args: &Value) -> Value {
    let path = match required_str(args, "path") {
        Ok(p) => p,
        Err(err) => return err,
    };

    println!("  {} {} {}", "·".dimmed(), "read_file".bold(), path.dimmed());

    match fs::read_to_string(path) {
        Ok(content) => {
            let (body, truncated) = truncate_utf8(&content, MAX_READ_FILE_BYTES);
            json!({
                "ok": true,
                "path": path,
                "bytes": content.len(),
                "truncated": truncated,
                "content": body
            })
        }
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            json!({
                "ok": false,
                "path": path,
                "error": e.to_string()
            })
        }
    }
}

fn handle_edit_file(
    args: &Value,
    auto_approve: bool,
    checkpoints: &mut Vec<FileCheckpoint>,
) -> Value {
    let path = match required_str(args, "path") {
        Ok(p) => p,
        Err(err) => return err,
    };
    let old_text = match required_str(args, "old_text") {
        Ok(s) => s,
        Err(err) => return err,
    };
    let new_text = match required_str(args, "new_text") {
        Ok(s) => s,
        Err(err) => return err,
    };

    let original = match fs::read_to_string(path) {
        Ok(content) => content,
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            return json!({
                "ok": false,
                "path": path,
                "error": format!("Failed to read file: {e}")
            });
        }
    };

    let matches = original.matches(old_text).count();
    if matches == 0 {
        return json!({
            "ok": false,
            "path": path,
            "error": "old_text was not found in the file. Read the file first and provide an exact match."
        });
    }
    if matches > 1 {
        return json!({
            "ok": false,
            "path": path,
            "error": format!("old_text matched {matches} times. Include more surrounding lines so it matches uniquely.")
        });
    }

    let updated = original.replacen(old_text, new_text, 1);

    if auto_approve {
        println!(
            "  {} {} {}",
            "·".dimmed(),
            "edit_file".bold(),
            path.dimmed()
        );
    } else {
        let mut diff = format!("path: {path}\n");
        for line in old_text.lines().take(PREVIEW_MAX_LINES) {
            diff.push_str(&format!("- {line}\n"));
        }
        if old_text.lines().count() > PREVIEW_MAX_LINES {
            diff.push_str("- ...\n");
        }
        for line in new_text.lines().take(PREVIEW_MAX_LINES) {
            diff.push_str(&format!("+ {line}\n"));
        }
        if new_text.lines().count() > PREVIEW_MAX_LINES {
            diff.push_str("+ ...\n");
        }
        if !confirm_action("edit_file", diff.trim_end()) {
            println!("  {} {}", "×".dimmed(), "declined by user".dimmed());
            return json!({
                "ok": false,
                "denied_by_user": true,
                "error": "User declined to edit the file."
            });
        }
    }

    let previous_bytes = original.into_bytes();
    match fs::write(path, &updated) {
        Ok(()) => {
            checkpoints.push(FileCheckpoint {
                path: PathBuf::from(path),
                previous_content: Some(previous_bytes),
            });
            println!(
                "  {} {}",
                "↳".dimmed(),
                format!("edited ({} bytes · /undo available)", updated.len()).dimmed()
            );
            json!({
                "ok": true,
                "path": path,
                "replacements": 1,
                "bytes_written": updated.len()
            })
        }
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            json!({
                "ok": false,
                "path": path,
                "error": e.to_string()
            })
        }
    }
}

fn handle_write_file(
    args: &Value,
    auto_approve: bool,
    checkpoints: &mut Vec<FileCheckpoint>,
) -> Value {
    let path = match required_str(args, "path") {
        Ok(p) => p,
        Err(err) => return err,
    };
    let content = match required_str(args, "content") {
        Ok(c) => c,
        Err(err) => return err,
    };

    if auto_approve {
        println!(
            "  {} {} {} {}",
            "·".dimmed(),
            "write_file".bold(),
            path.dimmed(),
            format!("({} bytes)", content.len()).dimmed()
        );
    } else {
        let total_lines = content.lines().count();
        let preview: Vec<&str> = content.lines().take(PREVIEW_MAX_LINES).collect();
        let remaining = total_lines.saturating_sub(PREVIEW_MAX_LINES);
        let mut details = format!("path: {path}\nsize: {} bytes ({total_lines} lines)", content.len());
        if !preview.is_empty() {
            details.push_str("\n--- preview ---\n");
            details.push_str(&preview.join("\n"));
            if remaining > 0 {
                details.push_str(&format!("\n... (+{remaining} more lines)"));
            }
        }
        if !confirm_action("write_file", &details) {
            println!("  {} {}", "×".dimmed(), "declined by user".dimmed());
            return json!({
                "ok": false,
                "denied_by_user": true,
                "error": "User declined to write the file."
            });
        }
    }

    let previous_content = fs::read(path).ok();

    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
                return json!({
                    "ok": false,
                    "path": path,
                    "error": format!("Failed to create parent directories: {e}")
                });
            }
        }
    }

    match fs::write(path, content) {
        Ok(()) => {
            checkpoints.push(FileCheckpoint {
                path: PathBuf::from(path),
                previous_content,
            });
            println!(
                "  {} {}",
                "↳".dimmed(),
                format!("wrote {} bytes · /undo available", content.len()).dimmed()
            );
            json!({
                "ok": true,
                "path": path,
                "bytes_written": content.len()
            })
        }
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            json!({
                "ok": false,
                "path": path,
                "error": e.to_string()
            })
        }
    }
}

fn handle_move_file(args: &Value, auto_approve: bool) -> Value {
    let source = match required_str(args, "source") {
        Ok(s) => s,
        Err(err) => return err,
    };
    let destination = match required_str(args, "destination") {
        Ok(d) => d,
        Err(err) => return err,
    };

    let summary = format!("{source} -> {destination}");
    if auto_approve {
        println!("  {} {} {}", "·".dimmed(), "move_file".bold(), summary.dimmed());
    } else if !confirm_action("move_file", &summary) {
        println!("  {} {}", "×".dimmed(), "declined by user".dimmed());
        return json!({
            "ok": false,
            "denied_by_user": true,
            "error": "User declined to move the file."
        });
    }

    if let Some(parent) = Path::new(destination).parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
                return json!({
                    "ok": false,
                    "error": format!("Failed to create destination parent directories: {e}")
                });
            }
        }
    }

    match fs::rename(source, destination) {
        Ok(()) => {
            println!("  {} {}", "↳".dimmed(), "moved".dimmed());
            json!({
                "ok": true,
                "source": source,
                "destination": destination
            })
        }
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            json!({
                "ok": false,
                "source": source,
                "destination": destination,
                "error": e.to_string()
            })
        }
    }
}

fn handle_list_dir(args: &Value) -> Value {
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let path = if raw_path.trim().is_empty() {
        "."
    } else {
        raw_path
    };

    println!("  {} {} {}", "·".dimmed(), "list_dir".bold(), path.dimmed());

    let read_dir = match fs::read_dir(path) {
        Ok(rd) => rd,
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            return json!({
                "ok": false,
                "path": path,
                "error": e.to_string()
            });
        }
    };

    let mut entries: Vec<(bool, String, Value)> = Vec::new();
    for entry in read_dir.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let meta = entry.metadata().ok();
        let file_type = entry.file_type().ok();

        let (is_dir, kind) = match file_type {
            Some(ft) if ft.is_dir() => (true, "dir"),
            Some(ft) if ft.is_file() => (false, "file"),
            Some(ft) if ft.is_symlink() => (false, "symlink"),
            _ => (false, "other"),
        };

        let size_bytes = if is_dir {
            None
        } else {
            meta.map(|m| m.len())
        };

        entries.push((
            is_dir,
            name.clone(),
            json!({
                "name": name,
                "kind": kind,
                "size_bytes": size_bytes
            }),
        ));
    }

    entries.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let items: Vec<Value> = entries.into_iter().map(|(_, _, v)| v).collect();

    json!({
        "ok": true,
        "path": path,
        "count": items.len(),
        "entries": items
    })
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>, max_files: usize) {
    if out.len() >= max_files {
        return;
    }
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };

    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();

    for path in children {
        if out.len() >= max_files {
            break;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        if path.is_dir() {
            if IGNORED_DIRS.iter().any(|&ig| ig == name.as_ref()) {
                continue;
            }
            collect_files(&path, out, max_files);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn handle_find_files(args: &Value) -> Value {
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = if raw_path.trim().is_empty() { "." } else { raw_path };
    let pattern = args
        .get("pattern")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, 500) as usize)
        .unwrap_or(100);

    println!(
        "  {} {} {}",
        "·".dimmed(),
        "find_files".bold(),
        if pattern.is_empty() {
            root.dimmed()
        } else {
            format!("{root} ({pattern})").dimmed()
        }
    );

    let mut all_files = Vec::new();
    collect_files(Path::new(root), &mut all_files, 5000);

    let mut matched = Vec::new();
    for file in all_files {
        let display = file.to_string_lossy().into_owned();
        if pattern.is_empty() || display.to_ascii_lowercase().contains(&pattern) {
            matched.push(display);
            if matched.len() >= max_results {
                break;
            }
        }
    }

    json!({
        "ok": true,
        "path": root,
        "count": matched.len(),
        "files": matched
    })
}

fn handle_search_text(args: &Value) -> Value {
    let query = match required_str(args, "query") {
        Ok(q) if !q.is_empty() => q,
        Ok(_) => return json!({ "ok": false, "error": "Query cannot be empty." }),
        Err(err) => return err,
    };
    let raw_path = args.get("path").and_then(Value::as_str).unwrap_or(".");
    let root = if raw_path.trim().is_empty() { "." } else { raw_path };
    let max_results = args
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, 200) as usize)
        .unwrap_or(50);

    println!(
        "  {} {} {}",
        "·".dimmed(),
        "search_text".bold(),
        format!("\"{query}\" in {root}").dimmed()
    );

    let needle = query.to_ascii_lowercase();
    let mut files = Vec::new();
    collect_files(Path::new(root), &mut files, 5000);

    let mut matches = Vec::new();
    for file in files {
        if matches.len() >= max_results {
            break;
        }
        let Ok(meta) = fs::metadata(&file) else {
            continue;
        };
        if meta.len() > MAX_SEARCH_FILE_BYTES {
            continue;
        }
        let Ok(content) = fs::read_to_string(&file) else {
            continue;
        };
        for (idx, line) in content.lines().enumerate() {
            if line.to_ascii_lowercase().contains(&needle) {
                let preview: String = line.trim().chars().take(160).collect();
                matches.push(json!({
                    "file": file.to_string_lossy(),
                    "line": idx + 1,
                    "text": preview
                }));
                if matches.len() >= max_results {
                    break;
                }
            }
        }
    }

    json!({
        "ok": true,
        "query": query,
        "count": matches.len(),
        "matches": matches
    })
}

async fn handle_fetch_url(args: &Value) -> Value {
    let url = match required_str(args, "url") {
        Ok(u) => u.trim(),
        Err(err) => return err,
    };

    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return json!({
            "ok": false,
            "error": "Only http:// and https:// URLs are supported."
        });
    }

    println!("  {} {} {}", "·".dimmed(), "fetch_url".bold(), url.dimmed());

    let client = match Client::builder()
        .timeout(Duration::from_secs(20))
        .user_agent("rafeal/0.4.0")
        .build()
    {
        Ok(c) => c,
        Err(e) => return json!({ "ok": false, "error": format!("HTTP client error: {e}") }),
    };

    let response = match client.get(url).send().await {
        Ok(r) => r,
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            return json!({ "ok": false, "url": url, "error": format!("Fetch failed: {e}") });
        }
    };

    let status = response.status().as_u16();
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    let raw_body = match response.text().await {
        Ok(t) => t,
        Err(e) => return json!({ "ok": false, "url": url, "error": format!("Read failed: {e}") }),
    };

    let cleaned = if content_type.contains("text/html") {
        strip_html_tags(&raw_body)
    } else {
        raw_body
    };

    let (body, truncated) = truncate_utf8(&cleaned, MAX_FETCH_URL_BYTES);
    println!("  {} {}", "↳".dimmed(), format!("HTTP {status}").dimmed());

    json!({
        "ok": (200..300).contains(&status),
        "url": url,
        "status": status,
        "truncated": truncated,
        "content": body
    })
}

fn strip_html_tags(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let mut in_tag = false;
    let mut prev_space = false;

    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            }
            _ if in_tag => {}
            c if c.is_whitespace() => {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            }
            c => {
                out.push(c);
                prev_space = false;
            }
        }
    }
    out.trim().to_string()
}

fn handle_list_past_chats(args: &Value, store: &SessionStore) -> Value {
    let query = args.get("query").and_then(Value::as_str).unwrap_or("");
    let limit = args
        .get("limit")
        .and_then(Value::as_u64)
        .map(|n| n.clamp(1, 50) as usize)
        .unwrap_or(10);

    if query.trim().is_empty() {
        println!("  {} {}", "·".dimmed(), "list_past_chats".bold());
    } else {
        println!(
            "  {} {} {}",
            "·".dimmed(),
            "list_past_chats".bold(),
            format!("query=\"{query}\"").dimmed()
        );
    }

    match store.search(query, limit) {
        Ok(hits) => {
            let items: Vec<Value> = hits
                .into_iter()
                .map(|h| {
                    json!({
                        "session_id": h.summary.id,
                        "title": h.summary.title,
                        "model": h.summary.model,
                        "updated_at": h.summary.updated_at,
                        "message_count": h.summary.message_count,
                        "snippet": h.snippet
                    })
                })
                .collect();
            json!({
                "ok": true,
                "count": items.len(),
                "sessions": items
            })
        }
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            json!({ "ok": false, "error": e })
        }
    }
}

fn handle_read_past_chat(args: &Value, store: &SessionStore) -> Value {
    let selector = match required_str(args, "session_id") {
        Ok(s) => s,
        Err(err) => return err,
    };

    println!(
        "  {} {} {}",
        "·".dimmed(),
        "read_past_chat".bold(),
        selector.dimmed()
    );

    let resolved = match store.resolve_selector(selector) {
        Ok(id) => id,
        Err(e) => return json!({ "ok": false, "error": e }),
    };

    match store.load(&resolved) {
        Ok(chat) => {
            let transcript_lines: Vec<String> = extract_transcript(&chat.history)
                .into_iter()
                .map(|e| format!("[{}] {}", e.role, e.text))
                .collect();
            let full = transcript_lines.join("\n\n");
            let (body, truncated) = truncate_utf8(&full, MAX_CHAT_TRANSCRIPT_BYTES);
            json!({
                "ok": true,
                "session_id": chat.id,
                "title": chat.title,
                "created_at": chat.created_at,
                "updated_at": chat.updated_at,
                "truncated": truncated,
                "transcript": body
            })
        }
        Err(e) => {
            println!("  {} {}", "↳".dimmed(), format!("error: {e}").dimmed());
            json!({ "ok": false, "error": e })
        }
    }
}

fn handle_self_update(args: &Value, auto_approve: bool, repo_dir: Option<&Path>) -> Value {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("rebuild");
    run_self_update_action(action, auto_approve, repo_dir)
}
