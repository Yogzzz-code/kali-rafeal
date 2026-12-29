mod config;
mod gemini;
mod llm;
mod local;
mod memory;
mod state;
mod tools;

use std::env;
use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::process::ExitCode;

use colored::Colorize;
use rustyline::error::ReadlineError;
use rustyline::DefaultEditor;

use crate::config::AppConfig;
use crate::gemini::{build_system_prompt, GeminiClient, Part};
use crate::llm::{BackendKind, LlmRouter};
use crate::local::LocalClient;
use crate::memory::{extract_transcript, load_project_instructions, ChatSession, SessionStore};
use crate::state::SessionState;
use crate::tools::ToolContext;

const DEFAULT_LOCAL_BASE_URL: &str = "http://127.0.0.1:11434/v1";
const DEFAULT_LOCAL_MODEL: &str = "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4";
const DEFAULT_GEMINI_MODEL: &str = "gemini-3.5-flash-lite";
const VERSION: &str = env!("CARGO_PKG_VERSION");
const MAX_PIPED_STDIN_BYTES: usize = 64 * 1024;
const MAX_MENTION_FILE_BYTES: usize = 48 * 1024;

struct CliOptions {
    one_shot_prompt: Option<String>,
    backend_override: Option<BackendKind>,
    base_url_override: Option<String>,
    model_override: Option<String>,
    auto_approve: bool,
    show_help: bool,
    show_version: bool,
}

fn parse_backend_name(name: &str) -> Result<BackendKind, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "local" | "offline" | "ollama" | "llama" => Ok(BackendKind::Local),
        "gemini" | "cloud" => Ok(BackendKind::Gemini),
        other => Err(format!(
            "Unknown backend '{other}'. Use 'local' or 'gemini'."
        )),
    }
}

fn parse_cli_args() -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        one_shot_prompt: None,
        backend_override: None,
        base_url_override: None,
        model_override: None,
        auto_approve: false,
        show_help: false,
        show_version: false,
    };

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => opts.show_help = true,
            "-V" | "--version" => opts.show_version = true,
            "--auto" | "-y" => opts.auto_approve = true,
            "--local" | "--offline" => opts.backend_override = Some(BackendKind::Local),
            "--gemini" | "--cloud" => opts.backend_override = Some(BackendKind::Gemini),
            "-b" | "--backend" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "Missing backend name after --backend (use 'local' or 'gemini').".to_string())?;
                opts.backend_override = Some(parse_backend_name(&raw)?);
            }
            "--base-url" => {
                let url = args
                    .next()
                    .ok_or_else(|| "Missing URL after --base-url.".to_string())?;
                opts.base_url_override = Some(url);
            }
            "-p" | "--prompt" => {
                let prompt = args
                    .next()
                    .ok_or_else(|| "Missing prompt text after -p / --prompt.".to_string())?;
                opts.one_shot_prompt = Some(prompt);
            }
            "-m" | "--model" => {
                let model = args
                    .next()
                    .ok_or_else(|| "Missing model name after -m / --model.".to_string())?;
                opts.model_override = Some(model);
            }
            other if other.starts_with('-') => {
                return Err(format!(
                    "Unknown flag '{other}'. Run `rafeal --help` for usage."
                ));
            }
            positional => {
                opts.one_shot_prompt = Some(match opts.one_shot_prompt {
                    Some(existing) => format!("{existing} {positional}"),
                    None => positional.to_string(),
                });
            }
        }
    }

    Ok(opts)
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = match parse_cli_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{} {e}", "error:".bold().bright_white());
            return ExitCode::FAILURE;
        }
    };

    if cli.show_version {
        println!("rafeal proto v5 ({VERSION})");
        return ExitCode::SUCCESS;
    }

    if cli.show_help {
        print_cli_help();
        return ExitCode::SUCCESS;
    }

    let store = match SessionStore::new() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{} {e}", "error:".bold().bright_white());
            return ExitCode::FAILURE;
        }
    };

    let app_config = AppConfig::load(store.base_dir());

    let backend = if let Some(b) = cli.backend_override {
        b
    } else if let Ok(env_b) = env::var("RAFEAL_BACKEND") {
        match parse_backend_name(&env_b) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("{} {e}", "error:".bold().bright_white());
                return ExitCode::FAILURE;
            }
        }
    } else if let Some(cfg_b) = app_config.backend.as_deref() {
        parse_backend_name(cfg_b).unwrap_or(BackendKind::Local)
    } else {
        BackendKind::Local
    };

    let local_base_url = cli
        .base_url_override
        .or_else(|| {
            env::var("RAFEAL_BASE_URL")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| app_config.local_base_url.clone())
        .unwrap_or_else(|| DEFAULT_LOCAL_BASE_URL.to_string());

    let mut local_model = env::var("RAFEAL_LOCAL_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| app_config.local_model.clone())
        .unwrap_or_else(|| DEFAULT_LOCAL_MODEL.to_string());

    let mut gemini_model = env::var("GEMINI_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| app_config.gemini_model.clone())
        .unwrap_or_else(|| DEFAULT_GEMINI_MODEL.to_string());

    if let Some(m) = cli.model_override {
        match backend {
            BackendKind::Local => local_model = m,
            BackendKind::Gemini => gemini_model = m,
        }
    }

    let project_instructions = load_project_instructions();
    let has_project_instructions = project_instructions.is_some();
    let system_prompt = build_system_prompt(
        project_instructions.as_ref().map(|(_, text)| text.as_str()),
        app_config.system_prompt.as_deref(),
        app_config.repo_dir.as_deref(),
    );

    let local_api_key = env::var("RAFEAL_LOCAL_API_KEY")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| app_config.local_api_key.clone());

    let local_client = match LocalClient::new(local_base_url, local_api_key, system_prompt.clone())
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{} {e}", "error:".bold().bright_white());
            return ExitCode::FAILURE;
        }
    };

    let gemini_client = match env::var("GEMINI_API_KEY")
        .ok()
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
    {
        Some(key) => match GeminiClient::new(key, &system_prompt) {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("{} {e}", "error:".bold().bright_white());
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    if backend == BackendKind::Gemini && gemini_client.is_none() {
        eprintln!(
            "{} GEMINI_API_KEY is not set. Export it or run offline with `rafeal --local`.",
            "error:".bold().bright_white()
        );
        return ExitCode::FAILURE;
    }

    let mut router = LlmRouter {
        local: local_client,
        gemini: gemini_client,
    };

    let mut state = SessionState::new(
        backend,
        local_model,
        gemini_model,
        store,
        app_config,
        has_project_instructions,
    );
    state.auto_approve = cli.auto_approve;

    let piped_stdin = if !io::stdin().is_terminal() {
        let mut buf = String::new();
        let _ = io::stdin().read_to_string(&mut buf);
        let trimmed = buf.trim();
        if trimmed.is_empty() {
            None
        } else if trimmed.len() > MAX_PIPED_STDIN_BYTES {
            let mut end = MAX_PIPED_STDIN_BYTES;
            while end > 0 && !trimmed.is_char_boundary(end) {
                end -= 1;
            }
            Some(format!("{}\n...[stdin truncated]", &trimmed[..end]))
        } else {
            Some(trimmed.to_string())
        }
    } else {
        None
    };

    if cli.one_shot_prompt.is_some() || piped_stdin.is_some() {
        let prompt = match (piped_stdin, cli.one_shot_prompt) {
            (Some(stdin_text), Some(p)) => {
                format!("{p}\n\n[Piped stdin]\n```\n{stdin_text}\n```")
            }
            (Some(stdin_text), None) => stdin_text,
            (None, Some(p)) => p,
            (None, None) => unreachable!(),
        };
        let expanded = expand_file_mentions(&prompt);
        run_agent_turn(&router, &mut state, &expanded).await;
        let _ = state.save_current();
        return ExitCode::SUCCESS;
    }

    let mut editor = match DefaultEditor::new() {
        Ok(ed) => ed,
        Err(e) => {
            eprintln!(
                "{} Failed to initialize terminal editor: {e}",
                "error:".bold().bright_white()
            );
            return ExitCode::FAILURE;
        }
    };

    let repl_history_path = state.store.repl_history_path();
    let _ = editor.load_history(&repl_history_path);

    print_banner(&state, &router);

    loop {
        let mode_tag = match state.backend {
            BackendKind::Local => "local",
            BackendKind::Gemini => "gemini",
        };
        let prompt = if state.auto_approve {
            format!(
                "{} {} {} ",
                "❯".bold().bright_white(),
                format!("[{mode_tag}]").dimmed(),
                "[auto]".dimmed()
            )
        } else {
            format!(
                "{} {} ",
                "❯".bold().bright_white(),
                format!("[{mode_tag}]").dimmed()
            )
        };

        match editor.readline(&prompt) {
            Ok(line) => {
                let input = line.trim();
                if input.is_empty() {
                    continue;
                }
                let _ = editor.add_history_entry(input);

                if input.starts_with('/') {
                    if handle_slash_command(
                        input,
                        &mut router,
                        &mut state,
                        &mut editor,
                        &repl_history_path,
                    )
                    .await
                    {
                        break;
                    }
                    continue;
                }

                let expanded = expand_file_mentions(input);
                run_agent_turn(&router, &mut state, &expanded).await;
            }
            Err(ReadlineError::Interrupted) => {
                println!("{}", "^C".dimmed());
                continue;
            }
            Err(ReadlineError::Eof) => {
                let _ = state.save_current();
                println!("{}", "bye.".dimmed());
                break;
            }
            Err(e) => {
                eprintln!("{} {e}", "readline error:".bold().bright_white());
                break;
            }
        }
    }

    let _ = state.save_current();
    let _ = editor.save_history(&repl_history_path);
    ExitCode::SUCCESS
}

fn print_cli_help() {
    println!("rafeal proto v5 ({VERSION}) — offline-first terminal AI coding & system assistant");
    println!();
    println!("USAGE:");
    println!("  rafeal                         Start interactive REPL (defaults to offline local model)");
    println!("  rafeal --gemini                Start using Google Gemini cloud backend");
    println!("  rafeal -p \"<prompt>\"           Run a single prompt and exit");
    println!("  <cmd> | rafeal -p \"<prompt>\"   Pipe command output into Rafeal");
    println!();
    println!("OPTIONS:");
    println!("  --local, --offline    Use local OpenAI-compatible server (Ollama / llama-server)");
    println!("  --gemini, --cloud     Use Google Gemini API (requires GEMINI_API_KEY)");
    println!("  -b, --backend <NAME>  Select backend: 'local' or 'gemini'");
    println!("  --base-url <URL>      Local server URL (default: {DEFAULT_LOCAL_BASE_URL})");
    println!("  -m, --model <NAME>    Override model for the active backend");
    println!("  -p, --prompt <TEXT>   Run one-shot prompt");
    println!("  -y, --auto            Auto-approve non-high-risk tool actions");
    println!("  -V, --version         Print version");
    println!("  -h, --help            Print help");
}

fn print_banner(state: &SessionState, router: &LlmRouter) {
    let saved_count = state
        .store
        .list_summaries()
        .map(|list| list.len())
        .unwrap_or(0);
    let project_tag = if state.has_project_instructions {
        "  ·  RAFEAL.md loaded"
    } else {
        ""
    };
    let backend_detail = match state.backend {
        BackendKind::Local => format!("local ({})", router.local.base_url()),
        BackendKind::Gemini => "gemini (cloud)".to_string(),
    };

    println!();
    println!("{}", "rafeal proto v5".bold().bright_white());
    println!(
        "{}",
        format!(
            "backend: {}  ·  model: {}",
            backend_detail,
            state.active_model()
        )
        .dimmed()
    );
    println!(
        "{}",
        format!(
            "session: {}  ·  saved: {}  ·  auto: {}{}  ·  /help for commands",
            state.session.id,
            saved_count,
            if state.auto_approve { "on" } else { "off" },
            project_tag
        )
        .dimmed()
    );
    println!();
}

fn expand_file_mentions(input: &str) -> String {
    let mut attachments: Vec<(String, String)> = Vec::new();
    let mut seen: Vec<String> = Vec::new();

    for token in input.split_whitespace() {
        let Some(raw) = token.strip_prefix('@') else {
            continue;
        };
        let path_str = raw.trim_end_matches(|c: char| matches!(c, ',' | '.' | ';' | ':' | ')' | ']'));
        if path_str.is_empty() || seen.iter().any(|s| s == path_str) {
            continue;
        }
        let path = Path::new(path_str);
        if path.is_file() {
            if let Ok(content) = fs::read_to_string(path) {
                let body = if content.len() > MAX_MENTION_FILE_BYTES {
                    let mut end = MAX_MENTION_FILE_BYTES;
                    while end > 0 && !content.is_char_boundary(end) {
                        end -= 1;
                    }
                    format!("{}\n...[truncated]", &content[..end])
                } else {
                    content
                };
                println!(
                    "  {} {} {}",
                    "·".dimmed(),
                    "attached".bold(),
                    path_str.dimmed()
                );
                seen.push(path_str.to_string());
                attachments.push((path_str.to_string(), body));
            }
        }
    }

    if attachments.is_empty() {
        return input.to_string();
    }

    let mut out = input.to_string();
    for (path, body) in attachments {
        out.push_str(&format!("\n\n[Attached file: {path}]\n```\n{body}\n```"));
    }
    out
}

async fn handle_slash_command(
    input: &str,
    router: &mut LlmRouter,
    state: &mut SessionState,
    editor: &mut DefaultEditor,
    repl_history_path: &Path,
) -> bool {
    let mut parts = input.splitn(2, char::is_whitespace);
    let cmd = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("").trim();

    match cmd {
        "/help" => {
            println!();
            println!("  {}                    show this help", "/help".bold().bright_white());
            println!("  {} [local|gemini]   switch offline local LLM or Gemini cloud", "/backend".bold().bright_white());
            println!("  {} [url]           view/set local server URL (Ollama or llama-server)", "/endpoint".bold().bright_white());
            println!("  {}                  list models loaded on your local server", "/models".bold().bright_white());
            println!("  {} <name>           switch active model mid-session", "/model".bold().bright_white());
            println!("  {}                list saved chats", "/sessions".bold().bright_white());
            println!("  {} <#|id>            resume a saved chat", "/load".bold().bright_white());
            println!("  {} [#|id]          print a chat transcript (default: current)", "/review".bold().bright_white());
            println!("  {} <query>         search across all saved chats", "/search".bold().bright_white());
            println!("  {}                 summarize current chat to save context", "/compact".bold().bright_white());
            println!("  {}                  show session token usage", "/tokens".bold().bright_white());
            println!("  {}                    undo the last file edit/write", "/undo".bold().bright_white());
            println!("  {} [pull]     rebuild Rafeal (add 'pull' to git pull first)", "/self-update".bold().bright_white());
            println!("  {}                 reload the newly built Rafeal binary", "/restart".bold().bright_white());
            println!("  {}                  show active config, backend & repo path", "/config".bold().bright_white());
            println!("  {}                     save current & start a new chat", "/new".bold().bright_white());
            println!("  {}                   reset current chat history", "/clear".bold().bright_white());
            println!("  {} <#|id>          delete a saved chat", "/delete".bold().bright_white());
            println!("  {}                    toggle auto-approve (high-risk cmds still prompt)", "/auto".bold().bright_white());
            println!("  {}                    save & quit Rafeal", "/exit".bold().bright_white());
            println!();
            false
        }
        "/backend" => {
            if arg.is_empty() {
                println!(
                    "  {}",
                    format!(
                        "current backend: {} (model: {})",
                        state.backend.as_str(),
                        state.active_model()
                    )
                    .dimmed()
                );
            } else {
                match parse_backend_name(arg) {
                    Ok(BackendKind::Gemini) if router.gemini.is_none() => {
                        eprintln!(
                            "  {} GEMINI_API_KEY is not set in this shell.",
                            "error:".bold().bright_white()
                        );
                    }
                    Ok(kind) => {
                        state.set_backend(kind);
                        println!(
                            "  {}",
                            format!(
                                "switched backend to {} (model: {})",
                                state.backend.as_str(),
                                state.active_model()
                            )
                            .dimmed()
                        );
                    }
                    Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
                }
            }
            false
        }
        "/endpoint" => {
            if arg.is_empty() {
                println!(
                    "  {}",
                    format!("local endpoint: {}", router.local.base_url()).dimmed()
                );
            } else {
                router.local.set_base_url(arg.to_string());
                println!(
                    "  {}",
                    format!("local endpoint set to: {}", router.local.base_url()).dimmed()
                );
            }
            false
        }
        "/models" => {
            match router.local.list_models().await {
                Ok(models) if models.is_empty() => {
                    println!(
                        "  {}",
                        format!("no models reported by {}.", router.local.base_url()).dimmed()
                    );
                }
                Ok(models) => {
                    println!();
                    for m in models {
                        let active = if state.backend == BackendKind::Local && m == state.local_model {
                            " *"
                        } else {
                            ""
                        };
                        println!("  {} {}{}", "·".dimmed(), m.white(), active.dimmed());
                    }
                    println!();
                    println!(
                        "  {}",
                        "use /model <name> to select a model.".dimmed()
                    );
                    println!();
                }
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/model" => {
            if arg.is_empty() {
                println!(
                    "  {}",
                    format!(
                        "active model ({}): {}",
                        state.backend.as_str(),
                        state.active_model()
                    )
                    .dimmed()
                );
            } else {
                state.set_active_model(arg.to_string());
                println!(
                    "  {}",
                    format!(
                        "switched {} model to: {}",
                        state.backend.as_str(),
                        state.active_model()
                    )
                    .dimmed()
                );
            }
            false
        }
        "/sessions" | "/history" => {
            match state.store.list_summaries() {
                Ok(list) if list.is_empty() => {
                    println!("  {}", "no saved chats yet.".dimmed());
                }
                Ok(list) => {
                    println!();
                    for (idx, s) in list.iter().enumerate() {
                        let marker = if s.id == state.session.id { " *" } else { "" };
                        println!(
                            "  {}  {}  {}  {}",
                            format!("#{}", idx + 1).bold().bright_white(),
                            format!("{}{}", s.id, marker).white(),
                            format!("({} msgs · {})", s.message_count, s.updated_at).dimmed(),
                            s.title.dimmed()
                        );
                    }
                    println!();
                    println!(
                        "  {}",
                        "use /load <#> to resume or /review <#> to inspect a chat.".dimmed()
                    );
                    println!();
                }
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/load" | "/resume" => {
            if arg.is_empty() {
                println!("  {}", "usage: /load <#|session_id>".dimmed());
                return false;
            }
            match state.store.resolve_selector(arg) {
                Ok(id) => match state.load_session(&id) {
                    Ok(()) => {
                        println!(
                            "  {} {}",
                            "loaded:".bold().bright_white(),
                            format!("{} — {}", state.session.id, state.session.title).dimmed()
                        );
                        print_transcript(&state.session, Some(6));
                    }
                    Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
                },
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/review" => {
            if arg.is_empty() {
                print_transcript(&state.session, None);
            } else {
                match state.store.resolve_selector(arg) {
                    Ok(id) => match state.store.load(&id) {
                        Ok(chat) => print_transcript(&chat, None),
                        Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
                    },
                    Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
                }
            }
            false
        }
        "/search" => {
            if arg.is_empty() {
                println!("  {}", "usage: /search <keyword>".dimmed());
                return false;
            }
            match state.store.search(arg, 15) {
                Ok(hits) if hits.is_empty() => {
                    println!("  {}", format!("no saved chats matched '{arg}'.").dimmed());
                }
                Ok(hits) => {
                    println!();
                    for hit in hits {
                        println!(
                            "  {}  {}  {}",
                            hit.summary.id.bold().bright_white(),
                            format!("({})", hit.summary.updated_at).dimmed(),
                            hit.summary.title.white()
                        );
                        if !hit.snippet.is_empty() {
                            println!("    {} {}", "│".dimmed(), hit.snippet.dimmed());
                        }
                    }
                    println!();
                }
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/tokens" => {
            println!(
                "  {}",
                format!(
                    "session tokens — total: {} (in: {}, out: {})",
                    state.tokens.total, state.tokens.prompt, state.tokens.output
                )
                .dimmed()
            );
            false
        }
        "/undo" => {
            match state.undo_last_file_change() {
                Ok(msg) => println!("  {}", msg.dimmed()),
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/self-update" => {
            let action = if arg.eq_ignore_ascii_case("pull") {
                "pull_and_rebuild"
            } else {
                "rebuild"
            };
            let res = tools::run_self_update_action(
                action,
                state.auto_approve,
                state.config.repo_dir.as_deref(),
            );
            if res.get("ok").and_then(|v| v.as_bool()) != Some(true) {
                if let Some(err) = res
                    .get("stderr")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                {
                    eprintln!("  {} {err}", "error:".bold().bright_white());
                } else if let Some(err) = res.get("error").and_then(|v| v.as_str()) {
                    eprintln!("  {} {err}", "error:".bold().bright_white());
                }
            }
            false
        }
        "/restart" => {
            let _ = state.save_current();
            let _ = editor.save_history(repl_history_path);
            println!("  {}", "restarting rafeal...".dimmed());
            if let Err(e) = restart_self() {
                eprintln!("  {} {e}", "error:".bold().bright_white());
            }
            false
        }
        "/config" => {
            println!();
            println!(
                "  {} {}",
                "config file:   ".bold().bright_white(),
                state.config.config_path.display().to_string().dimmed()
            );
            println!(
                "  {} {}",
                "backend:       ".bold().bright_white(),
                state.backend.as_str().dimmed()
            );
            println!(
                "  {} {}",
                "local endpoint:".bold().bright_white(),
                router.local.base_url().dimmed()
            );
            println!(
                "  {} {}",
                "local model:   ".bold().bright_white(),
                state.local_model.dimmed()
            );
            println!(
                "  {} {}",
                "gemini model:  ".bold().bright_white(),
                format!(
                    "{} ({})",
                    state.gemini_model,
                    if router.gemini.is_some() {
                        "key set"
                    } else {
                        "no key"
                    }
                )
                .dimmed()
            );
            println!(
                "  {} {}",
                "repo dir:      ".bold().bright_white(),
                state
                    .config
                    .repo_dir
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "(not detected)".to_string())
                    .dimmed()
            );
            println!(
                "  {} {}",
                "timeout:       ".bold().bright_white(),
                format!("{}s", state.config.timeout_secs).dimmed()
            );
            println!();
            false
        }
        "/compact" => {
            let entries = extract_transcript(state.history());
            if entries.len() < 2 {
                println!("  {}", "not enough history to compact yet.".dimmed());
                return false;
            }
            println!("  {}", "compacting conversation history...".dimmed());
            let transcript: String = entries
                .into_iter()
                .map(|e| format!("[{}] {}", e.role, e.text))
                .collect::<Vec<_>>()
                .join("\n\n");
            match router
                .summarize_for_compact(state.backend, state.active_model(), &transcript)
                .await
            {
                Ok(summary) => match state.replace_with_compacted(summary.clone()) {
                    Ok(()) => {
                        println!("  {}", "history compacted and saved:".dimmed());
                        for line in summary.lines() {
                            println!("  {} {}", "│".dimmed(), line.dimmed());
                        }
                        println!();
                    }
                    Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
                },
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/new" => {
            match state.start_new_session() {
                Ok(()) => println!(
                    "  {}",
                    format!("started new session: {}", state.session.id).dimmed()
                ),
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/clear" => {
            state.clear_history();
            println!(
                "  {}",
                format!("history cleared (session: {}).", state.session.id).dimmed()
            );
            false
        }
        "/delete" => {
            if arg.is_empty() {
                println!("  {}", "usage: /delete <#|session_id>".dimmed());
                return false;
            }
            match state.store.resolve_selector(arg) {
                Ok(id) => {
                    let details = format!("delete saved chat '{id}'");
                    if state.auto_approve || tools::confirm_action("delete_session", &details) {
                        match state.store.delete(&id) {
                            Ok(()) => {
                                if state.session.id == id {
                                    state.clear_history();
                                }
                                println!("  {}", format!("deleted session {id}.").dimmed());
                            }
                            Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
                        }
                    } else {
                        println!("  {} {}", "×".dimmed(), "cancelled.".dimmed());
                    }
                }
                Err(e) => eprintln!("  {} {e}", "error:".bold().bright_white()),
            }
            false
        }
        "/auto" => {
            let enabled = state.toggle_auto_approve();
            let status = if enabled {
                "auto-approve enabled (high-risk commands still require confirmation)."
            } else {
                "auto-approve disabled (confirmations required)."
            };
            println!("  {}", status.dimmed());
            false
        }
        "/exit" | "/quit" => {
            let _ = state.save_current();
            println!("{}", "bye.".dimmed());
            true
        }
        _ => {
            println!(
                "  {}",
                format!("unknown command '{cmd}'. type /help for available commands.").dimmed()
            );
            false
        }
    }
}

#[cfg(unix)]
fn restart_self() -> Result<(), String> {
    use std::os::unix::process::CommandExt;
    let exe = env::current_exe().map_err(|e| format!("Cannot resolve binary path: {e}"))?;
    let err = std::process::Command::new(exe).exec();
    Err(format!("Failed to exec updated binary: {err}"))
}

#[cfg(not(unix))]
fn restart_self() -> Result<(), String> {
    Err("In-place /restart is supported on Unix/Linux/macOS. Use /exit and reopen rafeal."
        .to_string())
}

fn print_transcript(chat: &ChatSession, tail_limit: Option<usize>) {
    let entries = extract_transcript(&chat.history);
    if entries.is_empty() {
        println!("  {}", "no messages in this chat yet.".dimmed());
        return;
    }

    let total = entries.len();
    let start = match tail_limit {
        Some(limit) if total > limit => total - limit,
        _ => 0,
    };

    println!();
    println!(
        "  {} {}",
        chat.id.bold().bright_white(),
        format!("· {} · {}", chat.updated_at, chat.title).dimmed()
    );
    if start > 0 {
        println!(
            "  {}",
            format!(
                "... ({start} earlier entries omitted; run /review {} for full log)",
                chat.id
            )
            .dimmed()
        );
    }

    for entry in &entries[start..] {
        let role_tag = match entry.role.as_str() {
            "you" => "you".bold().bright_white(),
            "rafeal" => "rafeal".white(),
            _ => "tool".dimmed(),
        };
        println!();
        println!("  {}", role_tag);
        for line in entry.text.lines() {
            println!("  {} {}", "│".dimmed(), line.dimmed());
        }
    }
    println!();
}

async fn run_agent_turn(router: &LlmRouter, state: &mut SessionState, user_input: &str) {
    state.push_user_text(user_input);
    let mut received_any_model_turn = false;
    let mut last_usage = None;

    for step in 0..state.max_tool_steps {
        let mut started_stream_line = false;
        let stream_res = router
            .generate_stream(state.backend, state.active_model(), state.history(), |chunk| {
                if !started_stream_line {
                    println!();
                    started_stream_line = true;
                }
                print!("{chunk}");
                let _ = io::stdout().flush();
            })
            .await;

        let result = match stream_res {
            Ok(r) => r,
            Err(err) => {
                if started_stream_line {
                    println!();
                }
                eprintln!("\n{} {err}\n", "error:".bold().bright_white());
                if !received_any_model_turn {
                    state.pop_last();
                }
                return;
            }
        };

        if result.streamed_text {
            println!();
        }

        if let Some(u) = &result.usage {
            state.tokens.record(u);
            last_usage = result.usage.clone();
        }

        received_any_model_turn = true;
        let model_content = result.content;
        state.push_content(model_content.clone());

        let function_calls: Vec<_> = model_content
            .parts
            .iter()
            .filter_map(|p| p.function_call.clone())
            .collect();

        if function_calls.is_empty() {
            if let Err(e) = state.save_current() {
                eprintln!("  {} {e}", "save warning:".bold().bright_white());
            }
            if let Some(u) = last_usage {
                let total = u.total_token_count.unwrap_or(0);
                let prompt = u.prompt_token_count.unwrap_or(0);
                let out = u.candidates_token_count.unwrap_or(0);
                println!(
                    "{}",
                    format!("· {total} tok (in {prompt} / out {out})").dimmed()
                );
            }
            println!();
            return;
        }

        let mut response_parts = Vec::with_capacity(function_calls.len());
        for call in function_calls {
            let mut ctx = ToolContext {
                auto_approve: state.auto_approve,
                default_timeout_secs: state.config.timeout_secs,
                store: &state.store,
                repo_dir: state.config.repo_dir.as_deref(),
                checkpoints: &mut state.checkpoints,
            };
            let tool_result = tools::execute_tool(&call, &mut ctx).await;
            response_parts.push(Part::function_response(call.id, call.name, tool_result));
        }

        state.push_function_responses(response_parts);

        if step + 1 == state.max_tool_steps {
            let _ = state.save_current();
            println!(
                "\n{}\n",
                format!(
                    "stopped after {} consecutive tool steps to prevent an infinite loop.",
                    state.max_tool_steps
                )
                .dimmed()
            );
        }
    }
}
