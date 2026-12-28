use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const DEFAULT_TIMEOUT_SECS: u64 = 30;

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub model: Option<String>,
    pub timeout_secs: u64,
    pub repo_dir: Option<PathBuf>,
    pub system_prompt: Option<String>,
    pub config_path: PathBuf,
}

impl AppConfig {
    pub fn load(base_dir: &Path) -> Self {
        let config_path = base_dir.join("config.toml");
        let mut cfg = Self {
            model: None,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            repo_dir: detect_repo_dir(),
            system_prompt: None,
            config_path: config_path.clone(),
        };

        let Ok(raw) = fs::read_to_string(&config_path) else {
            return cfg;
        };

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let Some((k, v)) = trimmed.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = unquote(v.trim());
            match key {
                "model" if !val.is_empty() => cfg.model = Some(val),
                "timeout_secs" => {
                    if let Ok(secs) = val.parse::<u64>() {
                        cfg.timeout_secs = secs.clamp(1, 300);
                    }
                }
                "repo_dir" if !val.is_empty() => cfg.repo_dir = Some(expand_tilde(&val)),
                "system_prompt" if !val.is_empty() => cfg.system_prompt = Some(val),
                _ => {}
            }
        }

        cfg
    }
}

fn unquote(s: &str) -> String {
    let bytes = s.as_bytes();
    if bytes.len() >= 2
        && ((bytes[0] == b'"' && bytes[bytes.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[bytes.len() - 1] == b'\''))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE")) {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(path)
}

fn detect_repo_dir() -> Option<PathBuf> {
    if let Some(custom) = env::var_os("RAFEAL_REPO_DIR") {
        if !custom.is_empty() {
            return Some(PathBuf::from(custom));
        }
    }

    // Try walking up from the resolved binary path (e.g. .../rafeal/target/release/rafeal -> .../rafeal)
    if let Ok(exe) = env::current_exe().and_then(fs::canonicalize) {
        let mut cur = exe.parent();
        while let Some(dir) = cur {
            if dir.join("Cargo.toml").is_file() && dir.join("src").join("main.rs").is_file() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }

    if Path::new("Cargo.toml").is_file() && Path::new("src/main.rs").is_file() {
        return env::current_dir().ok();
    }

    None
}
