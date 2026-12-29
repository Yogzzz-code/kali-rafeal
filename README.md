# Rafeal Proto v5

Offline-first, minimalist terminal AI coding and system assistant in pure Rust (`edition = "2021"`), integrating your local **`Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4`** model (via Ollama or `llama.cpp` `llama-server`) alongside optional Google Gemini cloud fallback.

## What's New in Proto v5

- **Offline-First Local LLM Backend (`src/local.rs`)**: Connects directly to any OpenAI-compatible local server (**Ollama** at `http://127.0.0.1:11434/v1` or **`llama-server`** at `http://127.0.0.1:8080/v1`) with SSE streaming, native `tool_calls` support, and a fallback `<tool_call>` XML parser for Qwen templates.
- **No API Key Needed Offline**: Starts directly in `local` mode with `Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4` even when `GEMINI_API_KEY` is unset.
- **Instant Live Switching**: Switch between offline local and cloud Gemini mid-chat using `/backend local` or `/backend gemini`, change server URL with `/endpoint <url>`, and inspect loaded local models with `/models`.
- **100% Backward-Compatible Memory**: Keeps the exact `~/.rafeal/sessions/` format so all Proto v2–v4 chats load seamlessly.

## Build & Install

```bash
unzip -o rafeal-proto-v5.zip
cd rafeal
cargo build --release
sudo ln -sf "$(pwd)/target/release/rafeal" /usr/local/bin/rafeal
```

## Connecting `Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4`

### If running via Ollama (default port `11434`)
```bash
ollama list   # verify exact model tag
rafeal        # defaults to http://127.0.0.1:11434/v1
# Inside Rafeal, run /models and /model <exact-tag> if your tag differs
```

### If running via `llama.cpp` (`llama-server`, port `8080`)
```bash
llama-server -m /path/to/Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4.gguf --port 8080 --jinja
```
Then save your endpoint in `~/.rafeal/config.toml`:
```toml
backend = "local"
local_base_url = "http://127.0.0.1:8080/v1"
local_model = "Tenet-Qwen4-16B-A3B-Compact-Terse-Unslop-v4"
```
