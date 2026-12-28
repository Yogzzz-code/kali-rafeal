# Rafeal Proto v4

Minimalist, terminal-based AI coding and system assistant written in pure Rust (`edition = "2021"`).

## What's New in Proto v4

- **One-Shot & Pipe Mode (`rafeal -p`)**: Pipe logs or errors straight from your shell (`cargo test 2>&1 | rafeal -p "fix this"`).
- **File `@mentions`**: Type `@src/main.rs` inside any prompt to attach files automatically.
- **Web Fetch Tool (`fetch_url`)**: Read docs, JSON APIs, or raw GitHub files right inside Rafeal.
- **Auto-Checkpoints & `/undo`**: Every `edit_file` and `write_file` snapshots the previous state so `/undo` reverts it instantly.
- **Built-in Self-Update & `/restart`**:
  - Ask Rafeal in plain English to modify itself (it edits its own `src/`, runs `self_update` to rebuild, and you type `/restart` to hot-exec the new binary in place).
  - Run `/self-update pull` (or ask *"update yourself from GitHub"*) to run `git pull --ff-only && cargo build --release`.
- **Config File (`~/.rafeal/config.toml`)**: Optional `model`, `timeout_secs`, `repo_dir`, and `system_prompt` settings (inspect anytime with `/config`).

## Build & Install

```bash
unzip -o rafeal-proto-v4.zip
cd rafeal
cargo build --release
sudo ln -sf "$(pwd)/target/release/rafeal" /usr/local/bin/rafeal
```

## Link to GitHub

```bash
cd /home/yogesh/rafeal/rafeal
git init
git branch -M main
git add .
git commit -m "Rafeal Proto v4"
git remote add origin https://github.com/<your-username>/rafeal.git
git push -u origin main
```
