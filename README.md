# Vibing Offline

**[English]** | [中文](README_CN.md)

Local voice-to-text input for any app. Press a hotkey to record, transcribe locally with Whisper (or other engines), and auto-paste the result. Optional translation via Google Translate or a local Ollama LLM. No cloud, no always-on mic.

---

## Features

- **Fully offline** — transcription runs entirely on your machine
- **Multiple ASR engines** — Faster-Whisper, Whisper, SenseVoice, Paraformer, VibeVoice
- **Two hotkey modes** — Toggle (press to start / press to stop) or Hold to Talk (hold to record / release to stop)
- **Optional translation** — Google Translate or any Ollama-compatible local LLM
- **GPU / CPU auto-detection** — runs on CUDA GPU or falls back to CPU
- **System tray UI** — change engine, language, hotkey, and translation settings without editing files
- **Auto-paste** — result is copied to clipboard and pasted into the active window

---

## Supported ASR Engines

| Engine | Size | Notes |
|--------|------|-------|
| VibeVoice-ASR | ~9B | Microsoft, highest quality, requires `vibevoice` package |
| VibeVoice-ASR-HF | ~8B | Microsoft, native Transformers format |
| Faster-Whisper Large-v3 | ~3 GB | 4× faster than original Whisper |
| Faster-Whisper Medium | ~1.5 GB | |
| Faster-Whisper Small | ~460 MB | **Recommended default** |
| Faster-Whisper Base | ~140 MB | |
| Faster-Whisper Tiny | ~75 MB | Fastest |
| SenseVoice Small | ~450 MB | Excellent for Chinese / Japanese / Korean |
| Paraformer-zh | ~350 MB | Fast Chinese ASR with punctuation |
| Whisper Large-v3 | ~3 GB | OpenAI original |
| Whisper Medium | ~1.5 GB | |
| Whisper Small | ~460 MB | |
| Whisper Base | ~140 MB | |
| Whisper Tiny | ~75 MB | |

---

## Requirements

- Python 3.10+
- CUDA GPU recommended (CPU works but is slower for larger models)

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
# Run with system tray icon
python main.py

# Run in console-only mode
python main.py --no-tray

# Use a custom config file
python main.py --config my_config.yaml
```

**Default hotkey:** `Ctrl+Alt+V`

Press once to start recording, press again to stop (Toggle mode).  
Or switch to **Hold to Talk** in the tray menu — hold to record, release to stop.

---

## Configuration

Edit `config.yaml` or use the system tray menu. All settings can be changed at runtime without restarting.

```yaml
hotkey: "ctrl+alt+v"
hotkey_mode: "toggle"   # toggle | hold

asr:
  engine: "faster-whisper-small"
  device: "auto"         # auto | cuda | cpu
  language: "auto"

translation:
  enabled: false
  target_lang: "en"
  backend: "google"      # google | ollama
  ollama:
    base_url: "http://localhost:11434"
    model: "qwen2.5:7b"

auto_paste: true
```

---

## Translation

| Backend | Requires internet | Notes |
|---------|:-----------------:|-------|
| Google Translate | Yes | Fast, accurate |
| Ollama | No | Fully offline, any compatible model |

To use Ollama translation, install [Ollama](https://ollama.com) and pull a model:

```bash
ollama pull qwen2.5:7b
```

---

## License

MIT
