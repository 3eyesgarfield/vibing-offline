# Vibing Offline

[English](README.md) | **[中文]**

本地语音输入工具。按快捷键录音，通过 Whisper 等模型在本地转录，自动粘贴到当前窗口。可选 Google 翻译或本地 Ollama 大模型进行翻译，完全离线（使用 Google 翻译时除外），无需云服务，无常驻麦克风监听。

---

## 功能特点

- **完全离线** — 转录在本机运行，无需联网
- **多种 ASR 引擎** — Faster-Whisper、Whisper、SenseVoice、Paraformer、VibeVoice
- **两种快捷键模式** — Toggle（按一下开始 / 再按停止）或 Hold to Talk（按住录音 / 松开停止）
- **可选翻译** — Google 翻译或任意 Ollama 兼容的本地大模型
- **GPU / CPU 自动检测** — 优先使用 CUDA GPU，无 GPU 时自动退回 CPU
- **系统托盘 UI** — 运行时直接切换引擎、语言、快捷键、翻译设置，无需编辑配置文件
- **自动粘贴** — 转录结果复制到剪贴板并自动粘贴到当前活跃窗口

---

## 支持的 ASR 引擎

| 引擎 | 大小 | 说明 |
|------|------|------|
| VibeVoice-ASR | ~9B | 微软出品，效果最佳，需安装 `vibevoice` 包 |
| VibeVoice-ASR-HF | ~8B | 微软出品，原生 Transformers 格式，安装更简单 |
| Faster-Whisper Large-v3 | ~3 GB | 比原版 Whisper 快 4 倍 |
| Faster-Whisper Medium | ~1.5 GB | |
| Faster-Whisper Small | ~460 MB | **推荐默认选项** |
| Faster-Whisper Base | ~140 MB | |
| Faster-Whisper Tiny | ~75 MB | 速度最快 |
| SenseVoice Small | ~450 MB | 中文 / 日文 / 韩文识别效果优秀 |
| Paraformer-zh | ~350 MB | 快速中文 ASR，支持自动添加标点 |
| Whisper Large-v3 | ~3 GB | OpenAI 原版 |
| Whisper Medium | ~1.5 GB | |
| Whisper Small | ~460 MB | |
| Whisper Base | ~140 MB | |
| Whisper Tiny | ~75 MB | |

---

## 环境要求

- Python 3.10+
- 建议使用 CUDA GPU（CPU 也可运行，但较大模型速度较慢）

---

## 安装

```bash
pip install -r requirements.txt
```

---

## 使用

```bash
# 带系统托盘图标运行
python main.py

# 纯命令行模式运行
python main.py --no-tray

# 指定配置文件
python main.py --config my_config.yaml
```

**默认快捷键：** `Ctrl+Alt+V`

Toggle 模式：按一下开始录音，再按一下停止。  
Hold to Talk 模式：在托盘菜单切换，按住录音，松开即停止转录。

---

## 配置

编辑 `config.yaml` 或通过系统托盘菜单配置，所有设置均可在运行时修改，无需重启。

```yaml
hotkey: "ctrl+alt+v"
hotkey_mode: "toggle"   # toggle（切换）| hold（按住说话）

asr:
  engine: "faster-whisper-small"
  device: "auto"         # auto | cuda | cpu
  language: "auto"       # auto 自动检测，或指定语言代码如 zh、en、ja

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

## 翻译功能

| 后端 | 需要联网 | 说明 |
|------|:--------:|------|
| Google 翻译 | 是 | 速度快，准确率高 |
| Ollama | 否 | 完全离线，支持任意兼容模型 |

使用 Ollama 翻译需先安装 [Ollama](https://ollama.com) 并拉取模型：

```bash
ollama pull qwen2.5:7b
```

---

## 开源协议

MIT
