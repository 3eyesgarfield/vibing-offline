"""
Vibing Offline - Offline voice input method
Press hotkey to record -> transcribe locally -> optional translate -> paste

Usage:
    python main.py              # Run with config.yaml
    python main.py --no-tray    # Run without system tray (console only)
"""

import os
import sys
import time
import threading
import argparse
import yaml
import pyperclip
import keyboard

from recorder import Recorder
from transcriber import create_transcriber, ASR_ENGINES, ASR_LANGUAGES, DEVICE_OPTIONS
from translator import create_translator, LANG_NAMES

# ---- Icon generation (no external icon file needed) -----------------------

def _create_icon_image(recording=False):
    """Generate a simple tray icon with Pillow."""
    from PIL import Image, ImageDraw
    size = 64
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = (220, 50, 50) if recording else (50, 130, 220)
    draw.ellipse([4, 4, size - 4, size - 4], fill=bg)
    mx, my = size // 2, size // 2 - 4
    mw, mh = 8, 18
    draw.rectangle([mx - mw, my - mh, mx + mw, my + mh], fill="white")
    draw.ellipse([mx - mw, my + mh - mw, mx + mw, my + mh + mw], fill="white")
    draw.rectangle([mx - 2, my + mh + mw, mx + 2, my + mh + mw + 6], fill="white")
    draw.rectangle([mx - 8, my + mh + mw + 4, mx + 8, my + mh + mw + 8], fill="white")
    return img


# ---- Core app logic -------------------------------------------------------

class VibingApp:
    def __init__(self, config_path="config.yaml"):
        self.cfg = self._load_config(config_path)
        self.recorder = Recorder(
            sample_rate=self.cfg["audio"]["sample_rate"],
            channels=self.cfg["audio"]["channels"],
        )
        self.transcriber = None  # lazy load
        self.translator = None   # lazy load
        self._tray = None
        self._status = "idle"    # idle | recording | processing
        self._hotkey = None      # currently registered hotkey string
        self._hotkey_handlers = []  # keyboard handler refs for cleanup

    @staticmethod
    def _load_config(path):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        return {
            "hotkey": "ctrl+alt+v",
            "hotkey_mode": "toggle",
            "asr": {"engine": "faster-whisper-small", "language": "auto", "device": "auto"},
            "audio": {"sample_rate": 16000, "channels": 1},
            "translation": {
                "enabled": False,
                "target_lang": "en",
                "backend": "google",
                "ollama": {"base_url": "http://localhost:11434", "model": "qwen2.5:7b"},
            },
            "auto_paste": True,
        }

    # ---- Model loading (background thread) --------------------------------

    def _ensure_models(self):
        if self.transcriber is None:
            asr = self.cfg.get("asr", {})
            engine = asr.get("engine", "faster-whisper-small")
            language = asr.get("language", "auto")
            device = asr.get("device", "auto")
            print(f"[App] Loading ASR: engine={engine}, language={language}, device={device}")
            self.transcriber = create_transcriber(
                engine=engine, language=language, device_pref=device,
            )
            print("[App] ASR model ready.")

        tc = self.cfg.get("translation", {})
        if tc.get("enabled") and self.translator is None:
            backend = tc.get("backend", "google")
            ollama_cfg = tc.get("ollama", {})
            self.translator = create_translator(
                backend=backend,
                base_url=ollama_cfg.get("base_url", "http://localhost:11434"),
                model=ollama_cfg.get("model", "qwen2.5:7b"),
            )
            print(f"[App] Translator ready (backend={backend}).")

    # ---- Hotkey handler ---------------------------------------------------

    def _on_hotkey(self):
        print(f"[Hotkey] Detected! Current status: {self._status}")
        if self._status == "idle":
            self._start_recording()
        elif self._status == "recording":
            self._stop_and_process()

    def _on_hold_press(self):
        if self._status == "idle":
            print("[Hotkey] Hold pressed.")
            self._start_recording()

    def _on_hold_release(self):
        if self._status == "recording":
            print("[Hotkey] Hold released.")
            self._stop_and_process()

    def _register_hotkey(self):
        hotkey = self.cfg.get("hotkey", "ctrl+alt+v")
        mode = self.cfg.get("hotkey_mode", "toggle")
        self._hotkey = hotkey
        if mode == "hold":
            h1 = keyboard.add_hotkey(hotkey, self._on_hold_press, trigger_on_release=False)
            h2 = keyboard.add_hotkey(hotkey, self._on_hold_release, trigger_on_release=True)
            self._hotkey_handlers = [h1, h2]
        else:
            h = keyboard.add_hotkey(hotkey, self._on_hotkey)
            self._hotkey_handlers = [h]
        print(f"[App] Hotkey registered: [{hotkey}] mode={mode}")

    def _unregister_hotkey(self):
        for h in self._hotkey_handlers:
            try:
                keyboard.remove_hotkey(h)
            except Exception:
                pass
        self._hotkey_handlers = []

    def _start_recording(self):
        self._status = "recording"
        self.recorder.start()
        self._update_tray_icon(recording=True)
        print("[Recording] Started ... press hotkey again to stop.")

    def _stop_and_process(self):
        self._status = "processing"
        self._update_tray_icon(recording=False)
        print("[Recording] Stopped. Processing ...")

        wav_bytes = self.recorder.stop()
        if wav_bytes is None:
            print("[App] No audio captured.")
            self._status = "idle"
            return

        threading.Thread(target=self._process_audio, args=(wav_bytes,), daemon=True).start()

    def _process_audio(self, wav_bytes):
        try:
            self._ensure_models()

            text = self.transcriber.transcribe(wav_bytes)
            print(f"[Transcribed] {text}")

            if not text:
                print("[App] Empty transcription.")
                self._status = "idle"
                return

            tc = self.cfg.get("translation", {})
            if tc.get("enabled") and self.translator:
                dest = tc.get("target_lang", "en")
                translated = self.translator.translate(text, src="auto", dest=dest)
                print(f"[Translated] {text} -> {translated}")
                text = translated

            pyperclip.copy(text)
            print(f"[Clipboard] {text}")

            if self.cfg.get("auto_paste", True):
                time.sleep(0.1)
                keyboard.send("ctrl+v")
                print("[Pasted]")

        except Exception as e:
            print(f"[Error] {e}")
        finally:
            self._status = "idle"

    # ---- System tray -------------------------------------------------------

    def _update_tray_icon(self, recording=False):
        if self._tray is not None:
            self._tray.icon = _create_icon_image(recording)
            self._tray.title = "Vibing: Recording ..." if recording else "Vibing Offline"

    def _reload_engine(self):
        """Reload ASR engine with current config (engine + device)."""
        asr = self.cfg.get("asr", {})
        engine = asr.get("engine", "faster-whisper-small")
        language = asr.get("language", "auto")
        device = asr.get("device", "auto")
        print(f"[App] Reloading ASR: engine={engine}, device={device} ...")

        if self.transcriber:
            self.transcriber.unload_model()
        self.transcriber = create_transcriber(
            engine=engine, language=language, device_pref=device,
        )
        print(f"[App] ASR reloaded: {engine} on {device}")

    def _build_tray_menu(self):
        import pystray

        asr = self.cfg.get("asr", {})
        tc = self.cfg.get("translation", {})

        # ---- ASR Engine submenu ----
        def make_engine_setter(engine_id):
            def setter(icon, item):
                old = asr.get("engine")
                if engine_id == old:
                    return
                asr["engine"] = engine_id
                threading.Thread(target=self._reload_engine, daemon=True).start()
            return setter

        engine_items = [
            pystray.MenuItem(
                desc,
                make_engine_setter(eid),
                checked=lambda item, e=eid: asr.get("engine", "faster-whisper-small") == e,
                radio=True,
            )
            for eid, desc in ASR_ENGINES.items()
        ]

        # ---- Device submenu ----
        def make_device_setter(dev):
            def setter(icon, item):
                old = asr.get("device", "auto")
                if dev == old:
                    return
                asr["device"] = dev
                threading.Thread(target=self._reload_engine, daemon=True).start()
            return setter

        device_items = [
            pystray.MenuItem(
                label,
                make_device_setter(dev),
                checked=lambda item, d=dev: asr.get("device", "auto") == d,
                radio=True,
            )
            for dev, label in DEVICE_OPTIONS.items()
        ]

        # ---- ASR Language submenu ----
        def make_asr_lang_setter(code):
            def setter(icon, item):
                asr["language"] = code
                if self.transcriber:
                    self.transcriber.language = code
                print(f"[App] ASR language: {code} ({ASR_LANGUAGES.get(code, code)})")
            return setter

        asr_lang_items = [
            pystray.MenuItem(
                f"{name} ({code})" if code != "auto" else name,
                make_asr_lang_setter(code),
                checked=lambda item, c=code: asr.get("language", "auto") == c,
                radio=True,
            )
            for code, name in ASR_LANGUAGES.items()
        ]

        # ---- Translation toggles ----
        def toggle_translation(icon, item):
            tc["enabled"] = not tc.get("enabled", False)
            state = "ON" if tc["enabled"] else "OFF"
            print(f"[App] Translation: {state}")

        def set_backend_google(icon, item):
            tc["backend"] = "google"
            self.translator = None
            print("[App] Translation backend: Google")

        def set_backend_ollama(icon, item):
            tc["backend"] = "ollama"
            self.translator = None
            print("[App] Translation backend: Ollama")

        def set_ollama_url(icon, item):
            import tkinter as tk
            from tkinter import simpledialog
            ollama_cfg = tc.setdefault("ollama", {})
            current_url = ollama_cfg.get("base_url", "http://localhost:11434")
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            url = simpledialog.askstring(
                "Ollama API URL",
                "Enter Ollama base URL:",
                initialvalue=current_url,
                parent=root,
            )
            root.destroy()
            if url and url.strip():
                ollama_cfg["base_url"] = url.strip()
                self.translator = None
                print(f"[App] Ollama URL: {url.strip()}")

        def make_trans_lang_setter(lang_code):
            def setter(icon, item):
                tc["target_lang"] = lang_code
                self.translator = None
                print(f"[App] Translation target: {lang_code}")
            return setter

        trans_lang_items = [
            pystray.MenuItem(
                f"{name} ({code})",
                make_trans_lang_setter(code),
                checked=lambda item, c=code: tc.get("target_lang") == c,
                radio=True,
            )
            for code, name in LANG_NAMES.items()
        ]

        def change_hotkey(icon, item):
            import tkinter as tk
            from tkinter import simpledialog, messagebox
            current = self.cfg.get("hotkey", "ctrl+alt+v")
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            new_hotkey = simpledialog.askstring(
                "Change Hotkey",
                "Enter new hotkey\n(e.g. ctrl+alt+v, ctrl+shift+r):",
                initialvalue=current,
                parent=root,
            )
            root.destroy()
            if not new_hotkey or not new_hotkey.strip():
                return
            new_hotkey = new_hotkey.strip()
            try:
                self._unregister_hotkey()
                self.cfg["hotkey"] = new_hotkey
                self._register_hotkey()
                print(f"[App] Hotkey changed to: {new_hotkey}")
            except Exception as e:
                self.cfg["hotkey"] = self._hotkey or "ctrl+alt+v"
                self._register_hotkey()
                root2 = tk.Tk()
                root2.withdraw()
                root2.attributes("-topmost", True)
                messagebox.showerror("Invalid Hotkey", f"Could not register '{new_hotkey}':\n{e}", parent=root2)
                root2.destroy()

        def set_mode_toggle(icon, item):
            if self.cfg.get("hotkey_mode") == "toggle":
                return
            self._unregister_hotkey()
            self.cfg["hotkey_mode"] = "toggle"
            self._register_hotkey()

        def set_mode_hold(icon, item):
            if self.cfg.get("hotkey_mode") == "hold":
                return
            self._unregister_hotkey()
            self.cfg["hotkey_mode"] = "hold"
            self._register_hotkey()

        def quit_app(icon, item):
            icon.stop()
            os._exit(0)

        menu = pystray.Menu(
            pystray.MenuItem(
                lambda item: f"Hotkey: {self.cfg.get('hotkey', 'ctrl+alt+v')}",
                None,
                enabled=False,
            ),
            pystray.MenuItem("Change Hotkey...", change_hotkey),
            pystray.MenuItem(
                "Hotkey Mode",
                pystray.Menu(
                    pystray.MenuItem(
                        "Toggle (press to start / press to stop)",
                        set_mode_toggle,
                        checked=lambda item: self.cfg.get("hotkey_mode", "toggle") == "toggle",
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Hold to Talk (hold to record / release to stop)",
                        set_mode_hold,
                        checked=lambda item: self.cfg.get("hotkey_mode", "toggle") == "hold",
                        radio=True,
                    ),
                ),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "ASR Engine",
                pystray.Menu(*engine_items),
            ),
            pystray.MenuItem(
                "Device",
                pystray.Menu(*device_items),
            ),
            pystray.MenuItem(
                "Recognition Language",
                pystray.Menu(*asr_lang_items),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Translation",
                toggle_translation,
                checked=lambda item: tc.get("enabled", False),
            ),
            pystray.MenuItem(
                "Translation Backend",
                pystray.Menu(
                    pystray.MenuItem(
                        "Google Translate",
                        set_backend_google,
                        checked=lambda item: tc.get("backend") == "google",
                        radio=True,
                    ),
                    pystray.MenuItem(
                        "Ollama (Local LLM)",
                        set_backend_ollama,
                        checked=lambda item: tc.get("backend") == "ollama",
                        radio=True,
                    ),
                    pystray.Menu.SEPARATOR,
                    pystray.MenuItem("Set Ollama URL...", set_ollama_url),
                ),
            ),
            pystray.MenuItem(
                "Translation Target",
                pystray.Menu(*trans_lang_items),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", quit_app),
        )
        return menu

    # ---- Run ---------------------------------------------------------------

    def run(self, use_tray=True):
        self._register_hotkey()

        asr = self.cfg.get("asr", {})
        engine = asr.get("engine", "faster-whisper-small")
        lang = asr.get("language", "auto")
        device = asr.get("device", "auto")
        mode = self.cfg.get("hotkey_mode", "toggle")
        hotkey = self.cfg.get("hotkey", "ctrl+alt+v")
        print(f"[App] Vibing Offline started.")
        print(f"[App] Hotkey: [{hotkey}]  Mode: {mode}  Engine: {engine}  Device: {device}  Language: {lang}")

        threading.Thread(target=self._ensure_models, daemon=True).start()

        if use_tray:
            try:
                import pystray
                icon = pystray.Icon(
                    "vibing",
                    _create_icon_image(),
                    "Vibing Offline",
                    menu=self._build_tray_menu(),
                )
                self._tray = icon
                tray_thread = threading.Thread(target=icon.run, daemon=True)
                tray_thread.start()
                self._console_loop()
            except ImportError:
                print("[App] pystray not found, running in console mode.")
                self._console_loop()
        else:
            self._console_loop()

    def _console_loop(self):
        print("[App] Running. Press Ctrl+C to exit.")
        try:
            keyboard.wait()
        except KeyboardInterrupt:
            if self._tray:
                self._tray.stop()
            print("\n[App] Bye!")


# ---- Entry point -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Vibing Offline - Voice Input Method")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--no-tray", action="store_true", help="Run without system tray")
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    app = VibingApp(config_path=args.config)
    app.run(use_tray=not args.no_tray)


if __name__ == "__main__":
    main()
