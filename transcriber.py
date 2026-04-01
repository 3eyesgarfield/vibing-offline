"""Speech-to-text module: multiple offline ASR engines with GPU/CPU selection.

Supported engines:
  - VibeVoice-ASR / VibeVoice-ASR-HF (Microsoft, ~9B)
  - Faster-Whisper (CTranslate2, 4x faster than Whisper)
  - SenseVoice (Alibaba, excellent for Chinese)
  - FunASR Paraformer (Alibaba, fast Chinese ASR)
  - Whisper (OpenAI, multiple sizes)
"""

import io
import sys
import subprocess
import torch
import numpy as np
import scipy.io.wavfile as wavfile


def _pip_install(*packages):
    subprocess.check_call([sys.executable, "-m", "pip", "install", *packages])


# All available ASR engines (shown in tray menu)
ASR_ENGINES = {
    # --- VibeVoice (Microsoft, only one ASR size ~9B, two formats) ---
    "vibevoice":          "VibeVoice-ASR (~9B, best, needs vibevoice pkg)",
    "vibevoice-hf":       "VibeVoice-ASR-HF (~8B, native Transformers)",
    # --- Faster-Whisper (CTranslate2, ~4x faster) ---
    "faster-whisper-large-v3": "Faster-Whisper Large-v3 (~3GB, fast+quality)",
    "faster-whisper-medium":   "Faster-Whisper Medium (~1.5GB)",
    "faster-whisper-small":    "Faster-Whisper Small (~460MB, recommended)",
    "faster-whisper-base":     "Faster-Whisper Base (~140MB)",
    "faster-whisper-tiny":     "Faster-Whisper Tiny (~75MB)",
    # --- SenseVoice (Alibaba, excellent for CJK) ---
    "sensevoice-small":   "SenseVoice Small (~450MB, great Chinese)",
    # --- FunASR Paraformer (Alibaba, fast Chinese) ---
    "paraformer-zh":      "Paraformer-zh (~350MB, fast Chinese)",
    # --- Whisper (OpenAI original) ---
    "whisper-large-v3":   "Whisper Large-v3 (~3GB)",
    "whisper-medium":     "Whisper Medium (~1.5GB)",
    "whisper-small":      "Whisper Small (~460MB)",
    "whisper-base":       "Whisper Base (~140MB)",
    "whisper-tiny":       "Whisper Tiny (~75MB, fastest)",
}

# Device options
DEVICE_OPTIONS = {
    "auto": "Auto (GPU if available)",
    "cuda": "GPU (CUDA)",
    "cpu":  "CPU",
}

# ASR language codes
ASR_LANGUAGES = {
    "auto": "Auto Detect",
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "it": "Italian",
    "th": "Thai",
    "vi": "Vietnamese",
    "nl": "Dutch",
    "tr": "Turkish",
    "pl": "Polish",
    "sv": "Swedish",
    "id": "Indonesian",
    "hi": "Hindi",
}


def resolve_device(device_pref="auto"):
    """Resolve device preference to actual device string."""
    if device_pref == "cuda":
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"[Device] CUDA GPU: {name}")
            return "cuda"
        print("[Device] CUDA requested but not available, falling back to CPU")
        return "cpu"
    if device_pref == "cpu":
        print("[Device] CPU (forced)")
        return "cpu"
    # auto
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[Device] Auto -> CUDA GPU: {name}")
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[Device] Auto -> Apple MPS")
        return "mps"
    print("[Device] Auto -> CPU")
    return "cpu"


def _read_wav(wav_bytes):
    """Parse WAV bytes into float32 mono numpy array and sample rate."""
    buf = io.BytesIO(wav_bytes)
    sr, audio = wavfile.read(buf)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


# ===========================================================================
# Engine: VibeVoice-ASR (Microsoft, original format, needs vibevoice pkg)
# ===========================================================================

class VibeVoiceTranscriber:
    """Microsoft VibeVoice-ASR: ~9B params, 50+ languages, up to 60min."""

    def __init__(self, language="auto", device_pref="auto"):
        self.language = language
        self.device_pref = device_pref
        self.device = resolve_device(device_pref)
        self.model = None
        self.processor = None
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        try:
            from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
            from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor
        except ImportError:
            print("[VibeVoice] Installing vibevoice ...")
            _pip_install("git+https://github.com/microsoft/VibeVoice.git")
            from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
            from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

        print("[VibeVoice] Loading microsoft/VibeVoice-ASR ...")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.processor = VibeVoiceASRProcessor.from_pretrained(
            "microsoft/VibeVoice-ASR",
            language_model_pretrained_name="Qwen/Qwen2.5-7B",
        )
        self.model = VibeVoiceASRForConditionalGeneration.from_pretrained(
            "microsoft/VibeVoice-ASR",
            dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        if self.device != "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()
        self._loaded = True
        print("[VibeVoice] Loaded.")

    def unload_model(self):
        if self.model is not None:
            del self.model, self.processor
            self.model = self.processor = None
            self._loaded = False
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def transcribe(self, wav_bytes: bytes) -> str:
        if not self._loaded:
            self.load_model()
        audio, sr = _read_wav(wav_bytes)
        inputs = self.processor(
            audio=[(audio, sr)], sampling_rate=None,
            return_tensors="pt", padding=True, add_generation_prompt=True,
        )
        inputs = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=512,
                pad_token_id=self.processor.pad_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                do_sample=True, temperature=0.0, top_p=1.0,
            )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)
        segments = self.processor.post_process_transcription(generated_text)
        parts = [seg.get("text", "") if isinstance(seg, dict) else str(seg) for seg in segments]
        return " ".join(parts).strip() if parts else generated_text.strip()


# ===========================================================================
# Engine: VibeVoice-ASR-HF (native HuggingFace Transformers format)
# ===========================================================================

class VibeVoiceHFTranscriber:
    """Microsoft VibeVoice-ASR-HF: ~8B params, native Transformers, easier setup."""

    def __init__(self, language="auto", device_pref="auto"):
        self.language = language
        self.device_pref = device_pref
        self.device = resolve_device(device_pref)
        self.model = None
        self.processor = None
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        from transformers import AutoModel, AutoProcessor

        print("[VibeVoice-HF] Loading microsoft/VibeVoice-ASR-HF ...")
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(
            "microsoft/VibeVoice-ASR-HF", trust_remote_code=True,
        )
        self.model = AutoModel.from_pretrained(
            "microsoft/VibeVoice-ASR-HF",
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            attn_implementation="sdpa",
            trust_remote_code=True,
        )
        if self.device != "cuda":
            self.model = self.model.to(self.device)
        self.model.eval()
        self._loaded = True
        print("[VibeVoice-HF] Loaded.")

    def unload_model(self):
        if self.model is not None:
            del self.model, self.processor
            self.model = self.processor = None
            self._loaded = False
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def transcribe(self, wav_bytes: bytes) -> str:
        if not self._loaded:
            self.load_model()
        audio, sr = _read_wav(wav_bytes)

        inputs = self.processor(
            audio=[(audio, sr)], sampling_rate=None,
            return_tensors="pt", padding=True, add_generation_prompt=True,
        )
        inputs = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=512,
                pad_token_id=self.processor.pad_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                do_sample=True, temperature=0.0, top_p=1.0,
            )
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)
        segments = self.processor.post_process_transcription(generated_text)
        parts = [seg.get("text", "") if isinstance(seg, dict) else str(seg) for seg in segments]
        return " ".join(parts).strip() if parts else generated_text.strip()


# ===========================================================================
# Engine: Faster-Whisper (CTranslate2, ~4x faster than OpenAI Whisper)
# ===========================================================================

class FasterWhisperTranscriber:
    """Faster-Whisper: CTranslate2 backend, much faster than original Whisper."""

    SIZES = {
        "faster-whisper-tiny": "tiny",
        "faster-whisper-base": "base",
        "faster-whisper-small": "small",
        "faster-whisper-medium": "medium",
        "faster-whisper-large-v3": "large-v3",
    }

    def __init__(self, engine_id="faster-whisper-base", language="auto", device_pref="auto"):
        self.engine_id = engine_id
        self.model_size = self.SIZES.get(engine_id, "base")
        self.language = language
        self.device_pref = device_pref
        self.device = resolve_device(device_pref)
        self.model = None
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            print("[Faster-Whisper] Installing faster-whisper ...")
            _pip_install("faster-whisper")
            from faster_whisper import WhisperModel

        compute = "cuda" if self.device == "cuda" else "cpu"
        ct2_type = "float16" if self.device == "cuda" else "int8"
        print(f"[Faster-Whisper] Loading {self.model_size} on {compute} ({ct2_type}) ...")
        self.model = WhisperModel(self.model_size, device=compute, compute_type=ct2_type)
        self._loaded = True
        print(f"[Faster-Whisper] '{self.model_size}' loaded.")

    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def transcribe(self, wav_bytes: bytes) -> str:
        if not self._loaded:
            self.load_model()
        audio, sr = _read_wav(wav_bytes)
        lang = self.language if self.language != "auto" else None
        segments, _ = self.model.transcribe(audio, language=lang, beam_size=5)
        return " ".join(seg.text for seg in segments).strip()


# ===========================================================================
# Engine: SenseVoice (Alibaba FunAudioLLM, excellent for Chinese)
# ===========================================================================

class SenseVoiceTranscriber:
    """SenseVoice-Small: ~450MB, excellent for Chinese/Japanese/Korean/English."""

    MODEL_ID = "FunAudioLLM/SenseVoiceSmall"

    def __init__(self, language="auto", device_pref="auto"):
        self.language = language
        self.device_pref = device_pref
        self.device = resolve_device(device_pref)
        self.model = None
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        try:
            from funasr import AutoModel as FunAutoModel
        except ImportError:
            print("[SenseVoice] Installing funasr ...")
            _pip_install("funasr", "modelscope")
            from funasr import AutoModel as FunAutoModel

        print(f"[SenseVoice] Loading {self.MODEL_ID} on {self.device} ...")
        self.model = FunAutoModel(
            model=self.MODEL_ID, trust_remote_code=True, device=self.device,
        )
        self._loaded = True
        print("[SenseVoice] Loaded.")

    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def transcribe(self, wav_bytes: bytes) -> str:
        if not self._loaded:
            self.load_model()
        audio, sr = _read_wav(wav_bytes)
        lang_map = {"zh": "zh", "en": "en", "ja": "ja", "ko": "ko", "auto": "auto"}
        lang = lang_map.get(self.language, "auto")
        result = self.model.generate(input=audio, input_len=len(audio), language=lang)
        if result and len(result) > 0:
            text = result[0].get("text", "")
            import re
            text = re.sub(r"<\|[^|]*\|>", "", text).strip()
            return text
        return ""


# ===========================================================================
# Engine: FunASR Paraformer-zh (Alibaba, fast Chinese ASR)
# ===========================================================================

class ParaformerTranscriber:
    """Paraformer-zh: ~350MB, fast non-autoregressive Chinese ASR with punctuation."""

    MODEL_ID = "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"

    def __init__(self, language="auto", device_pref="auto"):
        self.language = language
        self.device_pref = device_pref
        self.device = resolve_device(device_pref)
        self.model = None
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        try:
            from funasr import AutoModel as FunAutoModel
        except ImportError:
            print("[Paraformer] Installing funasr ...")
            _pip_install("funasr", "modelscope")
            from funasr import AutoModel as FunAutoModel

        print(f"[Paraformer] Loading paraformer-zh on {self.device} ...")
        self.model = FunAutoModel(
            model=self.MODEL_ID, trust_remote_code=True, device=self.device,
        )
        self._loaded = True
        print("[Paraformer] Loaded.")

    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def transcribe(self, wav_bytes: bytes) -> str:
        if not self._loaded:
            self.load_model()
        audio, sr = _read_wav(wav_bytes)
        result = self.model.generate(input=audio, input_len=len(audio))
        if result and len(result) > 0:
            return result[0].get("text", "").strip()
        return ""


# ===========================================================================
# Engine: Whisper (OpenAI original)
# ===========================================================================

class WhisperTranscriber:
    """OpenAI Whisper: multiple sizes, runs fully offline."""

    SIZES = {
        "whisper-tiny": "tiny",
        "whisper-base": "base",
        "whisper-small": "small",
        "whisper-medium": "medium",
        "whisper-large-v3": "large-v3",
    }

    def __init__(self, engine_id="whisper-base", language="auto", device_pref="auto"):
        self.engine_id = engine_id
        self.model_size = self.SIZES.get(engine_id, "base")
        self.language = language
        self.device_pref = device_pref
        self.device = resolve_device(device_pref)
        self.model = None
        self._loaded = False

    def load_model(self):
        if self._loaded:
            return
        try:
            import whisper
        except ImportError:
            print("[Whisper] Installing openai-whisper ...")
            _pip_install("openai-whisper")
            import whisper

        print(f"[Whisper] Loading {self.model_size} on {self.device} ...")
        self.model = whisper.load_model(self.model_size, device=self.device)
        self._loaded = True
        print(f"[Whisper] '{self.model_size}' loaded.")

    def unload_model(self):
        if self.model is not None:
            del self.model
            self.model = None
            self._loaded = False
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def transcribe(self, wav_bytes: bytes) -> str:
        if not self._loaded:
            self.load_model()
        audio, sr = _read_wav(wav_bytes)
        options = {"fp16": (self.device == "cuda")}
        if self.language and self.language != "auto":
            options["language"] = self.language
        result = self.model.transcribe(audio, **options)
        return result.get("text", "").strip()


# ===========================================================================
# Factory
# ===========================================================================

def _make_engine(engine, language, device_pref):
    """Instantiate a transcriber by engine name."""
    if engine == "vibevoice":
        return VibeVoiceTranscriber(language=language, device_pref=device_pref)
    if engine == "vibevoice-hf":
        return VibeVoiceHFTranscriber(language=language, device_pref=device_pref)
    if engine.startswith("faster-whisper-"):
        return FasterWhisperTranscriber(engine, language, device_pref=device_pref)
    if engine == "sensevoice-small":
        return SenseVoiceTranscriber(language=language, device_pref=device_pref)
    if engine == "paraformer-zh":
        return ParaformerTranscriber(language=language, device_pref=device_pref)
    if engine.startswith("whisper-"):
        return WhisperTranscriber(engine, language, device_pref=device_pref)
    return None


def create_transcriber(engine="vibevoice", language="auto", device_pref="auto"):
    """Create and load a transcriber by engine name."""
    t = _make_engine(engine, language, device_pref)
    if t is None:
        print(f"[ASR] Unknown engine '{engine}', falling back to faster-whisper-base")
        t = FasterWhisperTranscriber("faster-whisper-base", language, device_pref=device_pref)

    try:
        t.load_model()
        return t
    except Exception as e:
        print(f"[ASR] Engine '{engine}' failed: {e}")
        print("[ASR] Falling back to faster-whisper-base ...")
        t = FasterWhisperTranscriber("faster-whisper-base", language, device_pref=device_pref)
        t.load_model()
        return t
