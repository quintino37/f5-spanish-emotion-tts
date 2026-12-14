#!/usr/bin/env python3
"""Servicio de voces naturales con emoción en español de España (VEGA y Evil) en GPU ligera.

Motor: jpgallegoar/F5-Spanish (DiT Flow-Matching en fp16 + Vocos 24 kHz) con referencias emocionales
diseñadas en castellano peninsular (es-ES) para dos voces femeninas distintas:
  - vega: mujer adulta serena, cálida y cercana
  - evil: mujer adulta más grave, aterciopelada y pícara (nunca voz de niña ni tono subido)

Puerto: 127.0.0.1:8798 (configurable con VOZ_NATURAL_PORT).
API:
  POST /tts   {"texto": "...", "voz": "vega"|"evil", "emocion": "auto"|...}  -> audio/wav (24 kHz mono PCM16)
  GET  /salud (o /)                                                          -> JSON con estado, VRAM y latencias

Seguridad GPU:
  - Límite duro de memoria CUDA por proceso (15 % de 8 GB ≈ 1228 MiB) para no afectar jamás al directo.
  - Referencias pre-cargadas en RAM al arrancar (0 I/O de disco / pydub por petición).
"""
import gc
import glob
import io
import json
import logging
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:64")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

logging.basicConfig(level=logging.INFO, format="[voz-natural] %(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("voz-natural")

HOST = os.environ.get("VOZ_NATURAL_HOST", "127.0.0.1")
PORT = int(os.environ.get("VOZ_NATURAL_PORT", "8798"))
DEFAULT_NFE = int(os.environ.get("VOZ_NATURAL_NFE", "20"))
VRAM_FRAC = float(os.environ.get("VOZ_NATURAL_VRAM_FRAC", "0.15"))
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REFS_DIR = os.path.join(BASE_DIR, "refs")
TARGET_SR = 24000
HOP_LENGTH = 256
TARGET_RMS = 0.12

# Mapeo completo de emociones (compatible con tts_vega.py, corazon.py y acting_profiles.py)
# emocion -> (clip_ref, speed_mult, cfg_strength)
EMOTION_MAP = {
    "neutral":    ("neutral",   1.04, 2.0),
    "normal":     ("neutral",   1.04, 2.0),
    "calm":       ("neutral",   1.00, 2.0),
    "serena":     ("neutral",   1.00, 2.0),
    "tranquila":  ("neutral",   0.99, 2.0),
    "relaxed":    ("neutral",   0.98, 2.0),
    "confident":  ("neutral",   1.05, 2.1),
    "segura":     ("neutral",   1.05, 2.1),
    "focused":    ("neutral",   1.04, 2.0),

    "happy":      ("happy",     1.06, 2.0),
    "alegre":     ("happy",     1.06, 2.0),
    "contenta":   ("happy",     1.06, 2.0),
    "amused":     ("happy",     1.07, 2.0),
    "playful":    ("happy",     1.07, 2.1),
    "picara":     ("sarcastic", 1.06, 2.1),
    "curious":    ("happy",     1.05, 2.0),
    "curiosa":    ("happy",     1.05, 2.0),

    "excited":    ("excited",   1.09, 2.1),
    "emocionada": ("excited",   1.09, 2.1),
    "laughing":   ("excited",   1.10, 2.1),
    "riendo":     ("excited",   1.10, 2.1),
    "risa":       ("excited",   1.10, 2.1),
    "surprised":  ("excited",   1.08, 2.1),
    "sorprendida":("excited",   1.08, 2.1),
    "shocked":    ("excited",   1.09, 2.1),

    "sad":        ("sad",       0.97, 2.0),
    "triste":     ("sad",       0.97, 2.0),
    "thinking":   ("sad",       0.99, 2.0),
    "pensativa":  ("sad",       0.99, 2.0),
    "worried":    ("sad",       0.99, 2.0),
    "preocupada": ("sad",       0.99, 2.0),
    "serious":    ("sad",       1.00, 2.0),
    "seria":      ("sad",       1.00, 2.0),
    "confused":   ("sad",       1.00, 2.0),
    "whisper":    ("sad",       0.96, 2.0),
    "susurro":    ("sad",       0.96, 2.0),
    "sleepy":     ("sad",       0.95, 2.0),

    "angry":      ("angry",     1.07, 2.2),
    "enfadada":   ("angry",     1.07, 2.2),
    "furiosa":    ("angry",     1.09, 2.2),
    "frustrated": ("angry",     1.06, 2.1),
    "frustrada":  ("angry",     1.06, 2.1),

    "sarcastic":  ("sarcastic", 1.04, 2.1),
    "sarcastica": ("sarcastic", 1.04, 2.1),
    "burlona":    ("sarcastic", 1.05, 2.1),
    "ironica":    ("sarcastic", 1.03, 2.1),
    "disgusted":  ("sarcastic", 1.02, 2.1),
}

VOICE_ALIASES = {
    "vega": "vega",
    "nova": "vega",
    "evil": "evil",
    "evil_vega": "evil",
    "evil-vega": "evil",
    "malvada": "evil",
    "francis": "francis",
    "fjqg": "francis",
    "admin": "francis",
}

# --- Conversión de números y normalización al castellano hablado ---
_UNIDADES = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
             "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
             "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
             "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve"]
_DECENAS = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
_CENTENAS = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
             "seiscientos", "setecientos", "ochocientos", "novecientos"]


def num_es(n: int) -> str:
    if n < 0:
        return "menos " + num_es(-n)
    if n < 30:
        return _UNIDADES[n]
    if n < 100:
        d, u = divmod(n, 10)
        return _DECENAS[d] if u == 0 else f"{_DECENAS[d]} y {_UNIDADES[u]}"
    if n == 100:
        return "cien"
    if n < 1000:
        c, r = divmod(n, 100)
        return _CENTENAS[c] if r == 0 else f"{_CENTENAS[c]} {num_es(r)}"
    if n < 1000000:
        m, r = divmod(n, 1000)
        pref = "mil" if m == 1 else f"{num_es(m)} mil"
        return pref if r == 0 else f"{pref} {num_es(r)}"
    return str(n)


_ACRONYMS = [
    (r"\bmy\s*-?\s*bestia\b", "Maibestia"),
    (r"\bChatGPT\b", "Chat ge pe te"),
    (r"\bYouTube\b", "Yutub"),
    (r"\bTwitch\b", "Tuich"),
    (r"\bTikTok\b", "Tictoc"),
    (r"\bDiscord\b", "Discor"),
    (r"\bWi-?Fi\b", "guifi"),
    (r"\bRTX\b", "erre te equis"),
    (r"\bVRAM\b", "uve ram"),
    (r"\bGPU\b", "ge pe u"),
    (r"\bCPU\b", "ce pe u"),
    (r"\bFPS\b", "efe pe ese"),
    (r"\bTTS\b", "te te ese"),
    (r"\bPC\b", "pecé"),
    (r"\bGB\b", "gigas"),
    (r"\bMB\b", "megas"),
    (r"\bIA\b", "inteligencia artificial"),
    (r"\bAI\b", "inteligencia artificial"),
    (r"\b([hm]*m{2,}h*|hmm+|u+m+|mjm+)\b", "hum"),
    (r"\bp+f+\b", "puf"),
    (r"\bs+h+\b", "chist"),
    (r"\bgr{2,}\b", "arg"),
    (r"\bb+r{2,}\b", "uf"),
]


def normalizar_texto(texto: str) -> str:
    t = (texto or "").strip()
    # Quitar URLs y markdown
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[*_`#~|<>]", " ", t)
    # Quitar emojis / símbolos fuera de Latin + puntuación básica
    t = re.sub(r"[^\w\sáéíóúüñÁÉÍÓÚÜÑ.,;:!?¡¿\-€$%+()\"']", " ", t)
    for pat, rep in _ACRONYMS:
        t = re.sub(pat, rep, t, flags=re.I)
    # Símbolos comunes
    t = re.sub(r"(\d+)\s*%", lambda m: f"{num_es(int(m.group(1)))} por ciento", t)
    t = re.sub(r"(\d+)\s*€", lambda m: f"{num_es(int(m.group(1)))} euros", t)
    t = re.sub(r"\$\s*(\d+)", lambda m: f"{num_es(int(m.group(1)))} dólares", t)
    # Decimales (ej. 7,2 o 7.2)
    t = re.sub(r"\b(\d+)[,.](\d{1,2})\b", lambda m: f"{num_es(int(m.group(1)))} coma {num_es(int(m.group(2)))}", t)
    # Enteros (hasta 6 cifras)
    t = re.sub(r"\b(\d{1,6})\b", lambda m: num_es(int(m.group(1))), t)
    t = t.replace("%", " por ciento ").replace("€", " euros ").replace("$", " dólares ").replace("+", " más ")
    # F5-Spanish alinea mejor la primera sílaba sin signos de apertura ¡/¿ (se conservan ! y ? al final)
    t = t.replace("¡", "").replace("¿", "")
    # Evitar lectura inglesa /kw/ de "Qu" mayúscula en F5-Spanish ("Qué" -> "qué", "Quién" -> "quién")
    t = re.sub(r"\bQu(?=[eéií])", "qu", t)
    # Limpiar puntos suspensivos y espacios
    t = t.replace("...", ", ").replace("…", ", ")
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    if t and t[-1] not in ".!?":
        t += "."
    return t


def detectar_emocion(texto: str, voz: str = "vega") -> str:
    tl = (texto or "").lower()
    if re.search(r"\b(ja ?ja|je ?je|ji ?ji|me parto|qué risa|buenísimo)\b", tl):
        return "laughing"
    if re.search(r"\b(basta|cállate|deja de|no tiene sentido|estoy harta|qué pesado|ni se te ocurra|tonterías)\b", tl):
        return "angry"
    if re.search(r"\b(claro que sí|vaya genio|qué inocente|campeón|por supuesto|faltaría más|ya ves tú)\b", tl):
        return "sarcastic"
    if re.search(r"\b(qué pena|lo siento|triste|lástima|vaya por dios|qué silencio|echo de menos)\b", tl):
        return "sad"
    if re.search(r"\b(no me lo puedo creer|increíble|brutal|qué pasada|alucino|flipo|madre mía|espectacular|récord)\b", tl) or texto.count("!") >= 2:
        return "excited"
    if re.search(r"\b(genial|me encanta|qué bien|qué alegría|estupendo|maravilla|feliz|gracias)\b", tl):
        return "happy"
    if "?" in texto or "¿" in texto:
        return "sarcastic" if voz == "evil" else "curious"
    if "!" in texto or "¡" in texto:
        return "excited"
    return "sarcastic" if voz == "evil" and len(texto) < 90 else "neutral"


def dividir_en_bloques(texto: str, max_chars: int = 190) -> list[str]:
    if len(texto) <= max_chars:
        return [texto]
    partes = re.split(r"(?<=[.!?])\s+", texto)
    bloques, cur = [], ""
    for p in partes:
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_chars:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                bloques.append(cur)
            if len(p) <= max_chars:
                cur = p
            else:
                # Cortar por comas si una sola frase es larguísima
                sub = re.split(r"(?<=,)\s+", p)
                cur = ""
                for s in sub:
                    if len(cur) + len(s) + 1 <= max_chars:
                        cur = f"{cur} {s}".strip()
                    else:
                        if cur:
                            bloques.append(cur)
                        cur = s
    if cur:
        bloques.append(cur)
    return bloques or [texto]


def gpu_stats() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        used, free, total = [int(x.strip()) for x in out.split(",")]
        pid = str(os.getpid())
        pout = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        )
        pmem = 0
        for line in pout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] == pid:
                pmem = int(parts[1])
        return {"vram_pid_mib": pmem, "vram_total_mib": used, "vram_libre_mib": free, "vram_cap_mib": total}
    except Exception:
        return {"vram_pid_mib": 0, "vram_total_mib": 0, "vram_libre_mib": 0, "vram_cap_mib": 8188}


class MotorVozNatural:
    def __init__(self):
        self.lock = threading.Lock()
        self.t_inicio = time.time()
        self.peticiones = 0
        self.errores = 0
        self.latencias = []
        self.rtfs = []
        self.refs = {}  # (voz, emo_bucket) -> {"audio": tensor(1, N), "text": str, "ref_frames": int, "text_bytes": int}
        self._cargar()

    def _cargar(self):
        g0 = gpu_stats()
        log.info(f"GPU antes de cargar: usada={g0['vram_total_mib']} MiB libre={g0['vram_libre_mib']} MiB")
        if g0["vram_libre_mib"] > 0 and g0["vram_libre_mib"] < 1050:
            raise RuntimeError(f"VRAM libre insuficiente ({g0['vram_libre_mib']} MiB < 1050 MiB): aborto para proteger el directo")

        torch.cuda.set_per_process_memory_fraction(VRAM_FRAC, 0)

        snaps = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--jpgallegoar--F5-Spanish/snapshots/*")))
        if not snaps:
            raise RuntimeError("No se encuentra el modelo cacheado jpgallegoar/F5-Spanish")
        snap = snaps[-1]
        ckpt = os.path.join(snap, "model_1250000.safetensors")
        vocab = os.path.join(snap, "vocab.txt")

        from f5_tts.api import F5TTS
        from f5_tts.model.utils import convert_char_to_pinyin
        self._convert_pinyin = convert_char_to_pinyin

        t0 = time.time()
        tts = F5TTS(model="F5TTS_Base", ckpt_file=ckpt, vocab_file=vocab, device="cpu")
        self.model = tts.ema_model.half().cuda().eval()
        self.vocoder = tts.vocoder.float().cuda().eval()
        del tts
        gc.collect()
        torch.cuda.empty_cache()

        # Cargar manifest y pre-procesar referencias en RAM (24 kHz mono normalizado)
        manifest_path = os.path.join(REFS_DIR, "manifest.json")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        for voz, emos in manifest.items():
            for emo, info in emos.items():
                wav_path = os.path.join(REFS_DIR, info["file"])
                y, sr = sf.read(wav_path, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                if sr != TARGET_SR:
                    import librosa
                    y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
                rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
                if rms < TARGET_RMS:
                    y = y * (TARGET_RMS / rms)
                # Pausa limpia de 140 ms al final de la referencia para evitar arrastre de sílaba al empezar la frase
                y = np.concatenate([y, np.zeros(int(0.14 * TARGET_SR), dtype=np.float32)])
                audio_t = torch.from_numpy(y).unsqueeze(0).contiguous()  # (1, N) en CPU RAM
                rtxt = info["text"].strip().replace("¡", "").replace("¿", "")
                if not rtxt.endswith((".", "!", "?", " ")):
                    rtxt += "."
                rtxt = rtxt + " "
                self.refs[(voz, emo)] = {
                    "audio": audio_t,
                    "text": rtxt,
                    "ref_frames": audio_t.shape[-1] // HOP_LENGTH,
                    "text_bytes": len(rtxt.encode("utf-8")),
                }

        g1 = gpu_stats()
        log.info(
            f"F5-Spanish fp16 listo en {time.time()-t0:.1f}s | refs={len(self.refs)} | "
            f"pid={g1['vram_pid_mib']} MiB | gpu_total={g1['vram_total_mib']} MiB libre={g1['vram_libre_mib']} MiB"
        )
        # Calentar 1 vez
        self.sintetizar("Hola, lista para emitir.", voz="vega", emocion="neutral", nfe=16)

    def _infer_bloque(self, ref: dict, gen_text: str, speed: float, cfg_strength: float, nfe: int) -> np.ndarray:
        local_speed = speed
        gen_bytes = len(gen_text.encode("utf-8"))
        if gen_bytes < 12:
            local_speed = min(speed, 0.72)

        text_list = [ref["text"] + gen_text]
        final_text = self._convert_pinyin(text_list)

        ref_frames = ref["ref_frames"]
        gen_frames = max(24, int(ref_frames / max(ref["text_bytes"], 1) * gen_bytes / max(local_speed, 0.5)))
        # Límite de seguridad de duración por bloque (máx ~15s) para mantener VRAM acotada
        duration = min(ref_frames + gen_frames, ref_frames + int(15.0 * TARGET_SR / HOP_LENGTH))

        audio_gpu = ref["audio"].to("cuda", non_blocking=True)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            generated, _ = self.model.sample(
                cond=audio_gpu,
                text=final_text,
                duration=duration,
                steps=nfe,
                cfg_strength=cfg_strength,
                sway_sampling_coef=-1.0,
            )
        with torch.inference_mode():
            mel = generated.to(torch.float32)[:, ref_frames:, :].permute(0, 2, 1)
            wav_t = self.vocoder.decode(mel)
            wav = wav_t.squeeze(0).float().cpu().numpy()

        del audio_gpu, generated, mel, wav_t
        if torch.cuda.memory_reserved() > 960 * 1024 * 1024:
            torch.cuda.empty_cache()
        return wav

    def sintetizar(self, texto: str, voz: str = "vega", emocion: str = "auto", nfe: int = DEFAULT_NFE, speed_override: float = None):
        t0 = time.time()
        voz_norm = VOICE_ALIASES.get((voz or "vega").strip().lower(), "vega")
        txt_clean = normalizar_texto(texto)
        if not txt_clean:
            raise ValueError("texto vacío tras normalización")

        emo_req = (emocion or "auto").strip().lower()
        if emo_req in ("", "auto"):
            emo_res = detectar_emocion(texto, voz=voz_norm)
        else:
            emo_res = emo_req

        ref_bucket, base_speed, cfg_strength = EMOTION_MAP.get(emo_res, ("neutral", 0.98, 2.0))
        if (voz_norm, ref_bucket) not in self.refs:
            ref_bucket = "neutral"
        ref = self.refs[(voz_norm, ref_bucket)]
        speed = float(speed_override) if speed_override else base_speed
        speed = max(0.75, min(1.25, speed))
        nfe = max(12, min(32, int(nfe or DEFAULT_NFE)))

        bloques = dividir_en_bloques(txt_clean, max_chars=190)
        partes = []
        with self.lock:
            for b in bloques:
                w = self._infer_bloque(ref, b, speed=speed, cfg_strength=cfg_strength, nfe=nfe)
                partes.append(w)

        if len(partes) == 1:
            audio = partes[0]
        else:
            pausa = np.zeros(int(0.14 * TARGET_SR), dtype=np.float32)
            out = []
            for i, p in enumerate(partes):
                if i > 0:
                    out.append(pausa)
                out.append(p)
            audio = np.concatenate(out)

        # Limpieza suave de bordes (fade 15 ms) + normalización a -16 LUFS aprox (RMS 0.145) sin clipping
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        n_fade = min(int(0.015 * TARGET_SR), len(audio) // 4)
        if n_fade > 1:
            ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
            audio[:n_fade] *= ramp
            audio[-n_fade:] *= ramp[::-1]

        rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))
        if rms > 1e-4:
            audio = audio * (0.145 / rms)
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 0.92:
            audio = audio * (0.92 / peak)

        # Pequeño margen inicial de 40 ms para que nunca se corte la primera sílaba
        pad_ini = np.zeros(int(0.04 * TARGET_SR), dtype=np.float32)
        pad_fin = np.zeros(int(0.06 * TARGET_SR), dtype=np.float32)
        audio = np.concatenate([pad_ini, audio, pad_fin])

        buf = io.BytesIO()
        sf.write(buf, audio, TARGET_SR, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()

        lat = time.time() - t0
        dur = len(audio) / TARGET_SR
        self.peticiones += 1
        self.latencias.append(lat)
        self.rtfs.append(lat / max(dur, 0.1))
        if len(self.latencias) > 200:
            self.latencias = self.latencias[-200:]
            self.rtfs = self.rtfs[-200:]

        log.info(
            f"voz={voz_norm} emo={emo_res}({ref_bucket}) nfe={nfe} | {dur:.2f}s audio en {lat:.2f}s (RTF={lat/max(dur,0.1):.2f}x) | {txt_clean[:60]}"
        )
        return wav_bytes, dur, lat, voz_norm, emo_res, ref_bucket


MOTOR = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path not in ("/", "/salud", "/health"):
            return self._send_json(404, {"ok": False, "error": "ruta no encontrada"})
        g = gpu_stats()
        lats = MOTOR.latencias if MOTOR else []
        rtfs = MOTOR.rtfs if MOTOR else []
        self._send_json(200, {
            "ok": MOTOR is not None,
            "modelo": "jpgallegoar/F5-Spanish (fp16 + Vocos 24kHz)",
            "puerto": PORT,
            "nfe_defecto": DEFAULT_NFE,
            "voces": sorted({v for v, _ in (MOTOR.refs if MOTOR else [])}),
            "emociones_ref": sorted({e for _, e in (MOTOR.refs if MOTOR else [])}),
            "emociones_soportadas": sorted(EMOTION_MAP.keys()),
            "peticiones": MOTOR.peticiones if MOTOR else 0,
            "errores": MOTOR.errores if MOTOR else 0,
            "latencia_media_s": round(sum(lats) / len(lats), 3) if lats else 0.0,
            "rtf_medio": round(sum(rtfs) / len(rtfs), 3) if rtfs else 0.0,
            "uptime_s": round(time.time() - MOTOR.t_inicio, 1) if MOTOR else 0.0,
            **g,
        })

    def do_POST(self):
        if self.path not in ("/tts", "/crear"):
            return self._send_json(404, {"ok": False, "error": "usa POST /tts"})
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            if n <= 0 or n > 32768:
                return self._send_json(400, {"ok": False, "error": "payload inválido"})
            j = json.loads(self.rfile.read(n).decode("utf-8"))
            texto = str(j.get("texto") or j.get("text") or "").strip()[:1200]
            if not texto:
                return self._send_json(400, {"ok": False, "error": "falta 'texto'"})
            voz = str(j.get("voz") or j.get("voice") or "vega")
            emocion = str(j.get("emocion") or j.get("emotion") or "auto")
            nfe = int(j.get("nfe") or DEFAULT_NFE)
            speed_ov = j.get("speed")
            wav_bytes, dur, lat, v_out, e_out, r_out = MOTOR.sintetizar(
                texto=texto, voz=voz, emocion=emocion, nfe=nfe,
                speed_override=float(speed_ov) if speed_ov is not None else None,
            )
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("X-SR", str(TARGET_SR))
            self.send_header("X-Duracion", f"{dur:.3f}")
            self.send_header("X-Latencia", f"{lat:.3f}")
            self.send_header("X-Voz", v_out)
            self.send_header("X-Emocion", e_out)
            self.send_header("X-Ref-Emocion", r_out)
            self.end_headers()
            self.wfile.write(wav_bytes)
        except ValueError as e:
            if MOTOR:
                MOTOR.errores += 1
            self._send_json(400, {"ok": False, "error": str(e)})
        except Exception as e:
            if MOTOR:
                MOTOR.errores += 1
            log.exception("Error en /tts")
            self._send_json(500, {"ok": False, "error": str(e)[:200]})


if __name__ == "__main__":
    MOTOR = MotorVozNatural()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    log.info(f"Escuchando en http://{HOST}:{PORT} (POST /tts, GET /salud)")
    srv.serve_forever()
