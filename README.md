# 🎙️ f5-spanish-emotion-tts

**Sub-second local HTTP TTS server for Spanish (`jpgallegoar/F5-Spanish` fp16 + Vocos 24kHz) with multi-speaker zero-shot voice cloning and automatic emotion routing — runs in < 1 GB VRAM on an RTX 4060.**

> *Built in production at [MyBestia](https://mybestia.com) for 24/7 AI VTubers & local voice agents — [YouTube @fjqg](https://youtube.com/@fjqg) · [Ko-fi](https://ko-fi.com/mybestia)*

## Highlights / Lo mejor
- ⚡ **Fast on consumer GPUs**: ~0.8–1.8s latency (~0.25× RTF) on an **RTX 4060 8GB** using **~900 MiB VRAM**.
- 🎭 **Automatic & explicit emotion buckets**: `neutral`, `happy`, `excited`, `angry`, `sad`, `sarcastic` (plus 40+ Spanish/English emotion aliases).
- 🧬 **Zero-shot voice cloning**: drop an 8–10s 24kHz mono WAV + transcript into `refs/manifest.json` and call it by name.
- 🔌 **Simple HTTP API**: `GET /health` and `POST /tts` returning 24kHz PCM16 WAV.

## Quick Start

```bash
pip install -r requirements.txt
mkdir -p refs
cp refs_example_manifest.json refs/manifest.json
# Add your 24kHz mono reference WAV files inside refs/
VOZ_NATURAL_PORT=8798 python3 server.py
```

### Example Request

```bash
curl -X POST http://127.0.0.1:8798/tts \
  -H "Content-Type: application/json" \
  -d '{"texto": "¡Hola desde el laboratorio en local!", "voz": "vega", "emocion": "happy"}' \
  --output output.wav
```

## License
MIT © [MyBestia](https://mybestia.com)
