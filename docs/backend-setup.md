# Podmetrix — Backend Setup

Podmetrix does not ship an AI model. You point it at one. Two options, per run.

## Option A — Local model (your GPU, offline, free)

Run any OpenAI-compatible vision endpoint, then paste its URL into Podmetrix.

**Recommended models by VRAM:**

| Your GPU | Model | Server |
|---|---|---|
| 24GB+ / multi-GPU | Qwen3-VL-30B | vLLM or llama.cpp |
| ~12GB | Qwen2.5-VL-7B AWQ | vLLM or Ollama |
| ~8GB | Qwen2.5-VL-3B | Ollama |

**Quick start with vLLM:**
```bash
pip install vllm
vllm serve Qwen/Qwen2.5-VL-7B-Instruct-AWQ --port 8000
```
In Podmetrix → Backend → *Local model*:
- Base URL: `http://localhost:8000/v1`
- Model: `Qwen/Qwen2.5-VL-7B-Instruct-AWQ`
- API key: leave blank (or whatever your server requires)

**Ollama alternative:**
```bash
ollama pull qwen2.5vl:7b
# Ollama exposes an OpenAI-compatible endpoint at http://localhost:11434/v1
```

Click **Test connection** to confirm Podmetrix can reach it.

## Option B — Cloud API (planned, not available)

Cloud backends are switched off in this version: the server refuses them, and the page
does not offer them. The code stays in `podmetrix/backends/cloud.py` for a later
version. Use Option A.

## Notes

- Longer videos = more model calls. A local model costs nothing per call but is slower.
- No video leaves your machine unless your model endpoint is on another machine.
