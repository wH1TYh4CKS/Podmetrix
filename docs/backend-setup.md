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

## Option B — Cloud API (no GPU, pay per use with YOUR key)

No local model needed. Podmetrix calls the provider with the key **you** supply.
Nothing is routed through us; you are billed directly by the provider.

- **Gemini** (cheapest vision, recommended): get a key at aistudio.google.com →
  Backend → *Cloud API* → Gemini → model `gemini-1.5-flash` → paste key.
- **OpenAI**: key from platform.openai.com → model e.g. `gpt-4o-mini`.

## Notes

- Longer videos = more model calls. Local = free but slower; cloud = fast but costs per call.
- No video ever leaves your machine on the local option. On the cloud option,
  sampled frames are sent to the provider you chose.
