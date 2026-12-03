# `studio/providers/` — Free-Only Enforced AI Providers

Provides structured-output LLM adapters enforcing `free_only=True` by default across cloud free tiers and local inference servers.

| File | Role |
|---|---|
| `__init__.py` | `get_provider()` factory resolving `gemini`, `nvidia`, `openrouter`, `ollama`, or `llamacpp` |
| `base.py` | Abstract `LLMProvider`, `LLMResponse`, `ProviderUsage`, `ProviderError`, and `FreeOnlyPolicyError` |
| `gemini.py` | Google Gemini adapter (`google-genai`) with lite-first model fallback, daily quota cooldown tracking, and schema validation repair |
| `openai_compat.py` | OpenAI-compatible HTTP client supporting NVIDIA NIM, OpenRouter (`:free` model enforcement), local Ollama, and local `llama.cpp` |

## Must Not Do
- Never bill paid endpoints when `free_only=True`, bypass HTTP(S) scheme validation, or perform math calculations on behalf of engines.
