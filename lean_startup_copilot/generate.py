import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.2"

def generate_answer(prompt: str, model: str = DEFAULT_MODEL) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,   # Q1: why False for Phase 1?
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(
            "Ollama request failed. Is Ollama running? Try: ollama run llama3.2"
        ) from e

    data = r.json()
    return data["response"]   # Q2: which key holds the answer text?


if __name__ == "__main__":
    from lean_startup_copilot.prompt import build_prompt
    fake_chunks = ["A pivot is a structured course correction..."]
    prompt = build_prompt("Should we rebuild after a failed launch?", fake_chunks)
    print(generate_answer(prompt))