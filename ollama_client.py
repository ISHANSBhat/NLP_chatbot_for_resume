import requests

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3:8b"

class OllamaClient:
    def __init__(self, model: str = DEFAULT_MODEL, base_url:str = OLLAMA_BASE_URL,timeout: int = 120):
        self.model = model
        self.base_url = base_url
        self.timeout = timeout

    def generate(self, prompt: str, system: str = None, temperature: float = 0.2) -> str:
        payload = {"model": self.model, "prompt": prompt, "stream": False,
        "options": {"temperature": temperature}
        }

        if system:
            payload["system"] = system
        try:
            resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. Is Ollama running? "
                f"Start it with `ollama serve`, and run `ollama pull {self.model}`."
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(
                f"Ollama request timed out after {self.timeout}s. The model may be "
                f"loading or the prompt may be too long. Try again shortly."
            )
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}")
        return resp.json().get("response", "").strip()