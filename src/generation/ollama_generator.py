import requests
import json
from typing import Dict, Generator
from src.config import settings
from src.constants import TEMPERATURE
from src.interfaces import LLMGenerator
from src.generation.prompt_templates import SYSTEM_PROMPT, OPERATIONAL_RULES, HALLUCINATION_CONSTRAINTS


class OllamaGenerator(LLMGenerator):
    def __init__(self):
        self.url = f"{settings.ollama_base_url}/api/generate"
        self.model = settings.llm_model

    def _build_prompt(self, query: str, context: str) -> str:
        # Construct full prompt with system rules
        rules_str = "\n".join([f"- {rule}" for rule in OPERATIONAL_RULES])
        constraints_str = "\n".join([f"- {c}" for c in HALLUCINATION_CONSTRAINTS])
        prompt = f"""System: {SYSTEM_PROMPT}

Operational rules:
{rules_str}

Hallucination constraints:
{constraints_str}

Context (from retrieved documents):
{context}

User query: {query}

You must output a JSON object with the following schema:
{{
  "answer": "string",
  "sources": [{{"file": "string", "page": int, "chunk_text": "string"}}],
  "contradictions": ["string"],
  "insufficient_context": boolean
}}

Now respond only with valid JSON, no extra text."""
        return prompt

    def generate(self, query: str, context: str) -> Dict:
        prompt = self._build_prompt(query, context)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": TEMPERATURE, "format": "json"}
        }
        response = requests.post(self.url, json=payload)
        response.raise_for_status()
        result = response.json()
        # Ollama returns {"response": "..."}
        raw_json = result.get("response", "{}")
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            parsed = {"answer": "Error parsing JSON", "insufficient_context": True}
        return parsed

    def generate_stream(self, query: str, context: str) -> Generator[str, None, None]:
        prompt = self._build_prompt(query, context)
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": TEMPERATURE, "format": "json"}
        }
        with requests.post(self.url, json=payload, stream=True) as r:
            for line in r.iter_lines():
                if line:
                    chunk = json.loads(line)
                    yield chunk.get("response", "")