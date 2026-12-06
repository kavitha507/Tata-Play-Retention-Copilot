

import os
import time
import sys
from pathlib import Path

import requests

# Add project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm


API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-4o-mini"

BASE_DELAY = 0.05
MAX_RETRIES = 3


def call_llm(messages, temperature=0.0, max_tokens=300):

    """Call the chat API with rate-limit retries and optional live mode."""

    # Decide whether to use mock or live API
    mode = os.getenv("LLM_MODE", "mock").lower()

    # Mock mode uses a dummy key.
    # Live mode requires a real API key.
    if mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is missing."
            )
    else:
        api_key = "mock-key"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    # Initial attempt + maximum three retries
    for attempt in range(MAX_RETRIES + 1):

        if mode == "live":
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=30
            )
        else:
            response = mock_llm.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=30
            )

        # Handle rate limiting (HTTP 429)
        if response.status_code == 429:

            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)

                print(
                    f"Rate limited. Retry {attempt + 1} "
                    f"after {delay:.2f} seconds."
                )

                time.sleep(delay)
                continue

            raise RuntimeError(
                "Rate limit exceeded after maximum retries."
            )

        # Handle other unsuccessful responses
        if response.status_code != 200:
            raise RuntimeError(
                f"LLM API error: HTTP {response.status_code}"
            )

        data = response.json()

        # Extract generated response
        choice = data["choices"][0]
        content = choice["message"]["content"]

        # Check whether response was cut short
        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            print(
                "WARNING: Response may be incomplete "
                "because the token limit was reached."
            )

        return content

    raise RuntimeError("LLM request failed.")


if __name__ == "__main__":

    test_messages = [
        {
            "role": "user",
            "content": "Say hello in one short sentence."
        }
    ]

    print("Testing LLM client...")

    answer = call_llm(test_messages)

    print("\nLLM RESPONSE:")
    print(answer)

