"""Demonstrate the required chat API client behavior."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import mock_llm
from llm_client import call_llm

os.environ["LLM_MODE"] = "mock"

headers = {
    "Authorization": "Bearer mock-key",
    "Content-Type": "application/json"
}

messages = [
    {"role": "user", "content": "Hello"}
]

payload = {
    "model": "openai/gpt-4o-mini",
    "messages": messages,
    "temperature": 0.0,
    "max_tokens": 300
}


def test_http_errors():
    """Demonstrate missing authorization and incorrect URL."""

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={"Content-Type": "application/json"},
        json=payload
    )

    print("Missing Authorization:", response.status_code)
    assert response.status_code == 401

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL + "/wrong",
        headers=headers,
        json=payload
    )

    print("Wrong URL:", response.status_code)
    assert response.status_code == 404


def test_length():
    """Demonstrate the response token limit."""

    mock_llm.reset()

    short_payload = {
        **payload,
        "max_tokens": 3
    }

    response = mock_llm.post(
        mock_llm.URL,
        headers=headers,
        json=short_payload
    )

    choice = response.json()["choices"][0]

    print("Finish reason:", choice["finish_reason"])
    print("Truncated text:", choice["message"]["content"])

    assert choice["finish_reason"] == "length"

    mock_llm.reset()

    call_llm(messages, max_tokens=3)


def test_memory():
    """Demonstrate that conversation history must be supplied."""

    mock_llm.reset()

    without_history = call_llm([
        {
            "role": "user",
            "content": "What is my name?"
        }
    ])

    print("Without history:", without_history)

    assert without_history == "I do not know your name."

    mock_llm.reset()

    with_history = call_llm([
        {
            "role": "user",
            "content": "My name is Asha."
        },
        {
            "role": "assistant",
            "content": "Nice to meet you, Asha."
        },
        {
            "role": "user",
            "content": "What is my name?"
        }
    ])

    print("With history:", with_history)

    assert with_history == "Your name is Asha."


def test_rate_limit():
    """Verify recovery from three rate-limited requests."""

    mock_llm.reset()

    for _ in range(30):
        call_llm(messages)

    total_calls = mock_llm._state["calls"]
    recovered = total_calls - 30

    print("Successful logical requests:", 30)
    print("Total mock API calls:", total_calls)
    print("Rate-limit recoveries:", recovered)

    assert total_calls == 33
    assert recovered == 3


if __name__ == "__main__":

    print("\nTEST 1: HTTP ERRORS")
    test_http_errors()

    print("\nTEST 2: TOKEN LIMIT")
    test_length()

    print("\nTEST 3: CONVERSATION MEMORY")
    test_memory()

    print("\nTEST 4: RATE LIMIT RECOVERY")
    test_rate_limit()

    print("\nALL LLM CLIENT DEMONSTRATIONS PASSED.")
