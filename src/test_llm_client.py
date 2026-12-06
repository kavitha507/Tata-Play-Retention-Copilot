
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mock_llm
import llm_client


messages = [
    {
        "role": "user",
        "content": "Hello"
    }
]


def test_error_handling(status_code, test_name):

    print(f"\nTEST: HTTP {status_code} - {test_name}")

    original_post = mock_llm.post

    # Temporarily simulate the required error
    def fake_post(*args, **kwargs):
        return mock_llm.Response(
            status_code,
            {"error": {"message": test_name}}
        )

    mock_llm.post = fake_post

    try:
        llm_client.call_llm(messages)

    except RuntimeError as error:
        print("Client correctly handled:", error)

    finally:
        # Restore original mock function
        mock_llm.post = original_post


def test_rate_limit():

    print("\nTEST: 30 API calls with rate limits")

    mock_llm.reset()

    for i in range(30):
        llm_client.call_llm(messages)

    total_calls = mock_llm._state["calls"]
    recovered = total_calls - 30

    print("Successful logical requests:", 30)
    print("Total mock API calls:", total_calls)
    print("Rate-limit recoveries:", recovered)

    assert total_calls == 33
    assert recovered == 3

    print("30-call experiment PASSED!")


def test_length():

    print("\nTEST: Response token limit")

    mock_llm.reset()

    answer = llm_client.call_llm(
        messages,
        max_tokens=2
    )

    print("Truncated response:", answer)


if __name__ == "__main__":

    test_error_handling(401, "Unauthorized")

    test_error_handling(404, "Not Found")

    test_rate_limit()

    test_length()
