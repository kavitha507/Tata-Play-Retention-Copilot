
from pathlib import Path
import sys
import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_client import call_llm
import mock_llm

# Load datasets
tickets = pd.read_csv(
    PROJECT_ROOT / "data/raw/tickets.csv"
)

examples = pd.read_csv(
    PROJECT_ROOT / "data/raw/few_shot_examples.csv"
)

tickets = tickets.dropna(subset=["text", "true_category"])
tickets = tickets[
    tickets["text"].str.strip().isin(["", "..."]) == False
].copy()

tickets = tickets.reset_index(drop=True)

CATEGORIES = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


def mock_chat_model(prompt_value):
    """Convert LangChain messages and call the LLM client."""

    role_mapping = {
        "human": "user",
        "ai": "assistant",
        "system": "system"
    }

    messages = [
        {
            "role": role_mapping[message.type],
            "content": message.content
        }
        for message in prompt_value.to_messages()
    ]

    return call_llm(messages, temperature=0, max_tokens=100)


# Weak prompt
weak_system = "TICKET CLASSIFIER. Classify the ticket."

# Strong zero-shot prompt
strong_system = """
TICKET CLASSIFIER.

You are a Tata Play customer support ticket classifier.

Classify the ticket into exactly one of these four labels:
billing
signal
plan_change
cancellation

Return only the label.
Do not create new labels.
Do not explain your answer.
"""

# Few-shot examples
example_text = "\n".join(
    f"Ticket: {row['text']}\nLabel: {row['label']}"
    for _, row in examples.iterrows()
)

few_shot_system = (
    strong_system
    + "\n\nLabelled examples:\n"
    + example_text
)


def build_chain(system_prompt):
    """Build a LangChain classification pipeline."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | mock_chat_model | StrOutputParser()


strategies = {
    "weak": build_chain(weak_system),
    "zero_shot": build_chain(strong_system),
    "few_shot": build_chain(few_shot_system)
}

output = tickets[["ticket_id", "true_category"]].copy()

summary = []

print("Total readable tickets:", len(tickets))

# Run all three experiments
for strategy, chain in strategies.items():

    print(f"\nRunning {strategy} classification...")

    mock_llm.reset()

    predictions = []

    for ticket in tickets["text"]:

        prediction = chain.invoke({
            "ticket": ticket
        }).strip().lower()

        predictions.append(prediction)

    valid_count = sum(
        prediction in CATEGORIES
        for prediction in predictions
    )

    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
    )

    accuracy = correct_count / len(tickets) * 100

    total_calls = mock_llm._state["calls"]
    recovered_limits = total_calls - len(tickets)

    summary.append({
        "strategy": strategy,
        "total_tickets": len(tickets),
        "valid_predictions": valid_count,
        "correct_predictions": correct_count,
        "accuracy_percent": round(accuracy, 2),
        "recovered_rate_limits": recovered_limits
    })

    if strategy != "weak":
        output[strategy] = predictions

# Save individual ticket predictions
output_dir = PROJECT_ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

output.to_csv(
    output_dir / "ticket_classification.csv",
    index=False
)

# Display experiment results
summary_df = pd.DataFrame(summary)

print("\nFINAL CLASSIFICATION RESULTS")
print(summary_df.to_string(index=False))

# Identify incorrect few-shot predictions
wrong = output[
    output["few_shot"] != output["true_category"]
].merge(
    tickets[["ticket_id", "text"]],
    on="ticket_id"
)

print("\nINCORRECT FEW-SHOT PREDICTIONS")
print(wrong.to_string(index=False))

print("\nTotal incorrect:", len(wrong))
print("Saved rows:", len(output))
print("Saved columns:", output.columns.tolist())

print("\nSaved to outputs/ticket_classification.csv")

