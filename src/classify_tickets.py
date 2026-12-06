
from pathlib import Path
import sys

import pandas as pd

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda


# --------------------------------------------------
# 1. Project paths and imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import call_llm
import mock_llm


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

tickets = pd.read_csv(
    PROJECT_ROOT / "data" / "raw" / "tickets.csv"
)

examples = pd.read_csv(
    PROJECT_ROOT / "data" / "raw" / "few_shot_examples.csv"
)

# Remove rows with missing ticket text or category
tickets = tickets.dropna(
    subset=["text", "true_category"]
).copy()

# Clean ticket text
tickets["text"] = tickets["text"].astype(str).str.strip()

# Remove empty and unreadable tickets
tickets = tickets[
    (tickets["text"] != "") &
    (tickets["text"] != "...")
].copy()

tickets = tickets.reset_index(drop=True)

print("Total readable tickets:", len(tickets))


# --------------------------------------------------
# 3. Allowed categories
# --------------------------------------------------

CATEGORIES = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


# --------------------------------------------------
# 4. Connect LangChain with Mock LLM
# --------------------------------------------------

def mock_chat_model(prompt_value):

    if hasattr(prompt_value, "to_messages"):
        messages = prompt_value.to_messages()
    else:
        messages = prompt_value

    message_list = []

    for message in messages:

        if isinstance(message, tuple):
            role, content = message
        else:
            role = message.type
            content = message.content

        role_mapping = {
            "human": "user",
            "ai": "assistant",
            "system": "system"
        }

        role = role_mapping.get(role, role)

        message_list.append({
            "role": role,
            "content": content
        })

    response = call_llm(
        message_list,
        temp=0,
        max_tokens=100
    )

    return response


# --------------------------------------------------
# 5. Weak prompt
# --------------------------------------------------

weak_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

Classify this customer ticket.
Return only the label."""
    ),
    (
        "human",
        "{ticket}"
    )
])


# --------------------------------------------------
# 6. Zero-shot prompt
# --------------------------------------------------

zero_shot_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

You are a Tata Play customer support ticket classifier.

Classify the customer complaint into exactly one category:

billing
signal
plan_change
cancellation

Rules:
- billing: payment, recharge, deduction, refund or money issues.
- signal: no signal, picture, screen, set-top box or technical issues.
- plan_change: upgrade, downgrade, pack or plan changes.
- cancellation: closing, disconnecting or stopping the service.

Return only the label.
Do not explain your answer."""
    ),
    (
        "human",
        "Ticket: {ticket}"
    )
])


# --------------------------------------------------
# 7. Prepare few-shot examples
# --------------------------------------------------

example_text = ""

for _, row in examples.iterrows():

    example_text += (
        f"Ticket: {row['text']}\n"
        f"Label: {row['label']}\n"
    )


# --------------------------------------------------
# 8. Few-shot prompt
# --------------------------------------------------

few_shot_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

You are a Tata Play customer support ticket classifier.

Use these labelled examples:

{examples}

Classify the new customer ticket into exactly one category:

billing
signal
plan_change
cancellation

Return only the label.
Do not explain your answer."""
    ),
    (
        "human",
        "Ticket: {ticket}"
    )
])


# --------------------------------------------------
# 9. Create LangChain chains
# --------------------------------------------------

model = RunnableLambda(mock_chat_model)

parser = StrOutputParser()

weak_chain = weak_prompt | model | parser

zero_shot_chain = zero_shot_prompt | model | parser

few_shot_chain = few_shot_prompt | model | parser


# --------------------------------------------------
# 10. Classification function
# --------------------------------------------------

def classify(chain, ticket, examples_text=None):

    if examples_text is None:

        result = chain.invoke({
            "ticket": ticket
        })

    else:

        result = chain.invoke({
            "ticket": ticket,
            "examples": examples_text
        })

    return result.strip().lower()


# --------------------------------------------------
# 11. Run classification experiments
# --------------------------------------------------

results = []

strategies = [
    ("weak", weak_chain),
    ("zero_shot", zero_shot_chain),
    ("few_shot", few_shot_chain)
]


for strategy_name, chain in strategies:

    print(f"\nRunning {strategy_name} classification...")

    mock_llm.reset()

    predictions = []

    for _, row in tickets.iterrows():

        if strategy_name == "few_shot":

            prediction = classify(
                chain,
                row["text"],
                example_text
            )

        else:

            prediction = classify(
                chain,
                row["text"]
            )

        if prediction in CATEGORIES:
            valid_prediction = prediction
        else:
            valid_prediction = None

        predictions.append(valid_prediction)

    # Count valid predictions
    valid_count = sum(
        prediction is not None
        for prediction in predictions
    )

    # Count correct predictions
    correct_count = sum(
        prediction == actual
        for prediction, actual in zip(
            predictions,
            tickets["true_category"]
        )
        if prediction is not None
    )

    # Calculate accuracy using all readable tickets
    accuracy = (
        correct_count / len(tickets) * 100
        if len(tickets) > 0
        else 0
    )

    results.append({
        "strategy": strategy_name,
        "total_tickets": len(tickets),
        "valid_predictions": valid_count,
        "correct_predictions": correct_count,
        "accuracy_percent": round(accuracy, 2),
        "mock_api_calls": mock_llm._state["calls"]
    })

    print("Valid predictions:", valid_count)
    print("Correct predictions:", correct_count)
    print("Accuracy:", round(accuracy, 2), "%")
    print("Mock API calls:", mock_llm._state["calls"])


# --------------------------------------------------
# 12. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_dir = PROJECT_ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

results_df.to_csv(
    output_dir / "ticket_classification.csv",
    index=False
)


# --------------------------------------------------
# 13. Display final results
# --------------------------------------------------

print("\nFINAL CLASSIFICATION RESULTS")

print(results_df.to_string(index=False))

print("\nSaved to outputs/ticket_classification.csv")
