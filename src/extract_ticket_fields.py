
import sys
import json
from pathlib import Path
from typing import Optional, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.exceptions import OutputParserException


# --------------------------------------------------
# 1. Project paths and imports
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import call_llm
import mock_llm


# --------------------------------------------------
# 2. Define Pydantic schema
# --------------------------------------------------

class TicketRecord(BaseModel):

    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


# --------------------------------------------------
# 3. Create Pydantic output parser
# --------------------------------------------------

parser = PydanticOutputParser(
    pydantic_object=TicketRecord
)


# --------------------------------------------------
# 4. Create LangChain prompt
# --------------------------------------------------

base_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET EXTRACTOR

You are a Tata Play customer support information extractor.

Extract the following information from the customer ticket:

1. subscriber_id: Subscriber ID if mentioned, otherwise null.
2. category: One of billing, signal, plan_change, cancellation, other.
3. urgency: An integer from 1 to 5.
4. wants_refund: true or false.

Follow these rules:
- Do not invent a subscriber ID.
- Use null if subscriber ID is missing.
- Use only the allowed category values.
- Urgency must be between 1 and 5.
- wants_refund must be a boolean.

{format_instructions}

Return only the structured JSON."""
    ),
    (
        "human",
        "{ticket}"
    )
])


# --------------------------------------------------
# 5. Connect LangChain to mock LLM
# --------------------------------------------------

def mock_chat_model(messages):

    message_list = []

    if hasattr(messages, "to_messages"):
        messages = messages.to_messages()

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

    return call_llm(
        message_list,
        temperature=0,
        max_tokens=300
    )


# --------------------------------------------------
# 6. Build LangChain pipeline
# --------------------------------------------------

prompt = base_prompt.partial(
    format_instructions=parser.get_format_instructions()
)

model = RunnableLambda(mock_chat_model)

chain = prompt | model | parser


# --------------------------------------------------
# 7. Convert messages for API requests
# --------------------------------------------------

def convert_messages(messages):

    converted = []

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

        converted.append({
            "role": role_mapping.get(role, role),
            "content": content
        })

    return converted


# --------------------------------------------------
# 8. Extract and validate one ticket
# --------------------------------------------------

first_attempt_failures = {
    "non_json": 0,
    "schema_error": 0
}


def extract_ticket(ticket_text):
    """Extract ticket fields with up to two validation retries."""

    messages = prompt.format_messages(ticket=ticket_text)
    api_messages = convert_messages(messages)
    raw_response = {}

    def capture_response(prompt_value):
        """Capture the raw response before Pydantic validation."""
        response = mock_chat_model(prompt_value)
        raw_response["text"] = response
        return response

    first_chain = prompt | RunnableLambda(capture_response) | parser

    for attempt in range(3):
        try:
            if attempt == 0:
                extracted = first_chain.invoke({
                    "ticket": ticket_text
                })
            else:
                response = call_llm(
                    api_messages,
                    temperature=0,
                    max_tokens=300
                )
                raw_response["text"] = response
                extracted = parser.parse(response)

            return {
                "data": json.loads(extracted.model_dump_json()),
                "status": "first_try" if attempt == 0 else "retry_success",
                "attempts": attempt + 1
            }

        except (OutputParserException, ValidationError, ValueError) as error:
            response = raw_response["text"]

            if attempt == 0:
                try:
                    json.loads(response)
                    first_attempt_failures["schema_error"] += 1
                except json.JSONDecodeError:
                    first_attempt_failures["non_json"] += 1

            if attempt < 2:
                api_messages.append({
                    "role": "assistant",
                    "content": response
                })

                api_messages.append({
                    "role": "user",
                    "content": "VALIDATION ERROR: " + str(error)
                })
            else:
                return {
                    "data": None,
                    "status": "manual_review",
                    "attempts": attempt + 1
                }

# --------------------------------------------------
# 9. Load ticket dataset
# --------------------------------------------------

tickets = pd.read_csv(
    PROJECT_ROOT / "data" / "raw" / "tickets.csv"
)

print("Total tickets:", len(tickets))


# --------------------------------------------------
# 10. Process all tickets
# --------------------------------------------------

mock_llm.reset()

results = []

for index, row in tickets.iterrows():

    ticket_id = row["ticket_id"]
    ticket_text = (
        ""
        if pd.isna(row["text"])
        else str(row["text"]).strip()
    )

    print(
        f"Processing ticket {index + 1}/{len(tickets)}: "
        f"{ticket_id}"
    )

    result = extract_ticket(ticket_text)

    record = {
        "ticket_id": ticket_id,
        "status": result["status"],
        "attempts": result["attempts"]
    }

    if result["data"] is not None:
        record.update(result["data"])

    else:
        record.update({
            "subscriber_id": None,
            "category": None,
            "urgency": None,
            "wants_refund": None
        })

    results.append(record)


# --------------------------------------------------
# 11. Calculate evaluation results
# --------------------------------------------------

results_df = pd.DataFrame(results)

first_try_count = (
    results_df["status"] == "first_try"
).sum()

retry_success_count = (
    results_df["status"] == "retry_success"
).sum()

manual_review_count = (
    results_df["status"] == "manual_review"
).sum()

successful_count = (
    first_try_count + retry_success_count
)

print("\n========== EXTRACTION RESULTS ==========")

print("Total tickets:", len(results_df))

print("Successful on first attempt:", first_try_count)

print("Successful after retry:", retry_success_count)

print("Manual review required:", manual_review_count)

print("Total successfully extracted:", successful_count)


# --------------------------------------------------
# 12. Additional statistics
# --------------------------------------------------

successful_records = results_df[
    results_df["status"] != "manual_review"
]

refund_count = (
    successful_records["wants_refund"] == True
).sum()

missing_subscriber_count = (
    successful_records["subscriber_id"].isna()
).sum()

print("\n========== ADDITIONAL STATISTICS ==========")

print("Tickets requesting refund:", refund_count)

print("Missing subscriber IDs:", missing_subscriber_count)

print("\nCategory distribution:")

print(
    successful_records["category"].value_counts()
)


# --------------------------------------------------
# 13. Save output as JSONL
# --------------------------------------------------

output_dir = PROJECT_ROOT / "outputs"
output_dir.mkdir(exist_ok=True)

output_file = output_dir / "ticket_extractions.jsonl"

with open(output_file, "w", encoding="utf-8") as file:

    for record in results:
        record = {
            "ticket_id": record["ticket_id"],
            "status": record["status"],
            "attempts": record["attempts"],
            "record": None if record["status"] == "manual_review" else {
                "subscriber_id": record["subscriber_id"],
                "category": record["category"],
                "urgency": record["urgency"],
                "wants_refund": record["wants_refund"]
            }
        }
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


# --------------------------------------------------
# 14. Final summary
# --------------------------------------------------

print("\n========================================")

print("STRUCTURED EXTRACTION COMPLETED")

print("Output file:", output_file)

print("Mock API calls:", mock_llm._state["calls"])

print("========================================")




# Pydantic validation demonstrations
print("\n========== PYDANTIC DEMONSTRATIONS ==========")

for test_urgency, test_category in [
    ("3", "billing"),
    (9, "billing"),
    (3, "refund")
]:
    try:
        demo = TicketRecord(
            subscriber_id=None,
            category=test_category,
            urgency=test_urgency,
            wants_refund=False
        )
        print("Valid urgency:", demo.urgency)
        print("Data type:", type(demo.urgency).__name__)
    except ValidationError as error:
        for item in error.errors():
            print("Field:", item["loc"])
            print("Error type:", item["type"])



print("\n========== FIRST ATTEMPT FAILURES ==========")
print("Non-JSON responses:", first_attempt_failures["non_json"])
print("Schema errors:", first_attempt_failures["schema_error"])
print("Total first-attempt failures:", sum(first_attempt_failures.values()))

