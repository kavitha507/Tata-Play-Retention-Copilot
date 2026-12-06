
from pathlib import Path
import re
import pandas as pd
import chromadb

from llm_client import call_llm


# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

POLICY_DIR = ROOT / "data" / "policies"
EVAL_FILE = ROOT / "data" / "raw" / "policy_eval.csv"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60
TOP_K = 3

# Cosine similarity threshold.
# Questions below this threshold are treated as unanswerable.
SIMILARITY_THRESHOLD = 0.32

FALLBACK = "I don't have enough information to answer that."


# --------------------------------------------------
# 2. LOAD AND SPLIT POLICY DOCUMENTS
# --------------------------------------------------

def chunk_text(text, chunk_size=400, overlap=60):
    """Split text into overlapping chunks."""

    chunks = []
    start = 0

    while start < max(1, len(text) - overlap):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def load_policy_documents(chunk_size=400, overlap=60):

    documents = []
    metadatas = []
    ids = []

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    for file_path in policy_files:

        text = file_path.read_text(encoding="utf-8")

        chunks = chunk_text(
            text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for index, chunk in enumerate(chunks):

            documents.append(chunk)

            metadatas.append({
                "source": file_path.name,
                "chunk_id": index
            })

            ids.append(
                f"{file_path.stem}_{index}"
            )

    return documents, metadatas, ids


# --------------------------------------------------
# 3. CREATE CHROMA VECTOR DATABASE
# --------------------------------------------------

def create_vector_database(
    client,
    collection_name,
    chunk_size=400,
    overlap=60
):

    documents, metadatas, ids = load_policy_documents(
        chunk_size,
        overlap
    )

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    return collection, documents


# --------------------------------------------------
# 4. RETRIEVE RELEVANT POLICY CHUNKS
# --------------------------------------------------

def retrieve_policy(collection, question, top_k=3):

    results = collection.query(
        query_texts=[question],
        n_results=min(top_k, collection.count())
    )

    retrieved_documents = results["documents"][0]
    retrieved_metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    retrieved = []

    for document, metadata, distance in zip(
        retrieved_documents,
        retrieved_metadatas,
        distances
    ):

        # Chroma cosine distance = 1 - cosine similarity
        similarity = 1 - distance

        retrieved.append({
            "text": document,
            "source": metadata["source"],
            "similarity": similarity
        })

    return retrieved


# --------------------------------------------------
# 5. CONVERT LLM RESPONSE TO TEXT
# --------------------------------------------------

def response_to_text(response):

    if isinstance(response, str):
        return response.strip()

    if isinstance(response, dict):

        if "choices" in response:
            return response["choices"][0]["message"]["content"].strip()

        if "content" in response:
            return str(response["content"]).strip()

    return str(response).strip()


# --------------------------------------------------
# 6. GROUNDED POLICY ANSWERING
# --------------------------------------------------

def grounded_answer(question, retrieved):
    """Answer using retrieved policy evidence."""

    if not retrieved:
        return FALLBACK

    if retrieved[0]["similarity"] < SIMILARITY_THRESHOLD:
        return FALLBACK

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    system_prompt = (
        "POLICY ASSISTANT. Answer using only the supplied "
        "policy context. Do not invent information. "
        "If the answer is unavailable, reply exactly: "
        + FALLBACK
    )

    user_prompt = (
        f"CONTEXT:\n{context}\nQUESTION:\n{question}"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    response = call_llm(
        messages,
        temperature=0,
        max_tokens=300
    )

    return response_to_text(response)


# --------------------------------------------------
# 7. UNGROUNDED BASELINE
# --------------------------------------------------

def ungrounded_answer(question):
    """Answer without retrieved policy evidence."""

    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Answer the question."
        },
        {"role": "user", "content": question}
    ]

    response = call_llm(
        messages,
        temperature=0,
        max_tokens=300
    )

    return response_to_text(response)

# --------------------------------------------------
# 8. EVALUATION HELPERS
# --------------------------------------------------

def normalize(text):

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def evaluate_retrieval(collection, evaluation_data):

    results = []

    for _, row in evaluation_data.iterrows():

        question = str(row["question"])

        expected_file = row["expected_file"]

        if pd.isna(expected_file):
            expected_file = None

        retrieved = retrieve_policy(
            collection,
            question,
            TOP_K
        )

        retrieved_files = [
            item["source"] for item in retrieved
        ]

        top1_file = (
            retrieved_files[0]
            if retrieved_files else None
        )

        top1_similarity = (
            retrieved[0]["similarity"]
            if retrieved else 0
        )

        top3_hit = (
            expected_file in retrieved_files
            if expected_file else None
        )

        top1_hit = (
            top1_file == expected_file
            if expected_file else None
        )

        results.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": row["expected_fact"],
            "retrieved_files": ", ".join(retrieved_files),
            "top1_file": top1_file,
            "top1_similarity": round(top1_similarity, 4),
            "top1_hit": top1_hit,
            "top3_hit": top3_hit
        })

    return pd.DataFrame(results)


# --------------------------------------------------
# 9. COMPARE CHUNK SIZES
# --------------------------------------------------

def compare_chunk_sizes(client, evaluation_data):
    """Compare retrieval and answer quality for two chunk sizes."""

    configurations = [
        (400, 60, "policy_400_60"),
        (200, 30, "policy_200_30")
    ]

    comparison = []

    for size, overlap, name in configurations:

        collection, documents = create_vector_database(
            client, name, size, overlap
        )

        source_hits = 0
        fact_hits = 0
        grounded_hits = 0
        answerable = 0

        for _, row in evaluation_data.iterrows():

            if pd.isna(row["expected_file"]):
                continue

            answerable += 1
            question = str(row["question"])
            expected_fact = normalize(row["expected_fact"])

            retrieved = retrieve_policy(
                collection, question, TOP_K
            )

            retrieved_files = [
                item["source"] for item in retrieved
            ]

            if row["expected_file"] in retrieved_files:
                source_hits += 1

            context = " ".join(
                item["text"] for item in retrieved
            )

            if expected_fact in normalize(context):
                fact_hits += 1

            answer = grounded_answer(question, retrieved)

            if expected_fact in normalize(answer):
                grounded_hits += 1

        comparison.append({
            "chunk_size": size,
            "overlap": overlap,
            "total_chunks": len(documents),
            "top3_hits": source_hits,
            "top3_fact_hits": fact_hits,
            "grounded_fact_hits": grounded_hits,
            "answerable_questions": answerable,
            "top3_accuracy": round(
                source_hits / answerable, 4
            )
        })

        client.delete_collection(name)

    return pd.DataFrame(comparison)

# --------------------------------------------------
# 10. MAIN EVALUATION
# --------------------------------------------------

def evaluate_keyword_baseline(evaluation_data):
    """Evaluate keyword-based policy document retrieval."""

    import sys
    sys.path.insert(0, str(ROOT))
    from mock_llm import STOP

    def tokenize(text):
        return set(re.findall(r"[a-z0-9]+", text.lower())) - set(STOP)

    policies = {
        path.name: tokenize(path.read_text(encoding="utf-8"))
        for path in sorted(POLICY_DIR.glob("*.txt"))
    }

    hits = 0
    total = 0

    for _, row in evaluation_data.iterrows():
        if pd.isna(row["expected_file"]):
            continue

        total += 1
        question_words = tokenize(str(row["question"]))

        ranked = sorted(
            policies,
            key=lambda name: (
                -len(question_words & policies[name]),
                name
            )
        )

        if ranked[0] == row["expected_file"]:
            hits += 1

    print("Keyword baseline:", hits, "/", total)
    return hits

def main():

    print("\n======================================")
    print("TATA PLAY RAG POLICY ASSISTANT")
    print("======================================")

    # Load evaluation dataset
    evaluation_data = pd.read_csv(EVAL_FILE)
    evaluate_keyword_baseline(evaluation_data)

    print("\nTotal evaluation questions:",
          len(evaluation_data))

    # Create in-memory ChromaDB client
    client = chromadb.Client()

    # Build the main vector database
    collection, documents = create_vector_database(
        client,
        "tataplay_policy",
        CHUNK_SIZE,
        CHUNK_OVERLAP
    )

    print("\nPOLICY DOCUMENTS LOADED")
    print("Total policy chunks:", len(documents))
    print("Chroma collection count:", collection.count())

    # Retrieval evaluation
    retrieval_df = evaluate_retrieval(
        collection,
        evaluation_data
    )

    answerable_df = retrieval_df[
        retrieval_df["expected_file"].notna()
    ]

    print("\nRETRIEVAL EVALUATION")
    print("--------------------")

    print(
        "Answerable questions:",
        len(answerable_df)
    )

    print(
        "Top-1 source hits:",
        int(answerable_df["top1_hit"].sum()),
        "/",
        len(answerable_df)
    )

    print(
        "Top-3 source hits:",
        int(answerable_df["top3_hit"].sum()),
        "/",
        len(answerable_df)
    )

    print(
        "Average top-1 similarity:",
        round(
            answerable_df["top1_similarity"].mean(),
            4
        )
    )

    # Generate grounded and ungrounded answers
    grounded_answers = []
    ungrounded_answers = []
    grounded_fact_hits = []
    grounded_fallbacks = []

    for index, row in evaluation_data.iterrows():

        question = str(row["question"])

        retrieved = retrieve_policy(
            collection,
            question,
            TOP_K
        )

        grounded = grounded_answer(
            question,
            retrieved
        )

        ungrounded = ungrounded_answer(
            question
        )

        grounded_answers.append(grounded)
        ungrounded_answers.append(ungrounded)

        expected_fact = row["expected_fact"]

        if pd.isna(row["expected_file"]):

            grounded_fact_hits.append(None)

            grounded_fallbacks.append(
                normalize(grounded) == normalize(FALLBACK)
            )

        else:

            grounded_fact_hits.append(
                normalize(expected_fact) in normalize(grounded)
            )

            grounded_fallbacks.append(False)

        print(
            f"\nQuestion {index + 1}/{len(evaluation_data)} completed"
        )

    retrieval_df["grounded_answer"] = grounded_answers
    retrieval_df["ungrounded_answer"] = ungrounded_answers
    retrieval_df["grounded_fact_hit"] = grounded_fact_hits
    retrieval_df["grounded_fallback"] = grounded_fallbacks

    # Evaluate answer generation
    answerable_results = retrieval_df[
        retrieval_df["expected_file"].notna()
    ]

    unanswerable_results = retrieval_df[
        retrieval_df["expected_file"].isna()
    ]

    fact_hits = int(
        answerable_results["grounded_fact_hit"].sum()
    )

    fallback_hits = int(
        unanswerable_results["grounded_fallback"].sum()
    )

    print("\n======================================")
    print("GROUNDED ANSWER EVALUATION")
    print("======================================")

    print(
        "Expected facts found:",
        fact_hits,
        "/",
        len(answerable_results)
    )

    print(
        "Correct unanswerable fallbacks:",
        fallback_hits,
        "/",
        len(unanswerable_results)
    )

    print("\n======================================")
    print("UNGROUNDED BASELINE")
    print("======================================")

    ungrounded_confident = sum(
        normalize(answer) != normalize(FALLBACK)
        for answer in ungrounded_answers
    )

    print(
        "Questions receiving a non-fallback answer:",
        ungrounded_confident,
        "/",
        len(ungrounded_answers)
    )

    # Save complete evaluation
    evaluation_output = OUTPUT_DIR / "rag_eval.csv"

    export_df = retrieval_df.rename(columns={
        "top1_file": "top1_source",
        "top3_hit": "hit_at_3"
    })

    export_df[[
        "question",
        "expected_file",
        "top1_source",
        "top1_similarity",
        "hit_at_3",
        "grounded_answer",
        "ungrounded_answer"
    ]].to_csv(evaluation_output, index=False)

    print("\n========== SIMILARITY STATISTICS ==========")
    print("Answerable minimum:", answerable_results["top1_similarity"].min())
    print("Answerable maximum:", answerable_results["top1_similarity"].max())
    print("Answerable mean:", answerable_results["top1_similarity"].mean())
    print("Unanswerable similarities:")
    print(unanswerable_results[["question", "top1_similarity"]].to_string(index=False))

    # Compare chunk sizes
    print("\n======================================")
    print("CHUNK SIZE COMPARISON")
    print("======================================")

    comparison_df = compare_chunk_sizes(
        client,
        evaluation_data
    )

    print(comparison_df.to_string(index=False))

    comparison_df.to_csv(
        OUTPUT_DIR / "rag_chunk_comparison.csv",
        index=False
    )

    # Save policy chunks for inspection
    chunks_df = pd.DataFrame({
        "chunk_id": range(len(documents)),
        "text": documents
    })

    chunks_df.to_csv(
        OUTPUT_DIR / "policy_chunks.csv",
        index=False
    )

    print("\n======================================")
    print("RAG EXPERIMENT COMPLETED")
    print("======================================")

    print("Saved:")
    print("outputs/rag_eval.csv")
    print("outputs/rag_chunk_comparison.csv")
    print("outputs/policy_chunks.csv")


if __name__ == "__main__":
    main()








