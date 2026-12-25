import time

from langchain_ollama import ChatOllama

from compare_retrieval import (
    load_chunks,
    get_chroma_collection,
    load_embedding_model,
    build_bm25_index,
    get_agent_evidence
)


# Initialize retrieval
print("Loading retrieval system...")

chunks = load_chunks()
collection = get_chroma_collection()
model = load_embedding_model()
bm25, _ = build_bm25_index(chunks)

print("Retrieval system ready!")


# Initialize Qwen
llm = ChatOllama(
    model="qwen3:8b",
    temperature=0,
    num_ctx=4096,
    num_predict=400
)


# Chat loop
while True:

    question = input("\nEnter your question: ")

    if question.lower() == "exit":
        break

    start = time.time()

    # Retrieve evidence
    evidence = get_agent_evidence(
        question,
        model,
        collection,
        bm25,
        chunks
    )

    if not evidence:
        print("No evidence found.")
        continue

    # Take only the highest-ranked chunk
    top_chunk = evidence[0]

    print("\nSelected section:",
          top_chunk.get("clause_number"))

    print("\nSelected content:")
    print(top_chunk.get("content"))

    # Generate answer
    prompt = f"""
Answer the question using only the legal evidence below.

Rules:
- Answer in the same language as the question.
- Give a short and direct answer.
- Mention the relevant section number.
- Do not invent information.

Question:
{question}

Legal evidence:
{top_chunk.get("content")}
"""

    print("\nGenerating answer...")

    response = llm.invoke(prompt)

    print("\n========== ANSWER ==========")
    print(response.content)

    print("\nTotal time:",
          round(time.time() - start, 2), "seconds")