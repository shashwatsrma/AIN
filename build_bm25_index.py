import json
from pathlib import Path
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_FILE = BASE_DIR / "all_chunks_with_summaries.json"

def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Loaded {len(chunks)} chunks.")

    return chunks

def tokenize_text(text):
    return text.split()

def prepare_bm25_corpus(chunks):
    documents = []
    tokenized_corpus = []

    for chunk in chunks:
        title = chunk.get("title") or ""
        content = chunk.get("content") or ""

        text = f"{title}\n{content}".strip()

        documents.append(text)
        tokenized_corpus.append(tokenize_text(text))
    print("\nSample BM25 tokens:")
    print(tokenized_corpus[0][:30])
    return documents, tokenized_corpus

def build_bm25_index(tokenized_corpus):
    bm25 = BM25Okapi(tokenized_corpus)

    print("BM25 index created successfully!")

    return bm25

def search_bm25(bm25, documents, chunks, question, top_k=5):
    tokenized_query = tokenize_text(question)

    scores = bm25.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1][:top_k]

    for rank, index in enumerate(top_indices, start=1):
        print(f"\n#{rank}")
        print(f"Chunk ID: {chunks[index]['chunk_id']}")
        print(f"Title: {chunks[index]['title']}")
        print(f"BM25 Score: {scores[index]:.4f}")
        print(f"Content: {documents[index]}")

def main():
    chunks = load_chunks()

    documents, tokenized_corpus = prepare_bm25_corpus(chunks)

    bm25 = build_bm25_index(tokenized_corpus)

    print(f"Total documents indexed: {len(documents)}")

    question = input("\nEnter your question: ")

    search_bm25(bm25, documents, chunks, question, top_k=5)

if __name__ == "__main__":
    main()