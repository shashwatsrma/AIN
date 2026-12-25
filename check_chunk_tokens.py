
import json
from transformers import AutoTokenizer

# 1. Load BGE-M3 tokenizer
tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")

# 2. Set your embedding limit
MAX_LENGTH = 512

# 3. Load your existing AIN chunks
with open(
    "all_chunks_with_summaries.json",
    "r",
    encoding="utf-8"
) as file:
    chunks = json.load(file)

# 4. Calculate token count for every chunk
results = []

for chunk in chunks:

    title = (chunk.get("title") or "").strip()
    content = (chunk.get("content") or "").strip()

    # Same format we intend to embed
    text = f"{title}. {content}" if title else content

    # Count tokens without truncating
    tokens = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    token_count = len(tokens)

    results.append({
        "chunk_id": chunk.get("chunk_id"),
        "title": title,
        "token_count": token_count,
        "exceeds_limit": token_count > MAX_LENGTH
    })

# 5. Display results
print("\n========== TOKEN COUNT REPORT ==========")

for item in results:
    status = (
        "EXCEEDS LIMIT"
        if item["exceeds_limit"]
        else "OK"
    )

    print(
        f'{item["chunk_id"]}: '
        f'{item["token_count"]} tokens - {status}'
    )

# 6. Calculate statistics
counts = [item["token_count"] for item in results]

exceeded = [
    item for item in results
    if item["exceeds_limit"]
]

print("\n========== SUMMARY ==========")
print("Total chunks:", len(results))
print("Longest chunk:", max(counts))
print("Shortest chunk:", min(counts))
print("Average tokens:", round(sum(counts) / len(counts), 2))
print("Chunks within limit:", len(results) - len(exceeded))
print("Chunks exceeding limit:", len(exceeded))

# 7. Show only problematic chunks
if exceeded:
    print("\n========== CHUNKS TO INSPECT ==========")

    for item in exceeded:
        print(
            item["chunk_id"],
            "-",
            item["token_count"],
            "tokens"
        )
else:
    print("\nAll chunks fit within MAX_LENGTH!")

# 8. Save report
with open(
    "token_count_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=4, ensure_ascii=False)

print("\nReport saved as token_count_report.json")
