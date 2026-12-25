from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3:4b-instruct-2507-q4_K_M",
    temperature=0
)

print("Qwen model initialized successfully.")

question = "What punishment applies to an unlicensed driver who causes an accident and injures someone?"

prompt = f"""
You are a Nepali legal search-query expansion assistant.

The legal document is written in Nepali.

Original question:
{question}

Generate alternative Nepali legal search terms that may appear
in the relevant legal provisions.

Rules:
1. Preserve every important legal condition.
2. Do not answer the legal question.
3. Do not invent legal provisions or section numbers.
4. Include alternative Nepali expressions for important terms.
5. Include terms relating to the driver, vehicle owner,
   driving licence, accident, injury, and punishment.
6. Return only the Nepali search terms, separated by spaces.
"""

print("\nAsking Qwen to expand the query...")

response = llm.invoke(prompt)

print("\nQwen finished generating the query.")

print("\nOriginal question:")
print(question)

print("\\nExpanded Nepali search terms:")
print(response.content)