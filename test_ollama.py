from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen3:4b-instruct-2507-q4_K_M",
    temperature=0,
    num_predict=80
)

print("Sending question to Qwen...\n")

for chunk in llm.stream("नमस्कार! आफ्नो परिचय दिनुहोस्।"):
    print(chunk.content, end="", flush=True)

print("\n\nResponse completed.")