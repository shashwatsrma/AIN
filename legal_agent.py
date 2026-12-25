from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
import json
from annex_lookup import get_referenced_annex_images


from compare_retrieval import (
    load_chunks,
    get_chroma_collection,
    load_embedding_model,
    build_bm25_index,
    get_agent_evidence
)

llm = ChatOllama(
    model="qwen3:4b-instruct-2507-q4_K_M",
    temperature=0,
    num_ctx=8192
)

class LegalRAGState(TypedDict):

    question: str

    sub_queries: list[str]

    evidence: list[dict]

    evaluated_evidence: list[dict]

    evidence_sufficient: bool

    additional_queries: list[str]

    final_answer: str
    annex_images: list[str]


    # Retrieval resources
    chunks: list[dict]
    collection: object
    model: object
    bm25: object

def initialize_retrieval():

    print("\nInitializing hybrid retrieval system...")

    chunks = load_chunks()

    collection = get_chroma_collection()

    model = load_embedding_model()

    bm25, documents = build_bm25_index(chunks)

    print("Hybrid retrieval initialized successfully.")

    return chunks, collection, model, bm25



def query_decomposition_agent(state: LegalRAGState):

    question = state["question"]

    print("\nAnalyzing user question:", question)

    prompt = f"""
    You are a query decomposition agent for a legal question-answering system.

    Your task is to analyze the user's question and decide whether it needs
    to be divided into smaller search queries.

    Rules:
    1. If the question is simple, return it as one query.
    2. If the question is complex, divide it into focused sub-queries.
    3. Preserve the original language of the question.
    4. Do not answer the legal question.
    5. Do not invent legal provisions or section numbers.
    6. Return only valid JSON.
    7. Preserve all important conditions, relationships, and parties
   mentioned in the original question when creating sub-queries.
   Example:
    8. The sub-queries MUST be written in the same language
   as the user's original question. Never translate them
   into another language.
   9. When a question involves multiple people, make the
   responsible person's action and the resulting event
   grammatically clear. Never create ambiguity about
   who performed an action.
User question:
"If an unlicensed person drives a vehicle, causes an accident,
and injures someone, what penalties apply to the driver and owner?"

Good output:
{{
    "is_complex": true,
    "sub_queries": [
        "What penalty applies to an unlicensed driver who causes bodily impairment?",
        "What penalty applies to a vehicle owner who permits an unlicensed person to drive and bodily impairment occurs?"
    ]
}}

Important:
Notice that the second query preserves the condition
that the owner permitted an unlicensed person to drive.

    Output format:
    {{
        "is_complex": true,
        "sub_queries": ["query 1", "query 2"]
    }}
Example:

User question:
यदि चालक अनुमतिपत्र नभएको व्यक्तिले सवारी चलाउँदा दुर्घटना भएर कसैलाई चोट लाग्यो भने चालक र सवारी धनीलाई के सजाय हुन्छ?

Expected JSON:
{{
    "is_complex": true,
    "sub_queries": [
        "चालक अनुमतिपत्र नभएको अवस्थामा सवारी चलाउँदा दुर्घटना भई कसैलाई चोट लागेमा चालकलाई के सजाय हुन्छ?",
        "सवारी धनीले चालक अनुमतिपत्र नभएको व्यक्तिलाई सवारी चलाउन अनुमति दिएको अवस्थामा दुर्घटना भई कसैलाई चोट लागेमा धनीलाई के सजाय हुन्छ?"
    ]
}}
    User question:
    {question}

    """

    response = llm.invoke(prompt)

    print("\nQwen response:")
    print(response.content)

    result = json.loads(response.content)

    if result["is_complex"]:
        sub_queries = result["sub_queries"]
    else:
        sub_queries = [question]

    return {
        "sub_queries": sub_queries
    }



def retrieval_agent(state: LegalRAGState):

    print("\n========== RETRIEVAL AGENT ==========")

    queries = state["sub_queries"]

    unique_evidence = {}

    for query_index, query in enumerate(queries, start=1):

        print("\nSearching query:", query)

        evidence = get_agent_evidence(
            query,
            state["model"],
            state["collection"],
            state["bm25"],
            state["chunks"]
        )

        print("Evidence retrieved:", len(evidence))

        for item in evidence:

            chunk_id = item["chunk_id"]
            score = item.get("rrf_score", 0)

            if chunk_id not in unique_evidence:

                unique_evidence[chunk_id] = {
                    **item,
                    "retrieval_matches": [],
                    "total_rrf_score": 0
                }

            unique_evidence[chunk_id]["retrieval_matches"].append({
                "query_index": query_index,
                "query": query,
                "rrf_score": score
            })

            unique_evidence[chunk_id]["total_rrf_score"] += score

    deduplicated_evidence = list(unique_evidence.values())

    # Preserve the best individual RRF score for compatibility.
    for item in deduplicated_evidence:

        item["rrf_score"] = max(
            match["rrf_score"]
            for match in item["retrieval_matches"]
        )

    # Rank by combined support across the subqueries.
    deduplicated_evidence.sort(
        key=lambda item: item["total_rrf_score"],
        reverse=True
    )

    print("\nTOTAL UNIQUE EVIDENCE:", len(deduplicated_evidence))

    print("\n========== MERGED RETRIEVAL EVIDENCE ==========")

    for item in deduplicated_evidence:

        print(
            f"Section: {item.get('clause_number')} | "
            f"Best RRF: {item['rrf_score']:.6f} | "
            f"Combined RRF: {item['total_rrf_score']:.6f} | "
            f"Retrieved by: {len(item['retrieval_matches'])} queries"
        )

    return {
        "evidence": deduplicated_evidence
    }


def evidence_evaluation_agent(state: LegalRAGState):

    import time

    print("\n========== EVIDENCE EVALUATION AGENT ==========")

    question = state["question"]
    evidence = state["evidence"]

    if not evidence:
        return {"evaluated_evidence": []}

    BATCH_SIZE = 3

    evaluations = {}

    start_time = time.time()

    for start in range(0, len(evidence), BATCH_SIZE):

        batch = evidence[start:start + BATCH_SIZE]

        evaluation_evidence = []

        for offset, item in enumerate(batch):

            evaluation_evidence.append({
                "index": start + offset,
                "section": item.get("clause_number"),
                "title": item.get("title"),
                "content": item.get("content")
            })

        print(
            f"\nEvaluating chunks "
            f"{start + 1} to {start + len(batch)} "
            f"of {len(evidence)}"
        )

        prompt = f"""
You are a Nepalese legal evidence evaluation assistant.

Evaluate the following legal provisions against the user's question.

USER QUESTION:
{question}

LEGAL PROVISIONS:
{json.dumps(evaluation_evidence, ensure_ascii=False, indent=2)}

For each provision, classify it as exactly one of:

1. Directly relevant:
   Establishes the main punishment or legal consequence.

2. Supporting:
   Establishes a related legal duty, responsibility,
   condition, exception, or compensation.

3. Irrelevant:
   Does not meaningfully apply to the question.

Important:
- Distinguish bodily impairment from death.
- Do not confuse criminal punishment with compensation.
- Preserve the conditions of each provision.
- Evaluate each provision independently.
- Do not invent legal information.
- Return exactly one evaluation for every input provision.
- Preserve the original index field.

Return ONLY valid JSON in this format:

{{
    "evaluations": [
        {{
            "index": 0,
            "category": "Directly relevant",
            "reason": "Explanation"
        }}
    ]
}}
"""

        response = llm.invoke(prompt)

        result = json.loads(response.content)

        for item in result["evaluations"]:

            evaluations[item["index"]] = item

    print(
        f"\nEvidence evaluation completed in "
        f"{time.time() - start_time:.2f} seconds"
    )

    evaluated_evidence = []

    for index, item in enumerate(evidence):

        evaluation = evaluations.get(index)

        if evaluation is None:

            item["relevance"] = "Supporting"

            item["relevance_reason"] = (
                "No evaluation returned; retained for safety."
            )

        else:

            item["relevance"] = evaluation["category"]

            item["relevance_reason"] = evaluation["reason"]

        evaluated_evidence.append(item)

        print(
            item.get("clause_number"),
            "|",
            item["relevance"]
        )

    return {
        "evaluated_evidence": evaluated_evidence
    }


def answer_generation_agent(state: LegalRAGState):
    import time

    print("\n========== ANSWER GENERATION AGENT ==========")

    question = state["question"]
    evidence = [
    {
    "section": item.get("clause_number"),
    "title": item.get("title"),
    "content": item.get("content"),
    "referenced_annexes": item.get("referenced_annexes", [])
    }
    for item in state["evaluated_evidence"]
    if item.get("relevance", "").strip().lower()
    in ["directly relevant", "supporting"]
]

    prompt = f"""
You are a Nepalese legal assistant.

Answer the user's question using only the legal evidence provided.

USER QUESTION:
{question}

LEGAL EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, indent=2)}

INSTRUCTIONS:

1. Answer in the same language as the user's question.

2. Use only the legal evidence provided. Do not introduce
   legal provisions, penalties, definitions, or facts that
   are not supported by the evidence.

3. Identify which provisions directly answer the question
   and which provisions provide additional legal context.
   Focus on the provisions that are actually applicable.

4. Carefully preserve the conditions, exceptions,
   limitations, thresholds, and requirements stated in
   each legal provision.

5. Do not assume that a legal condition is satisfied unless
   the question or evidence establishes it. If an important
   fact is missing, clearly identify it and explain the
   possible legal outcomes conditionally.

6. SUBSECTION DEPENDENCY CHECK — VERY IMPORTANT:

   Before stating any punishment, examine the complete text
   of every subsection of the directly relevant section.

   a. Identify the main or base punishment first.

   b. Check whether another subsection adds to, reduces,
      replaces, or depends on the punishment in another
      subsection.

   c. If a subsection says that an additional punishment
      applies alongside the punishment under another
      subsection, you MUST explain both. Never present
      the additional punishment as the entire punishment.

   d. If a subsection specifies half of the main offender's
      punishment, first identify the main offender's
      applicable punishment, then explain the half-punishment
      for the responsible person.

   e. If the main punishment has different outcomes depending
      on conditions, explain those outcomes separately.
      Do not select one outcome unless the facts establish it.

   f. Never omit an applicable subsection simply because
      another subsection contains a more explicit fine or
      punishment.

   Example of the required reasoning:
   If subsection (2) states that a fine is imposed in addition
   to the punishment under subsection (1), explain the
   punishment under subsection (1) AND the additional fine
   under subsection (2). Do not report only the additional fine.

7. Distinguish between different types of legal consequences,
   such as criminal punishment, compensation, administrative
   penalties, and procedural requirements, whenever relevant
   to the question. Do not introduce distinctions that are
   unrelated to the question.

8. Clearly identify the person or authority to whom each
   legal responsibility, right, or consequence applies.

9. Cite the relevant section and subsection numbers for
   every important legal conclusion. Ensure that the
   explanation accurately reflects the cited provision.

10. If the provided evidence is insufficient, incomplete,
    or conflicting, explain the limitation instead of
    guessing or presenting an uncertain conclusion as fact.

11. Answer the actual question directly. Avoid unrelated
    legal explanations, unnecessary repetition, and
    unsupported assumptions.

12. Present the answer in a clear and logical structure.
    Use headings or numbered points when they improve
    readability, but do not force an irrelevant structure.
13. LEGAL ACCURACY CHECK:

   Before producing the final answer:

   - Verify every numerical value against the evidence.
   - Never invent, estimate, or calculate a punishment
     unless the evidence explicitly supports it.
   - If a punishment depends on another subsection,
     clearly explain that dependency.
   - Preserve all alternative outcomes and conditions.
   - Do not confuse the conditions of one provision
     with those of another provision.
   - If an exact punishment cannot be established,
     state the legal rule without inventing a number.
FINAL ANSWER:
"""
    print("Sending prompt to Qwen...")
    start_time = time.time()

    response = llm.invoke(prompt)

    print(f"Qwen response received in {time.time() - start_time:.2f} seconds")
    

    final_answer = response.content.strip()

    print("\n========== FINAL LEGAL ANSWER ==========")
    print(final_answer)

    relevant_chunks = [
    item
    for item in state["evaluated_evidence"]
    if item.get("relevance", "").strip().lower()
    in ["directly relevant", "supporting"]
    ]

    annex_images = get_referenced_annex_images(relevant_chunks)

    return {
        "final_answer": final_answer,
        "annex_images": annex_images
    }

graph_builder = StateGraph(LegalRAGState)

graph_builder.add_node(
    "query_decomposition",
    query_decomposition_agent
)

graph_builder.add_node(
    "retrieval",
    retrieval_agent
)

graph_builder.add_node(
    "evidence_evaluation",
    evidence_evaluation_agent
)


graph_builder.add_node("answer_generation", answer_generation_agent)

graph_builder.add_edge(START, "query_decomposition")
graph_builder.add_edge("query_decomposition", "retrieval")
graph_builder.add_edge("retrieval", "evidence_evaluation")
graph_builder.add_edge("evidence_evaluation", "answer_generation")
graph_builder.add_edge("answer_generation", END)

graph = graph_builder.compile()

if __name__ == "__main__":


    chunks, collection, model, bm25 = initialize_retrieval()

    initial_state = {
        "question": "चालक अनुमतिपत्र नभएको व्यक्तिले सवारी चलाउँदा दुर्घटना भई कसैको अङ्गभङ्ग भएमा चालक र सवारी धनीलाई के सजाय हुन्छ?",
        "sub_queries": [],
        "evidence": [],
        "evidence_sufficient": False,
        "additional_queries": [],
        "final_answer": "",
        "chunks": chunks,
        "collection": collection,
        "model": model,
        "bm25": bm25,
        "evaluated_evidence": [],
    }

    result = graph.invoke(initial_state)

    print("\n========== ANNEX IMAGES ==========")
    print(result.get("annex_images", []))
    print("\n========== EVALUATED EVIDENCE ==========")

    for item in result["evaluated_evidence"]:

        print(
            "Section:", item["clause_number"],
            "| Category:", item["relevance"],
            "| Reason:", item["relevance_reason"]
        )
    print("\n========== FINAL RETRIEVED EVIDENCE ==========")

    for item in result["evidence"]:
        print(
            "Section:", item["clause_number"],
            "| Title:", item["title"]
        )