import csv
from openai import OpenAI


from core.embedder import embed_texts
from core.store import get_collection
from core.retriever import retrieve_top_k
from core.reasoner import make_prompt


test_cases = [
    {
        "question": "What is the main topic of the document?",
        "expected_answer": "animals"
    },
    {
        "question": "What animal is mentioned in the document?",
        "expected_answer": "elephant"
    },
    {
        "question": "Where do yaks live?",
        "expected_answer": "Himalayan Mountains"
    },
    {
        "question": "What is the Bengal Tiger?",
        "expected_answer": "weighs 500 pounds"
    },
    {
        "question": "How fast can an Asiatic Cheetah run?",
        "expected_answer": "75 miles per hour"
    },
    {
        "question": "What is unique about kangaroos?",
        "expected_answer": "hops on two legs"
    },
    {
        "question": "What do panda bears eat?",
        "expected_answer": "bamboo"
    },
    {
        "question": "How big is the Giant Clam?",
        "expected_answer": "four feet"
    },
    {
        "question": "What is the national animal of India?",
        "expected_answer": "Bengal tiger"
    },
    {
        "question": "How many Asiatic Cheetahs are left on earth?",
        "expected_answer": "fewer than 100"
    },
    {
        "question": "What animal is unique to Australia?",
        "expected_answer": "kangaroo"
    },
    {
        "question": "What is the bird of paradise known for?",
        "expected_answer": "bird of paradise"
    },
]


def contains_expected(text, expected):
    return expected.lower() in text.lower()


def retrieval_hit(retrieved_chunks, expected_answer):
    return any(
        contains_expected(chunk["text"], expected_answer)
        for chunk in retrieved_chunks
    )


def answer_correct(answer, expected_answer):
    return contains_expected(answer, expected_answer)


def citation_valid(answer, retrieved_chunks, expected_answer):
    cited_chunks = [
        chunk for chunk in retrieved_chunks
        if f"[p{chunk['page']}-c{chunk['chunk_index']}]" in answer
    ]

    return any(
        contains_expected(chunk["text"], expected_answer)
        for chunk in cited_chunks
    )


def run_eval(
    persist="./vectorstore",
    k=5,
    embed_model="text-embedding-3-small",
    llm_model="gpt-4.1-mini"
):
    client = OpenAI()
    collection = get_collection(persist)

    results = []

    for case in test_cases:
        question = case["question"]
        expected = case["expected_answer"]

        q_emb = embed_texts(client, [question], embed_model)[0]
        retrieved = retrieve_top_k(collection, q_emb, k)

        prompt = make_prompt(question, retrieved)
        response = client.responses.create(
            model=llm_model,
            input=prompt
        )

        answer = response.output_text

        r_hit = retrieval_hit(retrieved, expected)
        a_correct = answer_correct(answer, expected)
        c_valid = citation_valid(answer, retrieved, expected)

        results.append({
            "question": question,
            "expected_answer": expected,
            "answer": answer,
            "retrieval_hit": r_hit,
            "answer_correct": a_correct,
            "citation_valid": c_valid
        })
    print("\nQUESTION:", question)
    print("EXPECTED:", expected)

    for i, chunk in enumerate(retrieved, 1):
        print(f"\nChunk {i}: [p{chunk['page']}-c{chunk['chunk_index']}]")
        print(chunk["text"][:500])

    total = len(results)

    retrieval_accuracy = sum(r["retrieval_hit"] for r in results) / total
    answer_accuracy = sum(r["answer_correct"] for r in results) / total
    citation_validity = sum(r["citation_valid"] for r in results) / total

    print("\nEvaluation Results")
    print("=" * 50)
    print(f"Retrieval Accuracy: {retrieval_accuracy:.0%}")
    print(f"Answer Accuracy: {answer_accuracy:.0%}")
    print(f"Citation Validity: {citation_validity:.0%}")

    with open("rag_eval_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print("\nSaved detailed results to rag_eval_results.csv")


if __name__ == "__main__":
    run_eval()