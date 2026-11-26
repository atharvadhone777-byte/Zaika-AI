
from pathlib import Path
from rag.vector_store import KnowledgeVectorStore

store = KnowledgeVectorStore.load(
    Path("models/v1/rag_knowledge_store.joblib")
)

questions = [
    "How can I replace milk in a recipe?",
    "What can I use instead of butter?",
    "How do I prepare a vegetarian meal?"
]

for question in questions:

    print("\nQuestion:", question)

    results = store.search(question, top_k=3)

    for result in results:
        print("Topic:", result["topic"])
        print("Score:", result["score"])
        print("Content:", result["content"][:200])
