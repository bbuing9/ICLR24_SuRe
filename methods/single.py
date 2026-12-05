# Strategy with a single retrieval call
def gather_contexts(question, retriever, llm, k, depth=50):
    hits = retriever.retrieve(question, max(k, depth))
    return hits, {"queries": [question]}
