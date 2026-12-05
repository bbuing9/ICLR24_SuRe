from retrievers import rrf_fuse
QUERY_DECOMPOSITION_PROMPT = """
You break down complex, multi-step questions. When the user asks a question, identify the first piece of information that must be found before the full question can be answered. Respond with one simpler question that asks for that piece of information.

Rules:
- Output only the new question, with no explanation or answer.
- Ask exactly one question.
- The question must be simpler than the original and directly help solve it.

Example:
    user: In what year was the founder of the company that makes the iPhone born?
    assistant: Who is the founder of the company that makes the iPhone?

Example:
    user: What river flows through the capital city of the country that hosted the 2016 Summer Olympics?
    assistant: Which country hosted the 2016 Summer Olympics?
"""

def get_subquestions(question, llm):
    messages = []

    messages.append({"role": "system", "content": QUERY_DECOMPOSITION_PROMPT})
    messages.append({"role": "user", "content": question })

    return llm.chat(messages)

def gather_contexts(question, retriever, llm, k, depth=50):

    subquestion = get_subquestions(question=question, llm=llm)

    sub_hit = retriever.retrieve(subquestion, max(k, depth))
    hit = retriever.retrieve(question, max(k, depth))

    return combine_hits(hit, sub_hit, depth=depth), {"queries": [question]} 


def combine_hits(p, q, depth=50):
    return rrf_fuse([p, q], depth)