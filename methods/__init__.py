"""This is basically to make it very easy to switch and compare and extend different ways to set up the model such as different ways to retrieve or how many queries and how"""
from methods.single import gather_contexts as single_strategy
from methods.query_decomp import gather_contexts as decomp_strategy
from retrievers import BM25Retriever


def get_retriever(name, **kwargs):
    if name == "bm25":
        return BM25Retriever(**kwargs)
    raise ValueError(f"Unknown retriever: {name}")


def get_strategy(name):
    if name == "single":
        return single_strategy
    elif name == "query_decomp":
        return decomp_strategy
    raise ValueError(f"Unknown strategy: {name}")
