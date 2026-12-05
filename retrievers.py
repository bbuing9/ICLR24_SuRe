"""The different ways to retrieve information, so that later we can just extend it with extra retriever methods"""
import json
import os

import bm25s
import Stemmer

STEMMER = Stemmer.Stemmer("english")


class BM25Retriever:
    name = "bm25"

    def __init__(self, corpus_path="data/corpus.jsonl", index_dir="data/index/bm25"):
        self.corpus_path = corpus_path
        self.index_dir = index_dir

        # load pid, title, text
        self.docs = []
        with open(corpus_path, "r", encoding="utf-8") as corpus_file:
            for line in corpus_file:
                item = json.loads(line)

                self.docs.append({
                    "pid": item["pid"],
                    "title": item["title"],
                    "text": item["text"],
                })

        if os.path.isdir(index_dir) and os.listdir(index_dir):
            self.retriever = bm25s.BM25.load(index_dir, mmap=True)

        else:
            corpus = [f"{doc['title']} {doc['text']}" for doc in self.docs]
            self.retriever = bm25s.BM25()
            self.retriever.index(bm25s.tokenize(corpus, stopwords="en", stemmer=STEMMER))

            os.makedirs(index_dir, exist_ok=True)
            self.retriever.save(index_dir)

    def retrieve(self, query, k):
        if not query or not query.strip() or not self.docs or k <= 0:
            return []

        query_tokens = bm25s.tokenize([query], stopwords="en", stemmer=STEMMER, show_progress=False)

        # return empty list if all query words were stopwords or punctuation
        if not query_tokens.ids or len(query_tokens.ids[0]) == 0:
            return []

        top_k = min(k, len(self.docs))
        doc_ids, scores = self.retriever.retrieve(query_tokens, k=top_k, show_progress=False)

        results = []
        for doc_idx, score in zip(doc_ids[0], scores[0]):
            doc = self.docs[int(doc_idx)]

            results.append({
                "pid": doc["pid"],
                "title": doc["title"],
                "text": doc["text"],
                "score": float(score),
            })

        return results


def rrf_fuse(result_lists, k, rrf_k=60):
    fused_scores = {}
    docs_by_pid = {}

    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            pid = doc["pid"]
            fused_scores[pid] = fused_scores.get(pid, 0.0) + (1.0 / (rrf_k + rank))

            if pid not in docs_by_pid:
                docs_by_pid[pid] = doc

    ranked_pids = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)

    fused_results = []
    for pid, fused_score in ranked_pids[:k]:
        doc_copy = dict(docs_by_pid[pid])
        doc_copy["score"] = float(fused_score)

        fused_results.append(doc_copy)

    return fused_results


