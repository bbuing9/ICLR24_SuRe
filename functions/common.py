import pprint
import json
import copy
import numpy as np
from tqdm import tqdm
import time

from datetime import timedelta, datetime

llm_client = None


def set_llm_client(client):
    global llm_client
    llm_client = client


################## Basic Functions ##################

def api_query(model, query, temp, iters):
    if llm_client is None:
        raise RuntimeError("LLM client not set. Call set_llm_client(client) first.")

    # send the prompt through mistral wrapper instead of the openai api
    results = []
    for i in range(iters):
        reply = llm_client.chat(query, model=model, temperature=temp, seed=42 + i)
        results.append(reply)

    return results

# Note. Without constraints on output words, LLMs are too verbose as we consider zero-shot setup. 
# Therefore, we commonly apply constraints on number of words for both baseline and ours.

def get_query_baseline(dataset, idx, n_articles=10, start_idx=0):
    data = dataset[idx]
    if n_articles > 0:
        # only look up contexts when we need passages
        len_ctxs = len(data['contexts'])
        text = ""
        for i in range(start_idx, start_idx+n_articles):
            idx_ctx = (i % len_ctxs)
            text += f"Passage #{i+1} Title: {data['contexts'][idx_ctx]['title']}\nPassage #{i+1} Text: {data['contexts'][idx_ctx]['text']} \n\n"
        text += f"Task description: predict the answer to the following question. Do not exceed 3 words."
        text += f"\n\nQuestion: {data['question']}."
        text += f"\n\nAnswer: "
    else:
        text = f"Task description: predict the answer to the following question. Do not exceed 3 words."
        text += f"\n\nQuestion: {data['question']}."
        text += f"\n\nAnswer: "
        
    return text

def use_api_base(model, dataset, iters=1, n_articles=10, temp=0.0, start_idx=0):
    res = []
    
    for i, example in tqdm(enumerate(dataset)):
        query = get_query_baseline(dataset, i, n_articles, start_idx)
        res_i = api_query(model, query, temp, iters)
        res.append(res_i)
    return res