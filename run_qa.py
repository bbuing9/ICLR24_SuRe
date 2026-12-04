"""Runner for retrieval and HotpotQA RAG or SuRe runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time

from tqdm import tqdm

from functions.common import set_llm_client, use_api_base
from functions.get_preds import sure_infer
from llm import DEFAULT_MODEL, LLMClient, LLMError
from methods import get_retriever, get_strategy
from postprocess import clean_answer


def load_questions(split_name, limit=None):
    path = os.path.join("data", f"questions_{split_name}.jsonl")
    questions = []

    with open(path, "r", encoding="utf-8") as questions_file:
        for line in questions_file:
            questions.append(json.loads(line))

            if limit is not None and len(questions) >= limit:
                break

    return questions


def answer_one_question(question_item, args, model_name, retriever, strategy, llm):
    question_id = question_item["id"]
    question_text = question_item["question"]

    answer = ""
    answer_raw = ""
    candidate_pids = []
    reader_pids = []
    strat_trace = {}
    error_msg = None

    try:
        if args.reader != "closed_book":
            candidates, strat_trace = strategy(
                question_text,
                retriever,
                llm,
                k=args.k,
                depth=args.depth,
            )

            candidate_pids = [doc["pid"] for doc in candidates]
            reader_contexts = candidates[:args.k]
            reader_pids = [doc["pid"] for doc in reader_contexts]

        else:
            reader_contexts = []

        if args.reader != "none":
            # sure expects a list of questions and returns [[answer]]
            item = {"question": question_text, "contexts": reader_contexts}

            if args.reader == "closed_book":
                raw_preds = use_api_base(model_name, [item], iters=1, n_articles=0, temp=0.0)
                answer_raw = raw_preds[0][0]

            elif args.reader == "rag_base":
                raw_preds = use_api_base(model_name, [item], iters=1, n_articles=len(reader_contexts), temp=0.0)
                answer_raw = raw_preds[0][0]

            elif args.reader == "sure":
                raw_preds = sure_infer(
                    model_name,
                    [item],
                    iters=1,
                    n_articles=len(reader_contexts),
                    save_steps=False,
                )

                answer_raw = raw_preds[0][0]

            if answer_raw is None:
                answer_raw = ""

            if args.no_postprocess:
                answer = answer_raw

            else:
                answer = clean_answer(answer_raw, question_text)


    except LLMError as err:
        error_msg = str(err)
        answer = ""

    return {
        "id": question_id,
        "question": question_text,
        "answer": answer,
        "answer_raw": answer_raw,
        "candidate_pids": candidate_pids,
        "reader_pids": reader_pids,
        "trace": strat_trace,
        "error": error_msg,
    }


def main():
    parser = argparse.ArgumentParser(description="Run retrieval and QA over HotpotQA splits.")
    parser.add_argument("--split", required=True, choices=["heldout_200", "heldout_1k", "heldout_5k", "dev"])
    parser.add_argument("--retriever", default="bm25")
    parser.add_argument("--strategy", default="single")
    parser.add_argument("--reader", default="sure", choices=["none", "closed_book", "rag_base", "sure"])
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--depth", type=int, default=50)
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no_postprocess", action="store_true")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--allow_errors", action="store_true")
    parser.add_argument("--run_name", required=True)
    args = parser.parse_args()

    # needs the final flag to run dev
    if args.split == "dev" and not args.final:
        print("Error: --split dev requires --final to prevent accidental Dev evaluation.")
        sys.exit(1)

    start_time = time.time()
    questions = load_questions(args.split, limit=args.limit)
    model_name = args.model or DEFAULT_MODEL

    retriever = None
    strategy = None
    if args.reader != "closed_book":
        print(f"Loading retriever ({args.retriever}) and strategy ({args.strategy})")
        retriever = get_retriever(args.retriever)
        strategy = get_strategy(args.strategy)

    # skip creating the API client on just local BM25 retrieval runs
    needs_llm = args.reader != "none" or args.strategy != "single" or args.retriever != "bm25"
    llm = None

    if needs_llm:
        llm = LLMClient(default_model=model_name)
        set_llm_client(llm)

    # run questions in parallel while keeping order
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = []

        for q in questions:
            future = executor.submit(answer_one_question, q, args, model_name, retriever, strategy, llm)
            futures.append(future)

        results = []
        for future in tqdm(futures, desc=args.run_name):
            results.append(future.result())

    run_dir = os.path.join("runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    trace_path = os.path.join(run_dir, "trace.jsonl")
    with open(trace_path, "w", encoding="utf-8") as trace_file:
        for row in results:
            trace_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    if args.reader != "none":
        predictions = {
            "answer": {row["id"]: row["answer"] for row in results},
            "sp": {},
        }

        pred_path = os.path.join(run_dir, "predictions.json")

        with open(pred_path, "w", encoding="utf-8") as pred_file:
            json.dump(predictions, pred_file, ensure_ascii=False, indent=2)

    error_count = sum(1 for row in results if row["error"] is not None)
    elapsed_s = round(time.time() - start_time, 2)

    if llm is not None:
        usage = llm.usage_summary()
        llm.close()

    else:
        usage = {
            "live_calls": 0,
            "cached_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    meta = {
        "args": vars(args),  # convert flags to a dict
        "model": model_name,
        "num_questions": len(results),
        "elapsed_s": elapsed_s,
        "usage": usage,
        "error_count": error_count,
    }

    meta_path = os.path.join(run_dir, "meta.json")
    with open(meta_path, "w", encoding="utf-8") as meta_file:
        json.dump(meta, meta_file, ensure_ascii=False, indent=2)

    print(f"Done in {elapsed_s}s. Saved outputs to {run_dir} (errors: {error_count}).")

    if error_count > 0 and not args.allow_errors:
        print("Exiting non-zero because error_count > 0 (pass --allow_errors to override).")
        sys.exit(1)


if __name__ == "__main__":
    main()
