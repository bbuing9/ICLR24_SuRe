"""Prepare pooled HotpotQA corpus, fixed splits, and evaluation files.

Outputs under --data_dir (default: data):
  corpus.jsonl, corpus_stats.json
  splits/{dev,heldout_5k,heldout_1k,heldout_200,train_fit}.txt
  questions_{heldout_200,heldout_1k,heldout_5k,dev}.jsonl
  gold_{heldout_200,heldout_1k,heldout_5k,dev}.json
"""
import argparse
import hashlib
import json
import os
import random
import unicodedata
import datasets



def join_sentences(sentences):
    return " ".join(sentence.strip() for sentence in sentences if sentence.strip())


def norm_text(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def make_pid(title, text):
    combined_key = f"{norm_text(title)}\x00{norm_text(text)}"
    return hashlib.sha1(combined_key.encode("utf-8")).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description="Prepare HotpotQA pooled corpus and splits.")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)
    splits_dir = os.path.join(args.data_dir, "splits")
    os.makedirs(splits_dir, exist_ok=True)

    print("Loading HotpotQA Dataset")
    dataset = datasets.load_dataset("hotpotqa/hotpot_qa", "distractor")

    print("Building Pooled Corpus")
    corpus_by_id = {}
    total_paragraphs_seen = 0
    empty_paragraphs_skipped = 0

    for split_name in ("train", "validation"):
        for example in dataset[split_name]:
            for title, sentences in zip(example["context"]["title"], example["context"]["sentences"]):
                total_paragraphs_seen += 1
                paragraph_text = join_sentences(sentences)
                if not paragraph_text:
                    empty_paragraphs_skipped += 1
                    continue

                paragraph_id = make_pid(title, paragraph_text)
                if paragraph_id not in corpus_by_id:
                    corpus_by_id[paragraph_id] = {
                        "pid": paragraph_id,
                        "title": unicodedata.normalize("NFC", title),
                        "text": paragraph_text,
                        "sentences": list(sentences),
                    }

    corpus_path = os.path.join(args.data_dir, "corpus.jsonl")
    with open(corpus_path, "w", encoding="utf-8") as corpus_file:
        for paragraph_record in sorted(corpus_by_id.values(), key=lambda record: record["pid"]):
            corpus_file.write(json.dumps(paragraph_record, ensure_ascii=False) + "\n")

    unique_titles = {record["title"] for record in corpus_by_id.values()}
    total_words = sum(len(record["text"].split()) for record in corpus_by_id.values())
    average_words = round(total_words / len(corpus_by_id), 2) if corpus_by_id else 0.0

    print(f"Checking Gold Coverage ({len(corpus_by_id)} unique paragraphs)")
    gold_paragraphs_checked = 0
    gold_empty_skipped = 0
    gold_paragraphs_missing = 0

    for split_name in ("train", "validation"):
        for example in dataset[split_name]:
            context_by_title = dict(zip(example["context"]["title"], example["context"]["sentences"]))

            for supporting_title in set(example["supporting_facts"]["title"]):
                if supporting_title not in context_by_title:
                    gold_paragraphs_missing += 1
                    continue

                paragraph_text = join_sentences(context_by_title[supporting_title])
                if not paragraph_text:
                    gold_empty_skipped += 1
                    continue

                gold_paragraphs_checked += 1
                if make_pid(supporting_title, paragraph_text) not in corpus_by_id:
                    gold_paragraphs_missing += 1

    assert gold_paragraphs_missing == 0, f"Missing {gold_paragraphs_missing} gold supporting paragraphs in corpus"

    print("Creating Fixed Splits")
    dev_ids = [example["id"] for example in dataset["validation"]]

    # Basically the idea is we want to split the data but keeping the ratio of the hard bridge and hard comparison questions the same
    # because they are the most important when deciding the improvement of the model performance
    hard_bridge_ids, hard_comparison_ids = [], []

    for example in dataset["train"]:
        if example["level"] == "hard":
            if example["type"] == "bridge":
                hard_bridge_ids.append(example["id"])

            elif example["type"] == "comparison":
                hard_comparison_ids.append(example["id"])

    random_generator = random.Random(args.seed)
    random_generator.shuffle(hard_bridge_ids)
    random_generator.shuffle(hard_comparison_ids)

    total_hard_bridge = len(hard_bridge_ids)
    total_hard_comparison = len(hard_comparison_ids)
    bridge_ratio = total_hard_bridge / (total_hard_bridge + total_hard_comparison)

    heldout_5k_ids = []

    for tier_size in (200, 800, 4000):
        bridge_take = round(tier_size * bridge_ratio)
        comparison_take = tier_size - bridge_take

        tier_ids = hard_bridge_ids[:bridge_take] + hard_comparison_ids[:comparison_take]
        del hard_bridge_ids[:bridge_take], hard_comparison_ids[:comparison_take]

        random_generator.shuffle(tier_ids)
        heldout_5k_ids.extend(tier_ids)

    heldout_5k_id_set = set(heldout_5k_ids)
    splits = {
        "dev": dev_ids,
        "heldout_5k": heldout_5k_ids,
        "heldout_1k": heldout_5k_ids[:1000],
        "heldout_200": heldout_5k_ids[:200],
        "train_fit": [example["id"] for example in dataset["train"] if example["id"] not in heldout_5k_id_set],
    }

    for split_name, split_ids in splits.items():
        with open(os.path.join(splits_dir, f"{split_name}.txt"), "w", encoding="utf-8") as split_file:
            split_file.write("\n".join(split_ids) + "\n")

    print("Exporting Questions and Official Gold Files")
    examples_by_id = {
        example["id"]: example
        for split_name in ("train", "validation")
        for example in dataset[split_name]
    }

    for split_name in ("heldout_200", "heldout_1k", "heldout_5k", "dev"):
        split_ids = splits[split_name]

        questions_path = os.path.join(args.data_dir, f"questions_{split_name}.jsonl")
        with open(questions_path, "w", encoding="utf-8") as questions_file:
            for question_id in split_ids:
                question_record = {"id": question_id, "question": examples_by_id[question_id]["question"]}
                questions_file.write(json.dumps(question_record, ensure_ascii=False) + "\n")

        gold_records = []
        for question_id in split_ids:
            example = examples_by_id[question_id]
            gold_records.append({
                "_id": example["id"],
                "question": example["question"],
                "answer": example["answer"],
                "type": example["type"],
                "level": example["level"],
                "supporting_facts": [
                    [fact_title, int(sentence_index)]
                    for fact_title, sentence_index in zip(
                        example["supporting_facts"]["title"],
                        example["supporting_facts"]["sent_id"],
                    )
                ],
                "context": [
                    [context_title, list(context_sentences)]
                    for context_title, context_sentences in zip(
                        example["context"]["title"],
                        example["context"]["sentences"],
                    )
                ],
            })

        gold_path = os.path.join(args.data_dir, f"gold_{split_name}.json")
        with open(gold_path, "w", encoding="utf-8") as gold_file:
            json.dump(gold_records, gold_file, ensure_ascii=False)

    split_counts = {}
    for split_name, split_ids in splits.items():
        bridge_count = sum(1 for question_id in split_ids if examples_by_id[question_id]["type"] == "bridge")
        comparison_count = sum(1 for question_id in split_ids if examples_by_id[question_id]["type"] == "comparison")

        split_counts[split_name] = {
            "total": len(split_ids),
            "bridge": bridge_count,
            "comparison": comparison_count,
        }

    corpus_statistics = {
        "corpus": {
            "raw_count": total_paragraphs_seen,
            "empty_skipped": empty_paragraphs_skipped,
            "unique_count": len(corpus_by_id),
            "unique_titles": len(unique_titles),
            "total_words": total_words,
            "avg_words": average_words,
        },

        "gold_coverage": {
            "checked": gold_paragraphs_checked,
            "empty_skipped": gold_empty_skipped,
            "missing": gold_paragraphs_missing,
        },

        "train_total": len(dataset["train"]),
        "train_hard": {
            "total": total_hard_bridge + total_hard_comparison,
            "bridge": total_hard_bridge,
            "comparison": total_hard_comparison,
        },
        "splits": split_counts,
    }

    stats_path = os.path.join(args.data_dir, "corpus_stats.json")

    with open(stats_path, "w", encoding="utf-8") as stats_file:
        stats_file.write(json.dumps(corpus_statistics, indent=4, ensure_ascii=False) + "\n")
    print(f"Saved to {stats_path}")


if __name__ == "__main__":
    main()
