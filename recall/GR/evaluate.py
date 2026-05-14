"""Standalone evaluation for the trained Generative Retrieval model.

Loads a saved DSI checkpoint (e.g. `DSI/best_model`), constrains decoding with
the same Trie built from item codes, generates 50 beams per query, and reports
both **code-level** metrics (legacy, kept for backwards-comparison with the
original baseline) and **item-level** metrics (Recall@K / Hits@K / MRR@K),
which are the numbers that can be directly compared against BM25 / DPR /
DocT5Query.

Usage:
    python recall/GR/evaluate.py \\
        --model_dir DSI/best_model \\
        --test_file recall/data/query_item_code_test.json \\
        --code_file recall/data/embeddings/item_code.pt \\
        --code2itemids_file recall/data/code2itemids.json \\
        --batch_size 32 \\
        --output DSI/best_model/test_metrics_item.json
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")

import argparse
import json
import numpy as np
import torch
from tqdm import tqdm
from transformers import T5Tokenizer, MT5ForConditionalGeneration

from recall.GR.dataset import IndexingTrainDataset, QueryEvalCollator
from recall.GR.train import (
    Trie,
    TrieConstraintLogitsProcessor,
    evaluate,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="DSI/best_model",
                        help="Directory with the trained MT5 checkpoint + tokenizer.")
    parser.add_argument("--corpus_file", type=str, default="recall/data/item_text_codes.json")
    parser.add_argument("--test_file", type=str, default="recall/data/query_item_code_test.json")
    parser.add_argument("--code_file", type=str, default="recall/data/embeddings/item_code.pt")
    parser.add_argument("--code2itemids_file", type=str, default="recall/data/code2itemids.json")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=32)
    parser.add_argument("--output", type=str, default=None,
                        help="Optional JSON path to dump the metrics dict.")
    args = parser.parse_args()

    print(f"[evaluate] Loading tokenizer + model from {args.model_dir}")
    tokenizer = T5Tokenizer.from_pretrained(args.model_dir, local_files_only=True, legacy=True)
    model = MT5ForConditionalGeneration.from_pretrained(args.model_dir, local_files_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print(f"[evaluate] Building trie from {args.code_file}")
    codes = torch.load(args.code_file, map_location="cpu")
    if isinstance(codes, torch.Tensor):
        codes = codes.cpu().numpy()
    else:
        codes = np.array(codes)
    codes_str_set = set(" ".join(str(j) for j in row) for row in codes)

    trie = Trie()
    for s in tqdm(codes_str_set, desc="[Trie] insert codes"):
        token_ids = tokenizer.encode(s, add_special_tokens=False)
        trie.insert(token_ids)
    trie_processor = [TrieConstraintLogitsProcessor(trie, tokenizer)]

    print(f"[evaluate] Loading test dataset from {args.test_file}")
    test_dataset = IndexingTrainDataset(
        path=args.test_file,
        corpus_path=args.corpus_file,
        max_length=args.max_length,
        tokenizer=tokenizer,
        flag="test",
    )

    metrics = evaluate(
        model=model,
        tokenizer=tokenizer,
        test_dataset=test_dataset,
        logits_processor=trie_processor,
        test_batch_size=args.batch_size,
        code2itemids_path=args.code2itemids_file,
    )

    print("\n=== Final Test Metrics ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:30s} = {v:.6f}")
        else:
            print(f"  {k:30s} = {v}")

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"[evaluate] Metrics written to {args.output}")


if __name__ == "__main__":
    main()
