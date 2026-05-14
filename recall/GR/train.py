import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os

os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_MODE", "disabled")

from transformers import LogitsProcessor
from dataset import IndexingTrainDataset, IndexingCollator, QueryEvalCollator
from transformers import MT5Tokenizer, T5Tokenizer, MT5ForConditionalGeneration, TrainingArguments, TrainerCallback, MT5Config
from transformers import AutoTokenizer, AutoModelForCausalLM, EarlyStoppingCallback
from trainer import IndexingTrainer
import numpy as np
import pandas as pd
import torch
import argparse
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.distributed as dist
import logging
import time
import gc
import json
import pickle
from common.model_resolver import ensure_model_downloaded
logging.getLogger("transformers").setLevel(logging.INFO)
logging.getLogger("datasets").setLevel(logging.INFO)
class RestrictTokenLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_token_ids):
        self.allowed_token_ids = set(allowed_token_ids)

    def __call__(self, input_ids, scores):
        # scores: [batch_size, vocab_size]
        mask = torch.full_like(scores, float('-inf'))
        allowed = torch.tensor(
            list(self.allowed_token_ids), device=scores.device)
        mask[:, allowed] = 0
        return scores + mask
    
class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end = False

class Trie:
    def __init__(self):
        self.root = TrieNode()
    def insert(self, token_ids):
        node = self.root
        for tid in token_ids:
            if tid not in node.children:
                node.children[tid] = TrieNode()
            node = node.children[tid]
        node.is_end = True
        node.children[1] = TrieNode()
    def get_next_tokens(self, prefix_ids):
        node = self.root

        if len(prefix_ids) == 0:
            return list(node.children.keys())
        for tid in prefix_ids:
            if tid not in node.children:
                return [] 
            node = node.children[tid]
        return list(node.children.keys())
    
class TrieConstraintLogitsProcessor(LogitsProcessor):
    def __init__(self, trie, tokenizer):
        self.trie = trie
        self.tokenizer = tokenizer

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        batch_size, vocab_size = scores.shape
        for i in range(batch_size):
            prefix = input_ids[i].cpu().numpy()
            index = np.where(prefix == 0)[0][-1]
            allowed_tokens = self.trie.get_next_tokens(prefix[index+1:])
            if len(allowed_tokens) == 0:
                scores[i, :] = -float("inf")
            else:
                mask = torch.full_like(scores[i], -float("inf"))
                mask[allowed_tokens] = scores[i, allowed_tokens]
                scores[i] = mask
        return scores



def _load_code2itemids(path):
    """Load reverse lookup table written by recall/data/process4gr.py.

    Returns a dict with two views:
      - "full":    "c0 c1 c2 dup" -> [item_id, ...]
      - "prefix3": "c0 c1 c2"     -> [item_id, ...]   (dup stripped, unions all dup buckets)
    """
    if not os.path.isfile(path):
        print(f"[evaluate] code2itemids file not found at {path}; "
              f"item-level metrics will be skipped (only code-level metrics reported).")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _codes_to_itemids(rank_codes, code2itemids):
    """Map an ordered list of generated code strings to an ordered list of item_ids.

    The KuaiSearch code is "c0 c1 c2 dup". We try the full code first; if the
    generated beam happens to land on a (c0,c1,c2) bucket whose `dup` was not
    learned exactly, fall back to the 3-prefix bucket so we don't lose the hit.
    Order is preserved; duplicate item_ids that resolve from later beams are
    dropped (rank-stable de-dup).
    """
    full_map = code2itemids.get("full", {})
    prefix_map = code2itemids.get("prefix3", {})
    out = []
    seen = set()
    for code in rank_codes:
        ids = full_map.get(code)
        if not ids:
            tokens = code.strip().split()
            if len(tokens) >= 3:
                ids = prefix_map.get(" ".join(tokens[:3]))
        if not ids:
            continue
        for iid in ids:
            if iid in seen:
                continue
            seen.add(iid)
            out.append(iid)
    return out


def evaluate(model, tokenizer, test_dataset, logits_processor, test_batch_size,
             code2itemids_path="recall/data/code2itemids.json"):
    model.eval()
    dataloader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        collate_fn=QueryEvalCollator(
            tokenizer=tokenizer,
            padding='longest',
        ),
        shuffle=False,
        drop_last=False,
        num_workers=1,
    )

    K_LIST = [10, 20, 50]

    # Code-level (legacy) metrics — kept for backwards comparison
    hits_at_k = {k: 0 for k in K_LIST}
    recall_at_k_sum = {k: 0.0 for k in K_LIST}

    # Item-level metrics — the comparable numbers for BM25 / DPR
    code2itemids = _load_code2itemids(code2itemids_path)
    item_hits_at_k = {k: 0 for k in K_LIST}
    item_recall_at_k_sum = {k: 0.0 for k in K_LIST}
    item_mrr_at_k_sum = {k: 0.0 for k in K_LIST}
    n_item_eval = 0
    n_item_no_gt = 0

    # The collator passes the raw `output` field through as `labels`. With the
    # updated test JSON each entry is a dict {output: [code_str,...], item_ids: [...]}
    # but legacy JSONs only carry the list of code strings — handle both.
    test_records = getattr(test_dataset, "data", None)

    for batch_idx, batch in enumerate(tqdm(dataloader, desc='Evaluating test queries')):
        inputs, labels = batch
        with torch.no_grad():
            batch_beams = model.generate(
                inputs['input_ids'].to(model.device),
                max_new_tokens=30,
                num_beams=50,
                logits_processor=logits_processor,
                num_return_sequences=50,
                do_sample=False,
                early_stopping=True,
            )

            batch_beams = batch_beams.reshape(inputs['input_ids'].shape[0], -1, batch_beams.shape[-1])

        for in_batch_idx, (beams, label) in enumerate(zip(batch_beams, labels)):
            # ----- code-level (legacy) -----
            if isinstance(label, dict):
                rel_codes = [str(x) for x in label.get("output", [])]
                gt_item_ids = [str(x) for x in label.get("item_ids", [])]
            else:
                rel_codes = [str(x) for x in label]
                gt_item_ids = []

            rel_set = set(rel_codes)
            num_rel = len(rel_set)

            rank_list = tokenizer.batch_decode(
                beams,
                skip_special_tokens=True,
            )
            list_len = len(rank_list)

            if num_rel > 0:
                hit_positions = [i for i, pred in enumerate(rank_list) if pred in rel_set]
                if len(hit_positions) > 0:
                    first_hit = min(hit_positions)
                    for K in K_LIST:
                        if first_hit < min(K, list_len):
                            hits_at_k[K] += 1
                for K in K_LIST:
                    effective_k = min(K, list_len)
                    topk = rank_list[:effective_k]
                    rel_in_topk = sum(1 for x in topk if x in rel_set)
                    recall_at_k_sum[K] += rel_in_topk / num_rel

            # ----- item-level (code -> item_id reverse lookup) -----
            if code2itemids is None:
                continue

            # Recover ground-truth item_ids: prefer the explicit `item_ids` field;
            # otherwise reconstruct from the test record list aligned by index.
            if not gt_item_ids and test_records is not None:
                global_idx = batch_idx * test_batch_size + in_batch_idx
                if 0 <= global_idx < len(test_records):
                    rec = test_records[global_idx]
                    if isinstance(rec, dict):
                        gt_item_ids = [str(x) for x in rec.get("item_ids", [])]

            if not gt_item_ids:
                n_item_no_gt += 1
                continue

            gt_set = set(gt_item_ids)
            num_gt = len(gt_set)
            n_item_eval += 1

            ranked_item_ids = _codes_to_itemids(rank_list, code2itemids)
            ranked_len = len(ranked_item_ids)

            # First hit position (for Hits@K and MRR@K)
            first_hit_item = None
            for i, iid in enumerate(ranked_item_ids):
                if iid in gt_set:
                    first_hit_item = i
                    break

            for K in K_LIST:
                effective_k = min(K, ranked_len)
                if first_hit_item is not None and first_hit_item < effective_k:
                    item_hits_at_k[K] += 1
                    item_mrr_at_k_sum[K] += 1.0 / (first_hit_item + 1)
                topk = ranked_item_ids[:effective_k]
                rel_in_topk = sum(1 for x in topk if x in gt_set)
                item_recall_at_k_sum[K] += rel_in_topk / num_gt

    total = len(test_dataset)
    metrics = {}
    for K in K_LIST:
        metrics[f"code_Hits@{K}"] = hits_at_k[K] / total if total else 0.0
        metrics[f"code_Recall@{K}"] = recall_at_k_sum[K] / total if total else 0.0

    if code2itemids is not None and n_item_eval > 0:
        for K in K_LIST:
            metrics[f"item_Hits@{K}"] = item_hits_at_k[K] / n_item_eval
            metrics[f"item_Recall@{K}"] = item_recall_at_k_sum[K] / n_item_eval
            metrics[f"item_MRR@{K}"] = item_mrr_at_k_sum[K] / n_item_eval
        metrics["item_eval_queries"] = n_item_eval
        metrics["item_skipped_no_gt"] = n_item_no_gt
    else:
        metrics["item_eval_skipped_reason"] = (
            "code2itemids missing" if code2itemids is None else "no ground-truth item_ids in test set"
        )

    print("Test metrics:", metrics)
    return metrics



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='DSI')
    parser.add_argument('--LTRGR_flag', type=int, default=0)
    parser.add_argument('--train_batch_size', type=int, default=128) 
    parser.add_argument('--eval_batch_size', type=int, default=128) 
    parser.add_argument('--test_batch_size', type=int,
                        default=32)  
    parser.add_argument('--corpus_file', type=str, default='recall/data/item_text_codes.json') 
    parser.add_argument('--train_file', type=str, default='recall/data/query_item_code_train.json') 
    parser.add_argument('--test_file', type=str,default='recall/data/query_item_code_test.json')  
    parser.add_argument('--code_file', type=str,default='recall/data/embeddings/item_code.pt')  
    parser.add_argument(
        '--download_priority',
        type=str,
        default='modelscope',
        choices=['modelscope', 'huggingface'],
        help="Model download provider priority.",
    )
    args = parser.parse_args()    


    model_name = "google/mt5-base" if not args.LTRGR_flag else f"DSI/best_model"

    model_name = ensure_model_downloaded(
        model_name,
        local_dir_use_symlinks=False,
        download_priority=args.download_priority,
    )

    tokenizer = T5Tokenizer.from_pretrained(model_name, local_files_only=True, legacy=True)

    def build_trie():
        print(f"[Trie] Build trie from codes: {args.code_file}")
        codes = torch.load(args.code_file, map_location="cpu")
        if isinstance(codes, torch.Tensor):
            codes = codes.cpu().numpy()
        else:
            codes = np.array(codes)
    
        codes_str_set = set(" ".join(str(j) for j in row) for row in codes)
    
        trie_local = Trie()
        for s in tqdm(codes_str_set, desc="[Trie] insert codes"):
            token_ids = tokenizer.encode(s, add_special_tokens=False)
            trie_local.insert(token_ids)
    
        return trie_local
    
    trie = build_trie()
    TrieProcessor = [TrieConstraintLogitsProcessor(trie, tokenizer)]

    output_dir = f"{args.model}/" if not args.LTRGR_flag else "LTRGR/"
    train_mode = 'gen' if not args.LTRGR_flag else 'rank'
    L = 32

    SPIECE_UNDERLINE = "▁"
    INT_TOKEN_IDS = []
    for token, id in tokenizer.get_vocab().items():
        if token[0] == SPIECE_UNDERLINE:
            if token[1:].isdigit():
                INT_TOKEN_IDS.append(id)
        if token == SPIECE_UNDERLINE:
            INT_TOKEN_IDS.append(id)
        elif token.isdigit():
            INT_TOKEN_IDS.append(id)
    INT_TOKEN_IDS.append(tokenizer.eos_token_id)

    def restrict_decode_vocab(batch_idx, prefix_beam):
        return INT_TOKEN_IDS
    

    model = MT5ForConditionalGeneration.from_pretrained(model_name, local_files_only=True)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    train_flag = 'train_DSI' if args.model == 'DSI' else 'train'
    train_dataset = IndexingTrainDataset(path=args.train_file,
                                         corpus_path=args.corpus_file,
                                         max_length=L,
                                         tokenizer=tokenizer,
                                         flag=train_flag)

    # This eval set is really not the 'eval' set but used to report if the model can memorise (index) all training data points.
    eval_dataset = IndexingTrainDataset(path=args.train_file,
                                        corpus_path=args.corpus_file,
                                        max_length=L,
                                        tokenizer=tokenizer,
                                        flag='eval')

    # This is the actual eval set.
    test_dataset = IndexingTrainDataset(path=args.test_file,
                                        corpus_path=args.corpus_file,
                                        max_length=L,
                                        tokenizer=tokenizer,
                                        flag='test')

    logits_processor = [RestrictTokenLogitsProcessor(
        INT_TOKEN_IDS)] 

    training_args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=0.0001,
        warmup_ratio=0.06,            
        lr_scheduler_type="cosine",
    
        # weight_decay=0.01,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        eval_strategy='epoch',
        save_strategy='epoch',
        num_train_epochs = 30 if not args.LTRGR_flag else 5 ,
        load_best_model_at_end=True,
        metric_for_best_model='loss',
        greater_is_better=False,
        dataloader_drop_last=False,  # necessary
        logging_steps=100,
        bf16=True,  # gives 0/nan loss at some point during training, seems this is a transformers bug.
        dataloader_num_workers=8,
        gradient_accumulation_steps=1,
        ddp_find_unused_parameters=False,
        report_to=[],
    )

    trainer = IndexingTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=IndexingCollator(
            tokenizer=tokenizer,
            padding='longest',
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        restrict_decode_vocab=restrict_decode_vocab,
        logits_processor=logits_processor,
        mode=train_mode,
    )
    trainer.train()

    if trainer.is_world_process_zero():

        best_model_dir = os.path.join(output_dir, "best_model")
        trainer.save_model(best_model_dir)
        tokenizer.save_pretrained(best_model_dir)
    
        test_metrics = evaluate(
            model=trainer.model,
            #model=model,
            tokenizer=tokenizer,
            test_dataset=test_dataset,
            logits_processor=TrieProcessor,
            test_batch_size=args.test_batch_size,
        )
    
        with open(os.path.join(best_model_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, ensure_ascii=False, indent=2)
        print("=== Best model info ===")
        print("best_metric:", trainer.state.best_metric)
        print("best_model_checkpoint:", trainer.state.best_model_checkpoint)
if __name__ == "__main__":
    main()
