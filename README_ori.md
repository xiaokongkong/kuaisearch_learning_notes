# KuaiSearch
手把手教你拉取数据集，复现 kuaisearch 的代码

**KuaiSearch** is a large-scale e-commerce search dataset and full-stack benchmark system built from real user search interactions on the [Kuaishou](https://www.kuaishou.com) platform. It covers the three core stages of modern industrial search pipelines: **Recall**, **Relevance**, and **Ranking**. Each stage provides multiple algorithmic baselines, allowing researchers to systematically evaluate and compare methods

## ! All the codes and datasets are now public !

> 📄 **Paper**: [KuaiSearch: A Large-Scale E-Commerce Search Dataset for Recall, Ranking, and Relevance](https://arxiv.org/abs/2602.11518)
> Yupeng Li\*, Ben Chen\*, Mingyue Cheng, Zhiding Liu, Xuxin Zhang, Chenyi Lei, Wenwu Ou
>
> 🤗 **Dataset**: [huggingface.co/datasets/benchen4395/KuaiSearch](https://huggingface.co/datasets/benchen4395/KuaiSearch)

---

## Table of Contents

- [Overview](#overview)
- [Dataset Statistics](#dataset-statistics)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Usage](#usage)
  - [Recall](#recall)
  - [Relevance](#relevance)
  - [Ranking](#ranking)
- [Supported Models](#supported-models)
- [Benchmark Results](#benchmark-results)
- [Notes](#notes)
- [Citation](#citation)
- [References](#references)

---

## Overview

KuaiSearch provides a large-scale e-commerce search dataset together with a complete benchmark system covering three modular, independently trainable stages:

| Stage | Description | Methods |
|---|---|---|
| 🔍 **Recall** | Retrieve candidate documents from a large corpus | BM25, DPR (Dense Retrieval), Generative Retrieval (GR) |
| ✅ **Relevance** | Score query–document semantic relevance | Cross-Encoder, Bi-Encoder Embedding, GR |
| 📊 **Ranking** | Learn-to-rank candidates with user features | DNN, Wide&Deep, DCNv1, DCNv2, DIN |

KuaiSearch is, to the best of our knowledge, **the largest e-commerce search dataset currently available**, built upon real user search interactions from the Kuaishou platform. It retains authentic user queries and natural-language product texts, covers cold-start users and long-tail products, and spans all three key stages of the search pipeline.

---

## Dataset Statistics

### Scale Comparison with Existing Datasets

| Dataset | # Users | # Items | # Queries | Text Form |
|---|---|---|---|---|
| Amazon | 192,403 | 63,001 | 3,221 | text (heuristic queries) |
| JDsearch | 173,831 | 12,872,736 | 171,728 | anonymized |
| **KuaiSearch-Lite** | **102,086** | **6,634,118** | **555,553** | **text** |
| **KuaiSearch** | **331,930** | **18,605,582** | **2,574,949** | **text** |

### Data Schema

| Table | Size | Key Fields |
|---|---|---|
| **User** | 331,930 | `user_id`, `gender`, `age`, `location` |
| **Item** | 18,605,582 | `item_id`, `title`, `brand`, `seller`, `category L1/L2/L3` |
| **Recall** | 2,574,949 | `user_id`, `session_id`, `query`, `impressed_item_ids`, `clicked_item_ids`, `purchased_item_ids` |
| **Ranking** | 81,401,477 | `user_id`, user stats, `session_id`, `query`, `search_entrance`, recent clicked/purchased items, target item features, `is_clicked`, `is_purchased` |
| **Relevance** | 46,422 | `query`, `title`, `brand_name`, `seller_name`, `attribute`, `score` (0–3) |

> **KuaiSearch-Lite** is a lightweight subset designed for rapid model validation and ablation studies. All experiments in the paper are conducted on KuaiSearch-Lite.

---



## Installation

### Requirements

- Python 3.8+
- CUDA 11.7+

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Model Download Provider Switch

For training/inference scripts that auto-download base models, you can set download priority:

```bash
# Use ModelScope first (default)
export MODEL_DOWNLOAD_PRIORITY=modelscope

# Use HuggingFace first
export MODEL_DOWNLOAD_PRIORITY=huggingface
```


---

## Data Preparation

### Download the Dataset

The dataset is publicly available on HuggingFace:

```bash
# Install HuggingFace Hub CLI (if not already installed)
pip install huggingface_hub

# Download KuaiSearch dataset
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='benchen4395/KuaiSearch',
    repo_type='dataset',
    local_dir='./data'
)
"
```

Or manually download from: **https://huggingface.co/datasets/benchen4395/KuaiSearch**

---

## Usage

> ⚠️ All commands must be run from the `KuaiSearch/` project root.
> 模型下载后的存放路径是 `KuaiSearch/model/`

xxx/KuaiSearch/model# tree -L 1
.
|-- Llama-3.2-3B
|-- XLM-RoBERTa-Base
|-- bert-base-chinese
|-- google # 里面存的是 mt5-base (ori)
|-- google-bert  # 里面存的是 bert-base-chinese (ori)
|-- meta-llama  # 里面存的是 Llama-3.2-3B (ori)
|-- mt5-base  # 这是用数据训练后的 mt5-base

> 在`KuaiSearch/`目录下新建 `logs` 目录，用于存放实验日志。
---

### Recall

#### Step 1: Data Preprocessing

```bash
nohup bash scripts/recall_data_process.sh > logs/recall_data_process.txt 2>&1 &
```

#### Method 1: BM25

```bash
nohup bash scripts/recall_bm25_eval.sh > logs/recall_bm25.txt 2>&1 &
```
#### Method 2: DocT5Query

```bash
nohup bash scripts/recall_doc2query.sh > logs/recall_doc2query.txt 2>&1 &
nohup bash scripts/recall_docT5query_eval.sh > logs/recall_docT5query.txt 2>&1 &
```

#### Method 3: Dense Retrieval (DPR)

```bash
nohup bash scripts/recall_dpr.sh > logs/recall_dpr.txt 2>&1 &
```

#### Method 4: Generative Retrieval (GR)

```bash
nohup bash scripts/recall_gr.sh > logs/recall_gr.txt 2>&1 &
```

---

### Relevance

#### Step 1: Data Preprocessing

```bash
nohup bash scripts/relevance_data_process.sh > logs/relevance_data_process.txt 2>&1 &
```

#### Method 1: Cross-Encoder

```bash
nohup bash scripts/relevance_crossencoder.sh > logs/relevance_crossencoder.txt 2>&1 &
```

#### Method 2: Bi-Encoder (Embedding)

```bash
# download model
modelscope download --model AI-ModelScope/xlm-roberta-base --local_dir ./model/XLM-roberta-base
nohup bash scripts/relevance_embedding.sh > logs/relevance_embedding.txt 2>&1 &
```

#### Method 3: Generative Relevance (GR)

```bash
# download model
modelscope download --model LLM-Research/Llama-3.2-3B-Instruct --local_dir ./model/meta-llama/Llama-3.2-3B
nohup bash scripts/relevance_gr.sh > logs/relevance_gr.txt 2>&1 &
```

---

### Ranking

#### Step 1: Data Preprocessing

```bash
nohup bash scripts/ranking_data_process.sh > logs/ranking_data_process.txt 2>&1 &
```

#### Step 2: Train

```bash
# Default model: DCNv1
nohup bash scripts/ranking_train.sh > logs/ranking_train.txt 2>&1 &
```

---

## Citation

If you use KuaiSearch in your research, please cite our paper:

```bibtex
@article{li2026kuaisearch,
  title     = {KuaiSearch: A Large-Scale E-Commerce Search Dataset for Recall, Ranking, and Relevance},
  author    = {Yupeng Li and Ben Chen and Mingyue Cheng and Zhiding Liu and Xuxin Zhang and Chenyi Lei and Wenwu Ou},
  journal   = {arXiv preprint arXiv:2602.11518},
  year      = {2026},
  url       = {https://arxiv.org/abs/2602.11518}
}
```

---
