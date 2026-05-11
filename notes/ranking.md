# Ranking

## Step 1: Data Preprocessing

### ranking/data/process.py

输入：

```py
DATA_DIR = "data"
SAMPLES_FILE = "data/rank.jsonl"          # 全量样本（含 session_id、query）
CORPUS_FILE  = "data/corpus.jsonl"        # 商品库（含 item_id、item_title）

MODEL_NAME = "BAAI/bge-small-zh-v1.5"     # 编码模型（512 维）
BATCH_SIZE = 1024
MAX_LEN    = 32
```

输出：

```py
QUERY_EMB_NPY   = "./ranking/data/query_emb.npy"         # [Nq, 512] float16
SESSION_ID2IDX  = "./ranking/data/session_id2idx.json"   # {session_id(str): idx}

ITEM_EMB_NPY    = "./ranking/data/item_title_emb.npy"    # [Ni, 512] float16
ITEM_ID2IDX     = "./ranking/data/item_id2idx.json"      # {item_id(int→str): idx}
```

逻辑：

```py
1. 加载模型 BAAI/bge-small-zh-v1.5（失败时走 ensure_model_downloaded 的 ModelScope fallback）

2. collect_session_queries()：
   遍历 data/rank.jsonl 的每一行
     取 session_id, query
     同一个 session 只保留第一次出现的 query（session2query[sid] = q）
   返回 session2query

3. collect_items()：
   遍历 data/corpus.jsonl 的每一行
     取 item_id, item_title
   返回 [(item_id, item_title)]

4. encode_and_save(texts, ids, ...)：
   按 BATCH_SIZE=1024 分批
     tokenizer + model 前向
     取 last_hidden_state[:, 0, :] 作为 CLS 向量（512 维）
     id2idx[原始id] = idx（向量在矩阵中的行号）
   拼成 [N, 512] 的 float16 矩阵存 .npy，id2idx 存 .json
```

关键点：

- 用 `float16` 存 embedding，item 侧约 6.6M × 512 × 2B ≈ **6.6 GB**（`float32` 会翻倍）。
- `SESSION_ID2IDX` 的 key 按 JSON 规范必然是字符串，加载端要记得 `str(session_id)` 再查。
- `ITEM_ID2IDX` 的 key 本来是 int，经过 JSON 存盘又变字符串，`ranking/datasets.py` 里显式 `{int(k): v for k, v in ...}` 转回来。

日志示例（`logs/ranking_data_process.txt`）：

```
[INFO] Loading model BAAI/bge-small-zh-v1.5 on cuda ...
[INFO] Found 161740 unique sessions
Encoding Queries: 100%|██████████| 158/158 [...]
[INFO] Successfully saved query_emb.npy, shape=(161740, 512)
[INFO] Successfully saved session_id2idx.json with 161740 entries

[INFO] Found 6634118 items
Encoding Items: 100%|██████████| 6479/6479 [...]
[INFO] Successfully saved item_title_emb.npy, shape=(6634118, 512)
[INFO] Successfully saved item_id2idx.json with 6634118 entries
```

---

## Step 2: 训练数据装配 `ranking/datasets.py`

`TrainingDataProcessor` 负责把 3 份 jsonl + 2 份 .npy + 2 份 .json 拼成 DataLoader。

输入文件（全部在 `data/` 或 `./ranking/data/`）：

```
data/rank.jsonl                         # 样本（含 user_id, session_id, target_item_id, is_clicked, is_purchased, split, recently_clicked_item_ids）
data/users.jsonl                        # 用户画像（gender, age）
data/corpus.jsonl                       # 商品库（item_id, category_level1/2/3_id）

./ranking/data/query_emb.npy            # [Nq, 512]
./ranking/data/item_title_emb.npy       # [Ni, 512]
./ranking/data/session_id2idx.json
./ranking/data/item_id2idx.json
```

逻辑：

```py
1. _load_embeddings()
   - np.load(..., mmap_mode="r") 只读内存映射，避免把 6.6GB 整体读进 RAM
   - item_id2idx 的 key 转回 int
   - session_id2idx 的 key 保留 str

2. _load_data()
   - users.jsonl → self.user_features = {uid: obj}
   - corpus.jsonl → self.item_corpus   = {iid: obj}
   - rank.jsonl 按行遍历：
       split_type = obj.get("split", "train")
       if split_type == "test":  raw_test_samples.append(obj)
       else:                      raw_all_train.append(obj)
     JSON decode 失败或缺字段的行 try/except 跳过并打印 warning。
   - 把 raw_all_train 按 seed=42 打乱，前 10% 作为 valid，其余为 train
   - test 严格按 split == "test" 判定，没有就是 0 条

3. get_user_sparse_features(uid)
   - gender_map: {'M':0, 'F':1}, 未知 = 2（词表大小 3）
   - age_map:    {'0-11':0, '12-17':1, '18-23':2, '24-30':3, '31-40':4, '41-49':5, '50+':6}, 未知 = 9（词表大小 10）
   - user_id 直接作为 embedding 索引（词表大小 102086+1）

4. get_item_sparse_features(iid)
   - category_level1/2/3_id 和 item_id 四个离散特征
   - 商品不在 corpus 时所有字段 fallback 到 0

5. get_user_history(sample)
   - 取 sample['recently_clicked_item_ids'][-max_history_len:]（max_history_len=20）
   - 同时查 corpus 得到每个历史商品的 cat1/2/3
   - 左 padding 到 20
   - 返回 (hist_item, hist_cat1, hist_cat2, hist_cat3)，都是 [20] 的 long tensor

6. collate_fn(batch)
   - query_emb: session_id → session_id2idx → query_emb[idx]，[B, 512]
   - user_features: {gender, age, user_id, recent_clicked_items/cat1/2/3}
   - item_features: {category_level1/2/3_id, item_id, title_emb}
     title_emb 来自 item_title_emb[item_id2idx[iid]]，[B, 512]
   - label = 1 if (is_clicked == 1 or is_purchased == 1) else 0
```

Label 定义特别注意：**clicked 或 purchased 都算正样本**，和论文里"点击=正"一致。

---

## Step 3: 模型 `ranking/models.py`

支持 5 种模型，都走同一个输入约定（query_emb + user 稀疏 + 历史序列 + item 稀疏 + item title_emb）：

```py
--model  DCNv1 | DCNv2 | DNN | WideDeep | DIN
```

### 特征总维度

| 模块             | 维度                                                         |
| ---------------- | ------------------------------------------------------------ |
| query_emb        | 512                                                          |
| user_sparse      | 8 + 16 + 32 = 56（gender + age + user_id）                   |
| history_encoding | 32 + 16 + 32 + 64 = 144（item_id + cat1 + cat2 + cat3）      |
| item_sparse      | 32 + 16 + 32 + 64 = 144                                      |
| item_title_emb   | 512                                                          |
| **合计**         | **1368**                                                     |

### DCNv1 vs DCNv2

```py
# DCNv1: rank-1 cross
x_{l+1} = x0 * (w^T x_l) + b + x_l
# DCNv2: full-rank cross
x_{l+1} = x0 ⊙ (W x_l + b) + x_l    # W ∈ R^{d×d}
```

两者后面都接 BN，再和一个 DNN（2 层 MLP，hidden=256）并联，最后 cat 起来过一个 Linear 出 logit。

### DIN

额外多一个 `LocalActivationUnit`：把目标 item 和历史序列每个 item 做 `[e_j, v_A, e_j - v_A, e_j * v_A]` 四路拼接，过 MLP 得到每步的权重 w_j，用 `sum(hist * w)`（不除 denom，原论文风格）做 pooling，得到和 target 相关的历史表征。

### WideDeep

- **Wide**：对每个稀疏特征（user/item 的 id / gender / age / category_level*）都建一个 `Embedding(vocab, 1)` 充当线性权重 `w`，把所有稀疏特征查到的 1 维 logit 直接 **加起来 + bias**。
- **Deep**：和 DNN 分支一样，稀疏特征 + query + item_title 拼成 1368 维，过 2 层 MLP。
- **输出**：`final = wide_logits + deep_logits`。

这份实现里 Wide 侧只是做"单特征线性记忆"，没有做人工交叉特征（cross product），所以主要靠 Deep 侧的能力。

### 所有模型共享的损失

```py
def get_loss(self, query_features, user_features, item_features, labels):
    predictions = self(query_features, user_features, item_features)
    return nn.BCEWithLogitsLoss()(predictions, labels)
```

点击率预估标配，单一二分类 BCE。

---

## Step 4: 训练 `ranking/trainer.py`

`DCNAccelerateTrainer` 基于 HuggingFace Accelerate 封装：

- 单卡 / 多卡 / fp16 / bf16 / fp32 都能跑，`accelerator.prepare(model, optimizer, train_loader, valid_loader, test_loader)` 一把搞定。
- `evaluate_test()` 里用 `accelerator.gather_for_metrics(probs)` 做多卡 AUC 聚合。
- **Early stopping**：以 `valid_loss` 为指标，`patience=2`；每次 loss 下降都重新保存 `best_model.pt`。
- **ReduceLROnPlateau** 同样用 `valid_loss` 驱动（mode="min", factor=0.5, patience=2）。
- Optimizer：`Adam(lr=1e-3, weight_decay=1e-5)`；梯度裁剪 `max_grad_norm=5.0`。
- Checkpoint 内容：`{model_state_dict, optimizer_state_dict, best_valid_loss, best_valid_auc}`，`weights_only=False` 加载（因为有 optimizer state）。

训练主流程（`ranking/main.py`）：

```py
1. data_proc = TrainingDataProcessor(data_dir=args.data_dir, batch_size=args.batch_size, max_history_len=20, valid_ratio=0.1, seed=42)
2. train/valid/test dataloader
3. model = DCNModel(version='v1', num_cross_layers=3, hidden_size=256, dropout_rate=0.3, user_id_embedding_dim=32)
4. trainer = DCNAccelerateTrainer(mixed_precision='bf16', ...)
5. trainer.train()                # early stopping 会自动保存 best_model.pt
6. trainer.load_checkpoint()      # 重新加载 best
7. test_loss, test_auc = trainer.evaluate_test()
8. 如果 test_loader 为 None 或 test_loss is None，打印 [TEST RESULT] skipped (no test set)
```

> 注意第 8 步是本次仓库相对 baseline 的改动——原来在 test_loader 为空时直接 `f"{None:.6f}"` 会抛 `TypeError: unsupported format string passed to NoneType.__format__`。

---

## 实验记录

本次只跑了 **DCNv1**，其他模型（DCNv2 / DNN / WideDeep / DIN）只搭了代码没训。

### 数据加载

```
[INFO] item_emb:  shape=(6634118, 512)
[INFO] query_emb: shape=(161740, 512)
[INFO] Loaded users   = 102086
[INFO] Loaded items   = 6634118
[INFO] All-train candidates (split='train') = 7439261
[INFO] Test samples   (split='test') = 0
[INFO] Final Train samples = 6695335
[INFO] Final Valid samples = 743926 (10%)
[INFO] Final Test  samples = 0
```

**⚠️ 测试集为空**：KuaiSearch 公开数据里 `rank.jsonl` 所有行的 `split` 字段都是 `"train"`，没有 `"test"`。`ranking/datasets.py` 又是严格按 `split == "test"` 挑样本的，所以 `Test samples = 0`。训练过程里每个 epoch 都会看到：

```
[WARN] No test_loader provided, skip test evaluation.
```

结果就是：**没有测试集 LogLoss / AUC 可报**。想要测试集指标只能自己改 `ranking/datasets.py`，再从 `raw_all_train` 里按比例切一部分出来作为 test。

### 训练超参

```bash
accelerate launch ranking/main.py \
  --model DCNv1 \
  --data_dir data \
  --batch_size 20000 \
  --num_epochs 20
```

- 单卡 `CUDA_VISIBLE_DEVICES=0`，bf16，Adam lr=1e-3 weight_decay=1e-5。
- 每 epoch 335 个 iter，单 epoch 训练时间约 **7–8 分钟**。
- `early_stop_patience=2`，实际 epoch 14 触发提前停止。

### 训练曲线（DCNv1）

| epoch | train loss | valid loss | valid AUC |
| ----- | ---------- | ---------- | --------- |
| 1     | 0.1623     | 0.1461     | 0.6106    |
| 2     | 0.1467     | 0.1452     | 0.6255    |
| 3     | 0.1456     | 0.1451     | 0.6369    |
| 4     | 0.1446     | 0.1439     | 0.6475    |
| 5     | 0.1438     | 0.1435     | 0.6479    |
| 6     | 0.1432     | 0.1434     | 0.6533    |
| 7     | 0.1426     | 0.1424     | 0.6613    |
| 8     | 0.1416     | 0.1422     | 0.6710    |
| 9     | 0.1399     | 0.1406     | 0.6896    |
| 10    | 0.1379     | 0.1390     | 0.7023    |
| 11    | 0.1363     | 0.1385     | 0.7079    |
| **12**| **0.1346** | **0.1384** | **0.7104** ← best |
| 13    | 0.1289     | 0.1403     | 0.7044    |
| 14    | 0.1085     | 0.1526     | 0.6704    |

- best checkpoint 在 epoch 12：`valid_loss = 0.138382`，`valid_auc = 0.710396`，保存到 `./checkpoints_widedeep/best_model.pt`。
- epoch 13 开始 train loss 继续降但 valid loss 反弹（0.1384 → 0.1403 → 0.1526），典型的过拟合，early stopping 及时触发。
- 最大的 AUC 提升集中在 epoch 8–11（从 0.67 → 0.71），中后期由 Embedding 层的 user_id / item_id 记忆效应拉起来。

### 指标汇总

| 模型      | Best Valid Loss | Best Valid AUC | Test LogLoss | Test AUC  |
| --------- | --------------- | -------------- | ------------ | --------- |
| DCNv1     | 0.138382        | **0.710396**   | —（无测试集）| —         |
| DCNv2     | 未跑            | 未跑           | —            | —         |
| DNN       | 未跑            | 未跑           | —            | —         |
| WideDeep  | 未跑            | 未跑           | —            | —         |
| DIN       | 未跑            | 未跑           | —            | —         |

---

## 踩坑记录

### 1. `rank.jsonl` 最后一行损坏

```
[WARN] JSON parse error at data/rank.jsonl line 7439262: Unterminated string starting at: line 1 column 67. Skipped.
```

`_load_data` 已经加了 try/except 跳过，7439261 条合法样本，不影响训练。

### 2. 测试集缺失导致 `TypeError`

```
Traceback (most recent call last):
  File "ranking/main.py", line 121, in main
    f"[TEST RESULT] LogLoss={test_loss:.6f}, AUC={test_auc:.6f}"
TypeError: unsupported format string passed to NoneType.__format__
```

根因：test_loader 为空时 `trainer.evaluate_test()` 返回 `(None, None)`，后面的 f-string 直接在 None 上格式化 `.6f` 就炸了。

修复：`ranking/main.py` 里加 None 守护，改成：

```py
if test_loss is None or test_auc is None:
    trainer.accelerator.print("[TEST RESULT] skipped (no test set)")
else:
    trainer.accelerator.print(f"[TEST RESULT] LogLoss={test_loss:.6f}, AUC={test_auc:.6f}")
```

训练正常结束，但测试指标不可得。

### 3. item_id embedding 表巨大

```py
'item_id': (6634118+1, 32),   # ≈ 6.6M × 32 × 4B ≈ 810 MB
'user_id': (102086+1, 32),    # ≈ 12 MB
```

单卡 bf16 下 item_id Embedding 自己就差不多 400MB（bf16 存，fp32 计算时翻倍），要留足显存。实际训练 batch_size=20000 在一张 24GB 卡上还算宽裕，往大拉要小心。

### 4. `torch.load(..., weights_only=False)` 必需

```py
ckpt = torch.load(path, map_location=..., weights_only=False)
```

因为 checkpoint 里不光有 `model_state_dict`，还有 `optimizer_state_dict`，属于非 tensor 结构；新版 PyTorch 默认 `weights_only=True` 会加载失败。
