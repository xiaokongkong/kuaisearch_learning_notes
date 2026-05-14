

# Recall

## Step 1: Data Preprocessing

### recall/data/process.py

输入：

```python
{"user_id": 1, "session_id": 1, "impressed_item_ids": [38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223, 224, 225], "clicked_item_ids": [58, 63, 76, 80, 85, 92, 99, 100, 121, 122, 128, 136, 143, 157, 163, 213], "purchased_item_ids": [], "time_index": 384565, "query": "广场舞服装女高档洋气", "split": "train"}
{"user_id": 2, "session_id": 2, "impressed_item_ids": [259, 260, 261, 262, 263, 264, 265, 266, 267, 268, 269, 270, 271, 272, 273, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284, 285, 286, 287, 288, 289, 290, 291, 292, 293, 294, 295, 296, 297, 298, 299, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309, 310, 311, 312, 313, 314, 315, 316, 317, 318, 319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 335, 336, 337, 338, 339, 340, 341, 342, 343, 344, 345, 346, 347, 348, 349, 350, 351, 352, 353, 354, 355, 356, 357, 358, 359, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369, 370, 371, 372, 373, 374, 375, 376, 377, 378, 379, 380, 381, 382, 383, 384, 385, 386, 387, 388, 389, 390, 391, 392, 393, 394, 395, 396, 397, 398, 399, 400, 401], "clicked_item_ids": [259, 277, 297, 318, 323, 325, 326, 330], "purchased_item_ids": [], "time_index": 279492, "query": "雅鹿正品官方旗舰店运动鞋", "split": "train"}

```

逻辑：

session_id当作q_id，如果商品点击或购买，召回的分数就是1。这里只保留了召回分数为1的所有数据

输出：

```py
""" 1       广场舞服装女高档洋气"""
- train_queries: {session_id: query_text}  
"""qrels的格式是 qid \t Q0 \t docid \t rel， Q0为占位符，不加的话评估代码会报错 
1       Q0      128     1
1       Q0      99      1
1       Q0      100     1
"""
- train_qrels: {session_id: {item_id: relevance_score}}  
# test同上
- test_queries: {session_id: query_text}
- test_qrels: {session_id: {item_id: relevance_score}}
```





### recall/data/build_dpr.py

输入：

```py
""" 1       广场舞服装女高档洋气"""
QUERIES_FILE = "recall/data/train.queries.tsv"
"""1       Q0      128     1"""
QRELS_FILE = "recall/data/train.qrels.tsv"
"""
{"item_id": 3359347, "item_title": "【香榭丽舍】高级静奢风法式长款遮肉显瘦进口貂皮大衣", "brand_id": 1, "brand_name": "金粟兰", "seller_id": 1, "seller_name": "施施高端皮草工厂店", "category_level1_id": 1, "category_level1_name": "女装", "category_level2_id": 1, "category_level2_name": "皮草", "category_level3_id": 0, "category_level3_name": "UNKNOWN"}
{"item_id": 5096459, "item_title": "福利金钻绒床边地毯防尘免洗", "brand_id": 2, "brand_name": "其他/other", "seller_id": 2, "seller_name": "爱家家居地毯", "category_level1_id": 2, "category_level1_name": "家纺", "category_level2_id": 2, "category_level2_name": "地毯地垫", "category_level3_id": 1, "category_level3_name": "地毯"}
"""
CORPUS_FILE = "data/corpus.jsonl"   
```



输出：

```py
OUTPUT_QA_FILE = "recall/data/train_dpr.json"
```



逻辑：

```py
1.读取QUERIES_FILE，输出 queries={qid:query_text}
2.QRELS_FILE，输出 qrels={qid: {docid: relevance_score}}
3.读取CORPUS_FILE，输出的是，corpus:{item_id(str):obj [item行的全部内容]}，all_docids:所有 item_id(str)
4.build_qa_data: 
  遍历所有的 qrels，
  	根据 qid 拿到 query_text
    根据 relevance_score > 0 拿到 docid，是正样本 （可选：限制正样本数量）
    	遍历每个正样本 docid，拿到 corpus 的 obj 里的 item_title，放入 positive_ctxs
    随机采样负样本：在 all_docids 中随机选负样本
    
  sample示例：{
        "query": str,
        "positive_item": [{"text": str}, ...],
        "negative_item": [{"text": str}, ...]
    }
    

"""recall/data/train_dpr.json
   [
     {"query": "广场舞服装女高档洋气",
      "positive_item": [{"text": "2025爆款短款外套曳步舞时尚休闲宽松版富丽同款伞兵裤跳广场舞服"},
                      {"text": "2024新款拉丁舞上衣成人女长短袖夏秋季摩登舞交谊练功广场舞蹈服"}],
      "negative_item": [{"text": "其他物种正品黑金抄网头防刮钩黑坑竞技网头"}]},
      {"query": "手机壳苹果11",
       "positive_item": [{"text": "奶油立体蝴蝶结kt猫iPhone14手机壳13pro苹果12可爱11软xsmax女67"},
                         {"text": "鱼骨猫咪苹果11手机壳全包硅胶高颜值磨砂保护套网红防摔卡通软"}],
       "negative_item": [{"text": "韩版大容量小卡收纳盒卡套收纳防水咕卡挂式手账透明收纳整理盒子"}]}
   ]"""
      
```



### recall/data/construct_i2q.py

输入：recall/data/train_dpr.json

输出：recall/data/docTquery_train_data.jsonl

逻辑：

```py
这个脚本把 train_dpr.json 中每条样本的所有正样本文本（优先 text，兜底 title）转成 item=提示词+商品标题、query=原查询 的 JSONL 训练数据逐行输出。

"""recall/data/docTquery_train_data.jsonl"""
{"query": "广场舞服装女高档洋气", "item": "为下面的商品标题生成一个用户搜索query：2025爆款短款外套曳步舞时尚休闲宽松版富丽同款伞兵裤跳广场舞服"}
{"query": "广场舞服装女高档洋气", "item": "为下面的商品标题生成一个用户搜索query：2024新款拉丁舞上衣成人女长短袖夏秋季摩登舞交谊练功广场舞蹈服"}

```



### recall/data/title_embedding_prepare.py

输入：CORPUS_PATH = "data/corpus.jsonl" 

输出：EMB_SAVE_DIR = "recall/data/embeddings"

逻辑：从 corpus.jsonl 提取每条 item_title，利用 BAAI/bge-small-zh-v1.5 生成 item_embedding，保存为 .npy 文件，shape是(6634118, 512)



### recall/data/faiss_kmeans_quantize.py

输入：recall/data/embeddings/item_emb_512.npy

输出：recall/data/embeddings/item_code.pt

逻辑：

```py
对商品 embedding 做多轮 FAISS KMeans 残差量化生成离散 codes，再在 GPU 上统计编码重复情况并保存编码结果用于后续检索压缩。输出的 item_code.pt，shape是

每个商品最终被表示成了 3 个量化码 + 1 个重复计数：
1.clusters = [512, 512, 512]，faiss_kmeans() 做了 3 轮量化，所以每个 item 有 c0,c1,c2 三个 code。
2.code_check() 里把 codes 转成 (num_items, 3) 后，又把每个 item 的重复命中数 dedup_dim_array 拼接到最后一列。
所以保存到 item_code.pt 的 corpus_ids 形状就是 (num_items, 4)，对应 [c0, c1, c2, dup]。
"""item_code.pt 的数据示例：
 tensor([[ 481,  494,  130,    0],
        [ 209,  191,  196,    0],
        [ 304,  329,  370,    0],
        ...,
        [ 502,  499,   51,   73],
        [ 426,  108,  136,   10],
        [  78,  375,  365, 2432]], device='cuda:0')"""



Sampling a subset of 1048576 / 6634118 for training
Clustering 1048576 points in 512D to 512 clusters, redo 1 times, 50 iterations
  Preprocessing in 2.91 s
  Iteration 49 (1393.49 s, search 1390.10 s): objective=397980 imbalance=1.260 nsplit=0
Sampling a subset of 1048576 / 6634118 for training
Clustering 1048576 points in 512D to 512 clusters, redo 1 times, 50 iterations
  Preprocessing in 2.93 s
  Iteration 49 (1388.25 s, search 1384.89 s): objective=329882 imbalance=1.494 nsplit=0
Sampling a subset of 1048576 / 6634118 for training
Clustering 1048576 points in 512D to 512 clusters, redo 1 times, 50 iterations
  Preprocessing in 2.89 s
data.shape: (6634118, 512) search 1379.87 s): objective=287876 imbalance=1.667 nsplit=0
(6634118, 512)
(6634118, 512)
(6634118, 512)
(512, 512)
torch.Size([6634118, 3])
100%|██████████| 414633/414633 [13:04<00:00, 528.74it/s]
dedup_dim_array.shape: torch.Size([6634118]), corpus_ids.shape: torch.Size([6634118, 4])
```



### recall/data/process4gr.py

输入：

```python
CORPUS_PATH = "data/corpus.jsonl" # Product corpus containing item_id / item_title / brand_name / seller_name etc.
CORPUS_IDS_PATH = "recall/data/embeddings/item_code.pt"  # Your saved corpus_ids (codes+dup) file

# Train data paths
QUERIES_TSV_TRAIN = "recall/data/train.queries.tsv"              # Format: qid\tquery
QRELS_TSV_TRAIN = "recall/data/train.qrels.tsv"                  # Format: qid Q0 docid rel

# Test data paths
QUERIES_TSV_TEST = "recall/data/test.queries.tsv"                # Format: qid\tquery
QRELS_TSV_TEST = "recall/data/test.qrels.tsv"                    # Format: qid Q0 docid rel

```



输出：

```py
# Output file paths
ITEM2CODE_OUTPUT_JSONL = "recall/data/item_text_codes.json"             # Mapping: item → code
QUERY2CODE_OUTPUT_JSONL_TRAIN = "recall/data/query_item_code_train.json"  # Train mapping: query → item_code
QUERY2CODE_OUTPUT_JSONL_TEST = "recall/data/query_item_code_test.json"    # Test mapping: query → item_code
```

逻辑：

```py
1.读取 recall/data/embeddings/item_code.pt，存到 corpus_ids,形状就是 (num_items, 4)，对应 [c0, c1, c2, dup](三轮量化产生的code，和重复命中数)
2.加载 data/corpus.jsonl，把 item_title 存到 item_texts, 把 item_id 存到 item_ids（要注意列数一致，item_id为空就补充None）
3.校验：corpus_ids 的长度要和 item_texts 的长度一致
4.同时遍历 item_texts 和 corpus_ids，生成 item-to-code 的映射，保存到 recall/data/item_text_codes.json
	{"text": item_title, "output": f"{c0} {c1} {c2} {dup}"}
5.用 enumerate 遍历 item_ids，生成 itemid2idx, {item_id: 序号}
6.build_query2code
	读取 queries_path，recall/data/train.queries.tsv，生成 qid2query， {qid: query_text}
  读取 recall/data/train.qrels.tsv，每行是 qid, _, docid, rel
  	把 rel 改为浮点数
    利用 qid 从 qid2query 中取出 query_text
    利用 docid 从 itemid2idx 中取出 idx，利用 corpus_ids[idx] 得到 item 的 code_str, str([c0, c1, c2, dup])
    """records = [{"text": query1, "output": code_str1}, {"text": query1, "output": code_str2}]"""
    如果是 train，records = [{"text": query, "output": code_str1}]，相当于对每个正样本都有一条记录，保存到 query_item_code_train.json
    """qid2codes = {qid1: [code_str1, code_str2], qid2: [code_str3, code_str4]}
       records = [{"text": query1, "output": [code_str1, code_str2]}]
    """
    如果是 test, qid2codes = {qid:[code_str]}, records = [{"text": query, "output": [code_str1, code_str2]}]，保存到 query_item_code_test.json
    
    
总结：
读 qrels + queries，只保留 rel>0 的 (qid, docid)，用 docid -> corpus_ids[idx] 查到该商品的离散码 [c0 c1 c2 dup]，再把 query 和 code 组装成训练/评测样本。
train/test 分开处理是因为目标不同：train 需要“每个正样本一条记录”（text -> output）方便模型学习单个目标；test 需要“同一 query 下所有正确 code 的集合”（output 是 list）用于评测召回/命中，多答案评估才公平。
  
```



## Method 1: BM25

Step 1: Build the retrieval index

```py
读取 data/corpus.jsonl，通过 sparse_retriever 构建索引，得到 self.retriever
```

Step 2: Load evaluation queries and relevance judgments

```
加载  recall/data/test.queries.tsv，得到 queries = {qid: query_text}

加载 recall/data/test.qrels.tsv，得到 qrels = {{qid1: {docid1: 分数1, docid2: 分数2}, qid2: {docid1: 分数1, docid2: 分数2}}}
```

Step 3: Execute retrieval

```py
遍历 queries 里的 qid， query_text
	用 self.retriever.search 得到搜索结果 search_results 
  cur = {qid: [{"doc_id": result["id"],"score": result["score"]}, {"doc_id": result["id"],"score": result["score"]}]}
  
ans: {qid1: [{"doc_id": result["id"],"score": result["score"]}, {"doc_id": result["id"],"score": result["score"]}],
      qid2: [{"doc_id": result["id"],"score": result["score"]}, {"doc_id": result["id"],"score": result["score"]}]}
```

Step 4: Compute evaluation metrics

```py
遍历ans里的每个qid
	取出 qrels[qid] 里大于0分的doc集合，relevant_docs，真值
  从ans里取出qid对应的 doc_id，retrieved_docs，预测值
  
  计算 recall@k, precision@k, mrr@k, hit_rate@k
	
```



组件 sparse_retriever.py 

```py
sparse_retriever.py 的功能可以理解成一个“稀疏检索引擎类”，核心都在 SparseRetriever 里（见 sparse_retriever.py）：
1.初始化与配置
__init__ 负责设置检索模型（BM25/TF-IDF）、分词器、停用词、词干化、文本规范化开关，以及 BM25 超参（默认 b=0.75,k1=1.2）。
2.索引构建
index/index_file/index_aux 把文档文本做预处理后构建倒排索引，同时保存文档长度、相对长度、词表等统计信息，用于后续打分。
3.状态持久化
save/load 把索引状态（倒排表、映射、超参等）保存到磁盘并可恢复，避免每次重建索引。
4.单查询检索
search 流程是“查询预处理 -> 过滤词表外词 -> 取 posting list -> BM25 打分 -> 映射回原始 doc_id -> 返回结果”。
5.多查询与批量检索
msearch 一次处理多条查询；bsearch 按 batch 处理大规模查询，并可边检索边写 JSONL，降低内存占用。
6.超参自动调优
autotune 用标注数据自动搜索 BM25 最优超参，更新 self.hyperparams 并保存。

一句话总结：它把“文本预处理 + 倒排索引 + BM25 打分 + 批量检索 + 索引持久化”整合成一个可直接调用的稀疏召回组件。
```

## Method 2: DocT5Query

doc2query.py

训练一个 item→query 的 mT5，然后给测试集每个 item 生成多条伪查询供召回使用

```python
1. 加载模型 google/mt5-base
"""{"query": "广场舞服装女高档洋气", "item": "为下面的商品标题生成一个用户搜索query：2025爆款短款外套曳步舞时尚休闲宽松版富丽同款伞兵裤跳广场舞服"}"""
2. 加载 recall/data/docTquery_train_data.jsonl， 经过 Item2QueryTrainDataset 变成 full_dataset
3. 从 full_dataset 里划分 train/eval (99:1)，然后进行模型训练
	train 的过程走的是 HuggingFace Trainer 的“封装训练”
  label 就是目标 query 的 token id 序列，损失是 seq2seq 交叉熵
  Trainer 喂给模型的是一个 batch 字典，核心是：
  • 模型输入：input_ids, attention_mask, labels
    • 	input_ids/attention_mask：源文本（商品标题）
    •   labels：目标文本（query 的 token ids，pad 位置是 -100）
  • 模型输出（训练时）是 Seq2SeqLMOutput，常用字段：
    •   loss：token-level 交叉熵（Trainer 用它反传）
    •   logits：形状约 [batch, tgt_len, vocab_size]
4. 生成阶段：
		读取 data/corpus.jsonl，构成 (item_id, 为下面的商品标题生成一个用户搜索query：item_title)
  	每个样本用 model.generate 采样生成（top_k=30），输出格式为 {"item_id": ..., "pseudo_query": ...}


docTquery_train_data 只有正样本，corpus有全部商品
```

bm25.py：用bm25.py进行评测，但是加入了生成的伪query

```py
思路：把每个 item_id 对应的伪查询文本加到该商品的索引文本里，增强 BM25 召回。

构建索引文本时拼接: build_text(doc) 先取 item_title，再取该 item_id 的伪查询列表 pseudo_list，最后拼成一个字符串作为 BM25 文本字段。也就是索引内容从原来的标题，变成“标题 + 多条伪查询”。

```

## Method 3: Dense Retrieval (DPR)

### step1: Train

**给每个 query 匹配唯一正确的文档，让模型学会把正确文档排最前面。**

```python
输入：
"""
[
     {"query": "广场舞服装女高档洋气",
      "positive_item": [{"text": "2025爆款短款外套曳步舞时尚休闲宽松版富丽同款伞兵裤跳广场舞服"},
                      {"text": "2024新款拉丁舞上衣成人女长短袖夏秋季摩登舞交谊练功广场舞蹈服"}],
      "negative_item": [{"text": "其他物种正品黑金抄网头防刮钩黑坑竞技网头"}]},
      {"query": "手机壳苹果11",
       "positive_item": [{"text": "奶油立体蝴蝶结kt猫iPhone14手机壳13pro苹果12可爱11软xsmax女67"},
                         {"text": "鱼骨猫咪苹果11手机壳全包硅胶高颜值磨砂保护套网红防摔卡通软"}],
       "negative_item": [{"text": "韩版大容量小卡收纳盒卡套收纳防水咕卡挂式手账透明收纳整理盒子"}]}
   ]
"""
recall/data/train_dpr.json
google-bert/bert-base-chinese模型 （隐藏维度是 768，通常拿 [CLS] 向量做句向量时也是 768 维。）

输出：query_encoder、doc_encoder


DualEncoder 里如果 share_encoder=True，就把 doc_encoder 直接指向 query_encoder；否则各自新建一个 BERT。
所以差异是：
1.share_encoder=True：同一套参数
参数量约减半，显存更省；query/doc 梯度共同更新同一模型，表达空间完全一致。
2.share_encoder=False：两套独立参数
参数量翻倍，显存更高；query encoder 和 doc encoder 可学不同分布，容量更大，通常更灵活。
实践上一般是：
• 资源紧张、先跑通：True
• 追求上限、数据量够：False

```

DPR（Dense Passage Retrieval）要解决的是 BM25 这类稀疏匹配的词面限制：同义改写、口语化 query、短文本场景下容易召回不到。它把 query 和 doc 都编码成稠密向量，用向量相似度做召回，目标是提升语义匹配能力。你的实现是标准双塔检索：query encoder + doc encoder（可共享参数）。见 train.py
你这套代码的整体思路
**main.py 是三步流水线：**
1)训练双塔 (train)
2)用 doc encoder 离线编码全量语料 (getemb)
3)用 query encoder 编码查询并在 FAISS 上检索评估 (test)

**训练数据与正负样本比例**
在 collate_fn 里，每个 query：
• 随机取 1 个正样本 positive_item
• 随机取 1 个负样本 negative_item
然后文档拼成 docs = positive_docs + negative_docs。
所以“显式采样”是 1:1。见 train.py
但算 loss 时是整批对比：每个 query 要在整批（及多卡 all_gather 后）所有 doc 中找自己的正例，因此还有大量 in-batch negatives。若单卡 batch=B，则每个 query 的候选数是 2B，正例占比约 1/(2B)；多卡 G 卡后约 1/(2BG)。

**如何计算损失**
先算相似度矩阵：matching_score = Q @ D^T。
再做 log_softmax + nll_loss，等价于 cross_entropy：
$$L = -\log \frac{e^{s(q_i,d_i^+)}}{\sum_j e^{s(q_i,d_j)}}$$ 标签 labels 指向每个 query 对应的正样本 doc 下标（分布式下带 GPU 偏移）。

**如何推理（召回）**
1)离线把全库 doc 编码成向量并分 shard 落盘：corpus_shard_*.npy + 对应 ids。见 getemb.py
2)测试时加载所有 shard 到 faiss.IndexFlatIP（内积检索）。见 test.py
3)query encoder 编码查询向量，index.search(query_embeddings, top_k) 取 topK。见 test.py
4)用 qrels 计算 recall/precision/mrr/hr。见 test.py

**trade-off（取舍）**
•优点：语义召回强、在线检索快（向量 ANN），适合大规模召回。
•成本：训练和离线编码成本高；索引占内存；效果依赖负样本质量。
•你当前用 IndexFlatIP 是精确检索，精度好但内存/速度成本高于 IVF/HNSW/PQ。

**待改进点（按优先级）**
1)负样本更难：目前是随机负样本，建议加 hard negatives（BM25/现网点击挖掘）。
2)归一化与温度：现在直接 inner product，建议向量 L2 normalize + temperature，提高训练稳定性。
3)更合理验证集比例：当前 train/dev=99/1，dev 偏小，波动大。配置见 train_dpr_nq.yaml
4)检索索引工程化：大规模时换 IVF/HNSW + PQ，平衡延迟/内存。
5)False negative 控制：in-batch 会把“其他 query 的正样本”当负样本，建议引入去重/多正样本机制。



```py
如何实现  in-batch negatives 的计算？
matching_score 就是每个 query 和每个 doc 的相似度打分矩阵（logits）。
这里是这样算的：
• query_embedding: [B, H]
• doc_embedding: [2B, H]（前 B 正例 + 后 B 负例）
• matching_score = query_embedding @ doc_embedding.T -> [B, 2B]
每一行是“一个 query 对所有候选 doc 的分数”。

F.log_softmax(matching_score, dim=1)
dim=1：对每一行（每个 query）做归一化
先做 softmax：把分数变成概率（总和 = 1）
再做 log：取对数，方便计算损失
→ 最终得到：每个文档是正确答案的对数概率


labels 是一个一维 LongTensor，每个元素是“该 query 对应正确 doc 的列索引”。
在你这份代码里：
• 单卡时：labels = [0, 1, 2, ..., B-1]
• 多卡时：会按卡做偏移拼起来，形式是
labels = [0..B-1, B*2..B*3-1, ...]（具体按 single_device_doc_num 偏移）
对应实现：
train.py
举个单卡例子（B=3）：
• docs = [pos0, pos1, pos2, neg0, neg1, neg2]
• matching_score 形状 [3, 6]
• labels = [0, 1, 2]
意思是：
• 第0个 query 正确列是第0列（pos0）
• 第1个 query 正确列是第1列（pos1）
• 第2个 query 正确列是第2列（pos2）


F.nll_loss 全称：Negative Log Likelihood Loss（负对数似然损失）
它只做一件事：
看一眼预测值（log_softmax 输出）
看一眼标签（正确类别序号）
把正确位置的数值取负，求平均。（只拿到这些正确位置的数值取负后做平均，其他值丢弃）
数值越小 → 模型越准

```



### step2: generate_embeddings

```py
输入：doc_encoder模型，corpus.jsonl
输出：doc_embedding/corpus_shard_{数字}.npy，doc_embedding/corpus_shard_{数字}_idx.npy，


逻辑：
加载 doc_encoder 模型
加载 corpus.jsonl，生成[(doc_id,item_title)]列表，并分成很多shard
遍历每个 shard
	ids 存入 doc_embedding/corpus_shard_{数字}_idx.npy
  用 doc_encoder 生成 item_title 的 embedding，取出 CLS 向量，作为 output，保存到 doc_embedding/corpus_shard_{数字}.npy


CLS 向量 是 Transformer 输出里第 0 个 token（[CLS]）对应的隐藏状态向量。
在 BERT 里，输入会变成： [CLS] token1 token2 ... [SEP]
模型输出 last_hidden_state 形状是 [batch, seq_len, hidden_size]。
取 [:, 0, :] 就是每条文本的 CLS 向量，形状 [batch, hidden_size]。
```

### step3: evaluate

读评测数据 -> 建向量索引 -> 编码 query -> 检索 -> 算指标

```py
输入：
test.queries.tsv
test.qrels.tsv
doc_embedding/corpus_shard_{数字}.npy
doc_embedding/corpus_shard_{数字}_idx.npy
query_encoder 模型

输出：召回率、准确率、mrr、hit_rate @k

逻辑：
读取 test.queries.tsv，生成 queries={qid:query_text}，拆解成 qid 和 queries_all
读取 test.qrels.tsv，生成 qrels={session_id: {item_id: relevance_score}}  
按 batch_size，将 queries_all 分解成 queries_batches
创建一个 FAISS 内积检索索引：
  index = faiss.IndexFlatIP(embedding_dimension)
  含义：
  • IndexFlatIP：用 Inner Product（点积） 作为相似度
  • embedding_dimension：向量维度（比如 768），后续加入和查询的向量都必须是这个维度
  • Flat：精确检索（暴力比对全部向量），不是近似索引
构建索引
	读取 doc_embedding/corpus_shard_{数字}.npy 和 doc_embedding/corpus_shard_{数字}_idx.npy，生成 data 和 ids
	index.add(data) # 当前 shard 加入 index
  doc_ids 里存的是每个向量对应的原始文档 ID（字符串），顺序和 index.add(data) 加入 FAISS 的向量顺序完全一致。
  所以它的作用是做映射：
  • FAISS 返回的是内部下标 idx
  • 真实文档 ID 通过 doc_ids[idx] 取回


读取 query_encoder 模型，用 query_encoder 生成 query_text 的 embedding，取出 CLS 向量，作为 query_embeddings
在 FAISS 里查询
	_, I = index.search(query_embeddings, top_k)
  • query_embeddings：要查询的向量，形状一般是 [num_queries, dim]
  • top_k：每个 query 返回前 k 个最相似文档
  • index.search 返回两个结果：
    D：相似度分数（这里用 _ 忽略了）
    I：命中的文档在索引中的下标（二维数组，形状 [num_queries, top_k]）
  所以这句的核心是：拿到每个 query 的 top_k 文档索引 ID（内部下标）。

遍历每个qid
	从 qrels 里找到相关 doc_id，作为 rel_docs # 真值列表
  retrieved_internal = I[qi]，取第 qi 个 query 的检索结果（这里是 doc 在 FAISS 索引中的内部下标，不是原始 doc_id）
  通过 doc_ids[idx] 找到原始的 retrieved_docids  # 检索值列表
  计算 recall@k, precision@k, mrr@k, hit_rate@k
```



## Method 4: Generative Retrieval (GR)

前置步骤是 recall/data/process4gr.py，主要逻辑是 生成式召回（GR/DSI）训练+测试脚本”，核心是让 mT5 输入 query 文本，输出商品 code/docid 字符串

```py
输入：
"""	{"text": item_title, "output": f"{c0} {c1} {c2} {dup}"} """
item_text_codes.json
""" 
[{"text": query1, "output": code_str1}, {"text": query1, "output": code_str2}] 
{'text': '广场舞服装女高档洋气', 'output': '329 218 208 3'}
"""
query_item_code_train.json
""" 
[{"text": query1, "output": [code_str1, code_str2]}] 
{'text': '秋季高端小衫新款', 'output': ['474 474 92 0', '462 365 410 0']}
"""
query_item_code_test.json
""" shape=(num_items, 4)，对应 [c0, c1, c2, dup] """
item_code.pt

模型：google/mt5-base

输出：在 test 上的结果、训练好的模型



逻辑：
加载模型 google/mt5-base 的分词器
读取 item_code.pt，构建 trie 树，build_trie()
	build_trie() 的作用是：把“所有合法商品 code”做成一个前缀树，供生成时做强约束解码。
  逻辑分 4 步：
  1.  读取 code 数据
  在 train.py：
  •  从 args.code_file 读取 item_code.pt（通常每行一个 item 的离散 code 序列）。
  •  若是 Tensor 转成 numpy，统一后续处理。
  2.  把每个 code 序列转成字符串并去重
  把如 [ 481,  494,  130,    0] 变成 "481 494 130 0"，放到 set，避免重复插入 Trie。
  3.  用 tokenizer 编码成 token id 序列
  tokenizer.encode(s, add_special_tokens=False)
  把 "481 494 130 0" 转成模型词表 token ids（不是原始数字本身）。
  4.  插入 Trie
  逐 token 下沉创建节点，末尾 is_end=True。
  另外这句：
  •  node.children[1] = TrieNode()
  是把 token id 1（对 T5 通常是 eos_token_id）作为可结束分支，表示该 code 可以在这里合法结束。
  
  
定义 TrieProcessor，作用是，模型只能生成在 Trie 里存在的 code 序列，避免生成非法 ID。逻辑是：
  • trie 里存了所有合法 doc/code 的 token 前缀路径。
  • 每次生成下一个 token 时，TrieConstraintLogitsProcessor.__call__ 会看当前已生成前缀：
   ◦ 去 Trie 查“下一步允许哪些 token”
   ◦ 只保留这些 token 的分数
   ◦ 其他 token 全部设成 -inf（不可能被选中）
 

构造一个“可生成 token 白名单” INT_TOKEN_IDS，只允许模型生成“数字相关 token + EOS”。
  含义：
  • T5 的 SentencePiece 词表里，▁ 表示词边界。
  • 代码会把这些 token 的 id 收集起来：
  i.形如 ▁123（带词边界且后面全是数字）
  ii.单独的 ▁
  iii.纯数字 token（如 123）
  iv.eos_token_id（允许结束）
  目的：后面配合 RestrictTokenLogitsProcessor，把生成限制在“数字编码序列”空间里，避免输出普通中文词。
  
  
加载模型
构造 train/eval/test 数据集：text -> output(code) 的生成式监督数据，并按 flag 控制是否混入 item2id 记忆样本。
	""" [{"text": query1, "output": code_str1}, {"text": query1, "output": code_str2}] """
	加载 query_item_code_train.json，设为 self.data
  如果是 train/eval，按 99:1 的比例划分 train/eval，前 1% 是 eval，剩下的 99% 是 train
  如果是 test，使用 query_item_code_test.json 的全部数据
  get_item 的时候，输入序号，得到 {"text": query1, "output": code_str1}，text 部分输入 tokenizer 得到 input_ids，output 部分直接输出

定义 logits_processor，即“生成时的 logits 过滤器”，把可选 token 限制到 INT_TOKEN_IDS：
  logits_processor = [RestrictTokenLogitsProcessor(INT_TOKEN_IDS)]
  它的工作方式是：
  1.先给整行词表打分做一个全 -inf 的 mask
  2.只把 INT_TOKEN_IDS 对应位置设为可用（mask=0）
  3.scores + mask 后，非白名单 token 都变成 -inf，不会被采样/beam 选中
  效果：模型只能生成数字相关 token（以及 eos），避免生成普通词。

设置 training_args
训练
  传参有 train/eval数据集、logits_processor
  输入是 [(input_ids1, code_str1), (input_ids1, code_str2)]
  labels 是把 [code_str1, code_str2] 编码成张量标签，再得到的 token id 矩阵
  input_ids 是把 query_text 进行 tokenizer 后得到的 query 的 token 序列 
  如果模型是生成任务：
  	直接将 input_ids、attention_mask、labels 传入模型，得到 loss
    """
    loss 的计算方法
    这个 loss 是 MT5ForConditionalGeneration 在内部自动算的 序列到序列交叉熵损失（token-level Cross Entropy）。
    方法是：
    1. 用 input_ids + attention_mask 编码输入。
    2. 用 labels 做 teacher forcing 解码，预测每个目标位置的下一个 token 分布（logits）。
    3. 把预测分布和真实目标 token 做交叉熵。
    4. labels 里等于 -100 的位置会被忽略（不计入 loss）。
    """
  如果模型是排序任务：
  	做“生成损失 + 排序约束”的联合训练。核心目的是：正确目标序列分数要高于负例分数。
    直接将 input_ids、attention_mask、labels 传入模型，得到 gen_loss 和 logits（[B,L,V]：每个位置对词表的打分）
    """
    [B, L, V] 是张量形状（3 维）：
    • B = batch size（一次喂多少条样本）
    • L = 序列长度（每条样本的 token 长度）
    • V = vocab size（词表大小）
    在 logits[B, L, V] 里，含义是：对每条样本、每个位置，都有一个长度为 V 的分数向量（对应整个词表）。
    """
    算正样本分数 pos_scores
      • log_probs = log_softmax(logits)
      • 取每个位置真实 label token 的 log-prob（gather）
      • 用 mask(labels!=-100) 去掉 padding 位
      • 按序列求和 => 每条样本一个分数 pos_scores[B]

    构造负样本分数
      在允许词表 valid_index 上：
      • rand_neg_scores：每位置随机选一个 token 的 log-prob，再按序列求和
      • hardest_neg_scores：每位置取最大 log-prob（最“难”的负例），再求和
    
   排序损失（margin hinge）
      • lrank1 = relu(hardest_neg - pos + margin)
      • lrank2 = relu(rand_neg - pos + margin)
      含义：希望 pos >= neg + margin，不满足就罚。
   总损失
  		loss = lrank1 + lrank2 + Lambda * gen_loss
  		即：既要会生成正确序列（gen_loss），又要把正序列分数显著压过负序列（ranking）。
  
  """
   “每位置”就是指序列中的每个 token 时间步（第1个字、第2个字...）。
  如果一条样本长度是 L，就有 L 个位置：t=0..L-1。
  在这段代码里是：
  • 对每个位置 t，从允许词表里随机挑一个 token
  • 取该位置这个 token 的 log-prob
  • 把所有位置的 log-prob 加起来（并用 mask 忽略 padding）
  所以“每位置随机选一个 token”不是全句只选一次，而是每个时间步都选一次。
  """
训练完毕后保存模型
评估
	传参有 test 数据集、trie_processor
  """ [{"text": query1, "output": [code_str1, code_str2]}]
      output 里每条都是像 "329 218 208 3" 的 code 字符串，不是 item_id """
  input_ids 是把 query_text 进行 tokenizer 后得到的 query 的 token 序列 
  labels 就是 [code_str1, code_str2]（code 字符串列表，不是 doc_id）
  对每个 batch 做受约束生成
  	batch_beams = model.generate(xx), 参数：num_beams=50、num_return_sequences=50 等。也就是每个 query 生成 top-50 候选 code 序列（token ids）。
    同时遍历 batch_beams 和 labels
    	对 label 去重，得到 rel_set（一组 code 字符串）
    	把 beam 用 tokenizer.batch_decode 解码成字符串 rank_list（同样是 code 字符串，例如 "329 218 208 3"）
      用 rel_set 和 rank_list 进行 hits@k、recall@k 的计算（集合字符串比较）

⚠️ 注意（旧 baseline 行为）：原始评估流程在 code 空间里完成，**没有 code → item_id 的反查**。
   代码里变量名 `doc_ids = model.generate(...)`（trainer.py）和注释 `# rank_list: ["docid1", "docid2", ...]`
   （train.py）只是命名习惯，实际存的都是 code 字符串。
   后果：
   - 多个 item 被量化到同一个 code（`item_code.pt` 里 dup>0 的行），评估时会被当成同一条命中。
   - 指标衡量的是"生成的 code 是否落在该 query 对应商品的 code 集合里"，而不是"商品 id 是否命中"。

✅ 已修复（本仓库改动）：
   - `recall/data/process4gr.py` 增加输出 `recall/data/code2itemids.json`（`full` + `prefix3` 两种粒度）。
   - `recall/data/process4gr.py` 测试集 JSON 新增 `qid` / `item_ids` 字段（与 `output` code 列表对齐）。
   - `recall/GR/train.py` 的 `evaluate()` 在生成 50 个 beam code 之后，
     通过 `_codes_to_itemids` 反查得到 item_id 列表（rank-stable 去重，full 缺失时回退 3-prefix），
     再算 **item_Recall@K / item_Hits@K / item_MRR@K**（K∈{10,20,50}）；同时保留 code 级指标作对照。
   - 新增独立评估入口 `recall/GR/evaluate.py` + `scripts/recall_gr_eval.sh`，可对已训练好的
     `DSI/best_model` 单独重跑评估，无需重训。
```



## 实验记录

### 指标汇总

| 方法                 | Recall@10  | MRR@10     | Recall@20  | MRR@20     | Recall@50  | MRR@50     | Recall@100 | MRR@100    |
| -------------------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| BM25                 | 0.0686     | 0.0422     | 0.1014     | 0.0450     | 0.1509     | 0.0470     | 0.2006     | 0.0478     |
| DocT5Query           | **0.0779** | **0.0473** | **0.1138** | **0.0505** | **0.1767** | **0.0530** | **0.2343** | **0.0540** |
| DPR (BERT 双塔)      | 0.0584     | 0.0371     | 0.0919     | 0.0401     | 0.1491     | 0.0424     | 0.2011     | 0.0433     |

Generative Retrieval (GR / DSI) 在 `recall/GR/train.py` 的 `evaluate()` 里同时打印了 **code 级**和 **item 级**两套指标：

| 方法                   | Hits@10 | Recall@10 | Hits@20 | Recall@20 | Hits@50 | Recall@50 |
| ---------------------- | ------- | --------- | ------- | --------- | ------- | --------- |
| GR (mT5 + FAISS codes), code 级 | 0.0947  | 0.0611    | 0.1305  | 0.0867    | 0.1947  | 0.1307    |
| GR (mT5 + FAISS codes), item 级 | _见 `DSI/best_model/test_metrics_item.json`_ | | | | | |

> ✅ **现在已经实现 `code → item_id` 反查**：
> - `recall/data/process4gr.py` 在写出 `item_text_codes.json` 的同时，**新增** `recall/data/code2itemids.json`，
>   提供两种 key：`full = "c0 c1 c2 dup"` / `prefix3 = "c0 c1 c2"`（dup 缺失时的 fallback）。
> - `recall/GR/train.py` 的 `evaluate()` 把 50 个 beam code 反查为 item_id 列表（rank-stable 去重），再算
>   `item_Recall@K / item_Hits@K / item_MRR@K`（K∈{10,20,50}）。code 级旧指标仍然保留，键名加前缀
>   `code_Hits@K / code_Recall@K`。
> - 想对已经训练好的 `DSI/best_model` 单独重跑 item 级评估，跑：
>   ```bash
>   bash scripts/recall_gr_eval.sh
>   ```
>   输出会写到 `DSI/best_model/test_metrics_item.json`。

> ⚠️ 历史遗留：上表里的旧数据（`logs/recall_gr.txt`，9h53m / 30 epoch 训练末尾打印的 `Test metrics`）是 **code 级**指标，
> 因此**不能直接和 BM25 / DocT5Query / DPR 的 item-id 级 Recall 比较**——多个不同商品被量化到同一个 code 时
> （`item_code.pt` 里 `dup > 0` 的行），code 级评估会把它们当成同一个命中，指标偏乐观。
> 拿可比指标：跑 `scripts/recall_gr_eval.sh` 得到 `item_Recall@K`。

### BM25

```py
recall@10: 0.0686
mrr@10: 0.0422
recall@20: 0.1014
mrr@20: 0.0450
recall@50: 0.1509
mrr@50: 0.0470
recall@100: 0.2006
mrr@100: 0.0478
```

### DocT5Query

mT5-base 训练好 item→pseudo-query 生成器后，把每个商品的伪查询拼到 BM25 的索引文本里，再跑 BM25 评估：

```py
recall@10: 0.0779
mrr@10: 0.0473
recall@20: 0.1138
mrr@20: 0.0505
recall@50: 0.1767
mrr@50: 0.0530
recall@100: 0.2343
mrr@100: 0.0540
```

比起纯 BM25：recall@100 从 0.2006 提升到 0.2343（+16.8%），主要来自"词面不匹配但语义相关"的 query（比如口语/别名/同义改写）被伪查询覆盖到。

### DPR（BERT 双塔）

```py
=== MS MARCO evaluation metrics ===
recall@10: 0.0584
mrr@10: 0.0371
recall@20: 0.0919
mrr@20: 0.0401
recall@50: 0.1491
mrr@50: 0.0424
recall@100: 0.2011
mrr@100: 0.0433
```

> ⚠️ 训练尾部出现 NCCL `AllReduce` 600s 超时，但评估阶段（STEP 3）已完成并保留了完整指标。多卡通信不稳定可以降 world size 或增大 NCCL timeout。
>
> 观察：DPR 当前是 BERT-base 随机负样本 + in-batch negatives，没有做 hard negative mining / 向量归一化 / 温度系数，recall@100 (0.2011) 和纯 BM25 (0.2006) 接近但仍低于 DocT5Query，说明稠密召回在这个中文电商场景里潜力还没释放完。

### Generative Retrieval (GR / DSI)

mT5-base 学 query → [c0 c1 c2 dup] 的生成任务，解码时用 Trie + 数字 token 白名单强约束到合法 code 空间。

**训练过程**（30 epoch，35624.6s ≈ 9h53m）：

- `train_loss = 1.102`
- `train_samples_per_second = 6139.78`
- best eval loss：`2.1553` @ `checkpoint-213630`（epoch 30）
- eval loss 每个 epoch 都在下降（3.08 → 2.16），没看到过拟合。

**测试集指标**（旧 baseline 输出，code 级）：

```py
Test metrics: {
  'Hits@10': 0.0947, 'Recall@10': 0.0611,
  'Hits@20': 0.1305, 'Recall@20': 0.0867,
  'Hits@50': 0.1947, 'Recall@50': 0.1307
}
```

数字是 **code 级**的，不能直接和 BM25/DPR 的 item-id 级指标对比。改造之后的 `evaluate()` 同时输出 code 级与 item 级两套：

```py
Test metrics: {
  # code 级（保留，作对照）
  'code_Hits@10': ...,  'code_Recall@10': ...,
  'code_Hits@20': ...,  'code_Recall@20': ...,
  'code_Hits@50': ...,  'code_Recall@50': ...,
  # item 级（与 BM25/DPR 同口径）
  'item_Hits@10': ..., 'item_Recall@10': ..., 'item_MRR@10': ...,
  'item_Hits@20': ..., 'item_Recall@20': ..., 'item_MRR@20': ...,
  'item_Hits@50': ..., 'item_Recall@50': ..., 'item_MRR@50': ...,
  'item_eval_queries': N, 'item_skipped_no_gt': M,
}
```

实现见 `recall/GR/train.py` 中的 `_load_code2itemids` 和 `_codes_to_itemids`：

- `_load_code2itemids(path)`：加载 `recall/data/code2itemids.json`，里面有两个视图：
  - `full`：`"c0 c1 c2 dup" -> [item_id, ...]`
  - `prefix3`：`"c0 c1 c2"     -> [item_id, ...]`（dup 不准时的 fallback，把同一 (c0,c1,c2) 桶内所有 item 合并）
- `_codes_to_itemids(rank_codes, code2itemids)`：把生成的 50 个 beam code 按顺序反查成 item_id 列表，
  rank-stable 去重，full 缺失时回退 3-prefix；这样在 trie 没有学准 dup 的情况下不会丢命中。

跑 item 级评估：

```bash
bash scripts/recall_gr_eval.sh
# 或显式指定路径：
MODEL_DIR=DSI/best_model BATCH_SIZE=32 bash scripts/recall_gr_eval.sh
```

输出写入 `DSI/best_model/test_metrics_item.json`。

