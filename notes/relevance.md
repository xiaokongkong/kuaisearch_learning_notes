# Relevance

## Step 1: Data Preprocessing

```python
""" 
score含义：
0-完全不相关，类目/属性严重不匹配
1-弱相关，相关类目但不满足需求
2-部分相关，匹配类目但违反关键约束（如品牌）
3-高度相关，完全满足搜索意图

{"query": "芈姐家半身裙", "item_title": "液态棉后开衩半裙", "brand": "无品牌", "seller_name": "以晨服装搭配", "attr_value": "无品牌,常规,直筒,中腰,开衩,其他,简约风,不限季节,长裙,其他,2025年秋季", "score": 2}
{"query": "情侣diy情绪盒子", "item_title": "现货】创意高颜值磁吸盒子翻盖礼物情侣惊喜情绪盒子贴纸emoj表情", "brand": "无品牌", "seller_name": "喜宴鑫生活馆", "attr_value": "浙江,创意,卡通动漫,14岁以上,通用,无品牌", "score": 3}
{"query": "水彩笔软头水性可水洗", "item_title": "直液式丙烯马克笔软头不透色水性水彩笔防水DIY涂鸦彩色绘画笔小", "brand": "无品牌", "seller_name": "利聪优品", "attr_value": "11-24支,6mm,圆头,简约,水性笔,无品牌", "score": 2}
"""
输入：data/relevance.jsonl

输出：rank.train.jsonl、rank.valid.jsonl、rank.test.jsonl


逻辑：
核心作用是，把 data/relevance.jsonl 处理成训练/验证/测试三份 jsonl 数据，同时构造模型输入文本。

读取 data/relevance.jsonl，遍历每一行
	读取 query 字段
	按字段顺序拼接文本：item_title、brand、seller_name、attr_value，跳过空值、None、空字符串、brand == "无品牌" 
  构造 label
  生成 record = {"query": query, "text": text, "label": rel}
  train/test划分，9:1
  
train/valid划分，99:1

输出三个文件，示例：

{"query": "月饼芝麻糖", "text": "【买1斤送1斤】农家手工芝麻糖麻糖棍芝麻杆麦芽糖灶糖芝麻棒150g 有儿面小零食 芝麻,袋装,中国大陆,其他,否,无品牌", "label": 0}
{"query": "oppo手机壳透明全包", "text": "OPPOReno14手机壳升级电镀全包防摔透明软胶高级原装潮流保护套软 潮流壳美伽数码 透明 超薄,无品牌,简约,超薄壳,硅胶,无品牌,防摔,Reno14,否", "label": 0}

> PS: 虽然过滤了 brand == "无品牌"，但是 attr_value 中的 "无品牌" 还是会保留
  
```



## Method 1: Cross-Encoder

基于 google-bert/bert-base-chinese 的句对分类方案：通过BERT模型，对query–text进行拼接编码训练二分类相关性模型，最终在测试集上输出概率打分并评估AUC、F1等指标

```
输入：
google-bert/bert-base-chinese模型
"train_file": "relevance/data/rank.train.jsonl"
"validation_file": "relevance/data/rank.valid.jsonl"
"test_file": "relevance/data/rank.test.jsonl"

输出：训练好的模型，测试集的评估结果

逻辑：

检查是否有 adapter_config.json
	如果有，读取 PeftConfig，再用 base_model_name_or_path 构建 config
	如果无，直接读取 config
	
加载 tokenizer：
	◦ PEFT 情况下从 base model 加载
	◦ 普通情况直接从当前模型路径加载

加载分类模型 AutoModelForSequenceClassification，google-bert/bert-base-chinese，指定 problem_type="single_label_classification"
若 model_args.use_lora 为真：
  ◦ 构建 LoraConfig（r=8, alpha=32, dropout=0.1）
  ◦ get_peft_model() 包一层 LoRA。
  
数据集准备
  1.指定字段名：
  ◦ sentence1_str = 'query'
  ◦ sentence2_str = 'text'
  2.构造数据集：
  ◦ 训练/验证：SentencePairDataset
      每条数据根据 idx 获取 item 
        对 sentence1_str 和 sentence2_str，分别进行 tokenizer
        input_ids: [CLS] sentence1_tokens [SEP] sentence2_tokens [SEP]
        attention_mask: 真实 token 为 1，padding 为 0
        label: 传进来的label，是否相关
  ◦ 测试：SentencePairPredictDataset
      每条数据根据 idx 获取 item，直接返回 item
  3.DataCollatorWithPadding(tokenizer, padding="longest")，每个 batch 动态补齐到该 batch 最长序列。

  
训练 trainer.train()
  1. 输入（训练时每个 batch 喂给模型的内容）
    • 来自 train_dataset + data_collator 的字典，核心是：
      ◦ input_ids: [batch_size, seq_len]
      ◦ attention_mask: [batch_size, seq_len]
      ◦ label: [batch_size]
    • 这些数据最终会执行 model(**inputs)。
  2. 输出（trainer.train() 的返回值）
    • 返回 TrainOutput，常见字段：
      ◦ global_step
      ◦ training_loss
      ◦ metrics（如 train_runtime, train_samples_per_second 等）
    • 同时副作用是：模型参数已更新到训练后的状态，trainer.state 也会记录训练过程信息。
  3. loss 形式
    • 标准单标签二分类，loss 是 CrossEntropyLoss。
    • 计算形式：
      ◦ logits 形状 [B, 2]
      ◦ labels 形状 [B]（每个样本是 0/1）
      ◦ 每个样本 loss：-log( softmax(logits)[y] )
      ◦ batch loss：对样本 loss 求均值（默认）
    • Trainer 每步用这个 loss 反向传播并更新参数。
  
  
训练后保存模型和 tokenizer

评估测试集
1. DataLoader(test_dataset, batch_size=per_device_eval_batch_size, shuffle=False)
2. 对每个 batch：
  ◦ 再次用 tokenizer 编码 (query, text) 成 tensor，并 .to(model.device)
  ◦ torch.no_grad() 前向
  ◦ softmax(logits) 得到两类概率
  ◦ 取正类概率 probs[:,1] 作为打分（用于 AUC）
  ◦ argmax 得到离散预测标签（0/1）
  ◦ 同时收集真实标签 batch["label"]
3. 汇总后算指标：
  ◦ accuracy
  ◦ macro_f1
  ◦ weighted_f1
  ◦ roc_auc（基于正类概率）
  ◦ pr_auc（Average Precision）
4. 打印最终评估结果。

```



## Method 2: Bi-Encoder (Embedding)

先用 ContrastiveLoss 训练句向量模型，再在训练集上找最优相似度阈值，最后把这个阈值应用到验证集评估分类指标。

```py

输入：
XLM-RoBERTa-Base 模型
"train_file": "relevance/data/rank.train.jsonl"
"validation_file": "relevance/data/rank.valid.jsonl"
"test_file": "relevance/data/rank.test.jsonl"

输出：训练好的模型，最优相似度阈值，测试集的评估结果

逻辑：

加载 train/valid 数据
	每条数据是 {"anchor": query, "sentence": item信息 (包含item_title、brand、seller_name、attr_value), "label": 相关性分数(0/1)}
加载句向量模型 SentenceTransformer，XLM-RoBERTa-Base
设置训练采样策略
	training_args.batch_sampler = BatchSamplers.NO_DUPLICATES，每个 batch 尽量避免重复样本，通常有助于对比学习稳定性
  
训练模型
	loss = ContrastiveLoss(model)
  	它会把 anchor 和 sentence 编码成向量后计算距离/相似度：
    • 正样本（label=1）：拉近向量距离
    • 负样本（label=0）：推远（通常带 margin 约束）
    最终每个 batch 得到一个标量 loss，trainer.train() 就是在最小化这个 loss。

训练阶段直接输出的是：更新后的模型参数（以及日志、checkpoint、best model）

评估：用训练集找最佳相似度阈值，再把这个阈值用到测试集，报告泛化效果。
	读入 train_file 和 validation_file
  计算 train/test 的连续相似度分数
  	• encode 所有 query（可带 prompt_name）
    • encode 所有 text
		• 计算 sim_mat = model.similarity(q_emb, t_emb) 得到 N x N 矩阵，取对角线 diag(sim_mat) 作为配对样本分数 sims
    所以输出是：
    • train_sims, train 的 labels
		• test_sims, test 的 labels
    
  在训练集上找“最优阈值”
    • 在 [min(sims), max(sims)] 均匀采样 2001 个候选阈值
    • 对每个阈值做二分类：y_pred = (sims >= thr)
    • 计算 acc / macro_f1 / weighted_f1
    • 按 metric 选择最优阈值（默认 macro_f1）
    • 额外把 AUC 指标（ROC-AUC、PR-AUC）加到返回结果里（AUC 用连续分数，不依赖阈值）
    
  用 train 阈值评估 test
    • y_pred = (test_sims >= best_thr)
    • 输出 acc/macro_f1/weighted_f1
    • 同时输出 roc_auc/pr_auc（基于 test_sims 连续值）

	打印结果
		先打印训练集最优阈值和训练指标，再打印“Using train-derived threshold”的测试指标
    

```



## Method 3: Generative Relevance (GR)

把“相关性判断”改写成聊天模型的最后一步 yes/no 生成任务：训练时只监督答案token，评估时只比较 yes/no 两个token的概率。这样既保留LLM语义能力，又把输出严格收敛到二分类分数。

```py
输入：
meta-llama/Llama-3.2-3B
"train_file": "relevance/data/rank.train.jsonl"
"validation_file": "relevance/data/rank.valid.jsonl"
"test_file": "relevance/data/rank.test.jsonl"

输出：训练好的模型，测试集的评估结果

逻辑：

检查是否有 adapter_config.json
	如果有，读取 PeftConfig，再用 base_model_name_or_path 构建 config
	如果无，直接读取 config
	
加载 tokenizer：
	◦ PEFT 情况下从 base model 加载
	◦ 普通情况直接从当前模型路径加载

加载分类模型 AutoModelForCausalLM，meta-llama/Llama-3.2-3B
若 model_args.use_lora 为真：
  ◦ 构建 LoraConfig（r=8, alpha=32, dropout=0.1）
  ◦ get_peft_model() 包一层 LoRA。
  
数据集准备
	ChatYesNoDataset
  	对于每条数据，取出 query、text 和 label
				生成 user_content = f"<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {text}"
      	生成 answer = "no" if int(label) == 0 else "yes"
        对 answer 分词得到 answer_tokens （包含input_ids、attention_mask）
        对 user_content 分词得到 mid （包含input_ids、attention_mask）
        汇总 input_ids，来自 prefix_tokens、mid、suffix_tokens、answer_tokens
        汇总 attention_mask，来自 prefix_tokens、mid、suffix_tokens、answer_tokens
        labels = [-100] * (len(prefix_tokens["input_ids"]) + len(mid["input_ids"]) + len(suffix_tokens["input_ids"])) + answer_tokens["input_ids"]
        	这里的 labels 是给语言模型训练用的“监督目标序列”。含义是：
            • prefix + mid + suffix 这三段对应的 labels 全设为 -100
            • 只有最后 answer_tokens（yes 或 no）保留真实 token id
            在 HuggingFace 的 CausalLM loss 里，-100 表示忽略该位置，不参与交叉熵。
            所以这段构造的效果是：模型只为答案 token 计算损失，不去学习复现前面的提示词和输入内容。
            也就是说，这里是在做“prompt 不监督、只监督最终 yes/no 输出”的训练。
          prefix_tokens 和 suffix_tokens
          	prefix = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{SYSTEM_PROMPT}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        		)
        		suffix = (
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
       			 )
      
  ChatYesNoPredictDataset
  	直接返回 item
  
  ChatYesNoPredictDataset1
    对于每条数据，取出 query、text 和 label
    	生成 user_content = f"<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: {query}\n<Document>: {text}"
      对 user_content 分词得到 mid （包含input_ids、attention_mask）
      汇总 input_ids，来自 prefix_tokens、mid、suffix_tokens
      汇总 attention_mask，来自 prefix_tokens、mid、suffix_tokens
      label 是 int(item["label"])
        
  

train 和 eval 用 ChatYesNoDataset 生成数据集
test 用 ChatYesNoPredictDataset 生成数据集

trainer.train()
	loss 怎么算
		AutoModelForCausalLM 在前向时收到 labels 会自动计算语言模型交叉熵。
		因为这里把 prompt 部分 label 设成 -100，只保留答案 yes/no token 的 id，所以 loss 只在答案 token 上计算。  
       
保存模型

评估
	拿到 "no"/"yes" 两个类别 token id（后面只比较这两个 logit）。
	将 chat 模型的前后缀，编码成 prefix_tokens/suffix_tokens。
  遍历每一条数据的 query、text、label
  	和生成 user_content 的逻辑一致，保存到 pairs 变量
    tokenize 这个 pairs，然后 inputs = {"input_ids":{i:prefix_tokens + tokenizer 得到的 input_ids + suffix_tokens}}，并 pad
    预测：
    	模型预测，取最后一个位置的 logits
      只取 no 和 yes 两个 logit
      在这两个值上做 softmax，得到 yes 的概率 p_yes
      
    然后用阈值 0.5 转成类别：p>=0.5 -> 1 else 0，得到 pred
    
    将 pred/true/p_yes 累积到 y_pred / y_true / p_yes_all。
    	
指标计算
• Accuracy / Macro-F1 / Weighted-F1 用离散预测 y_pred。
• ROC-AUC / PR-AUC 用连续分数 p_yes_all。
    
    
```



## 实验记录

将 score=3 设为 label=1，其他情况 label=0

### 指标汇总

|               | Accuracy | Macro F1 | Weighted F1 | ROC-AUC  | PR-AUC   |
| ------------- | -------- | -------- | ----------- | -------- | -------- |
| Cross-Encoder | 0.733147 | 0.656789 | 0.711495    | 0.760748 | 0.599729 |
| Bi-Encoder    | 0.652278 | 0.616107 | 0.653691    | 0.665198 | 0.490233 |
| GR            | 0.739823 | 0.712431 | 0.742423    | 0.803304 | 0.662307 |

### cross-encoder

```py
Starting training...
{'eval_loss': 0.5203866958618164, 'eval_runtime': 1.4637, 'eval_samples_per_second': 284.886, 'eval_steps_per_second': 2.733, 'epoch': 1.0}
{'loss': 0.548, 'grad_norm': 3.949094772338867, 'learning_rate': 1.8646921278254094e-05, 'epoch': 1.5432098765432098}
{'eval_loss': 0.4995766282081604, 'eval_runtime': 0.6208, 'eval_samples_per_second': 671.763, 'eval_steps_per_second': 6.444, 'epoch': 2.0}
{'eval_loss': 0.5310408473014832, 'eval_runtime': 0.6834, 'eval_samples_per_second': 610.214, 'eval_steps_per_second': 5.853, 'epoch': 3.0}
{'loss': 0.4508, 'grad_norm': 3.645557165145874, 'learning_rate': 1.7088074824629775e-05, 'epoch': 3.0864197530864197}
{'eval_loss': 0.6008086800575256, 'eval_runtime': 0.7452, 'eval_samples_per_second': 559.616, 'eval_steps_per_second': 5.368, 'epoch': 4.0}
{'train_runtime': 369.4685, 'train_samples_per_second': 2239.0, 'train_steps_per_second': 17.539, 'train_loss': 0.46925809059614015, 'epoch': 4.0}
***** train metrics *****
  epoch                    =        4.0
  train_loss               =     0.4693
  train_runtime            = 0:06:09.46
  train_samples_per_second =     2239.0
  train_steps_per_second   =     17.539
100%|██████████| 291/291 [00:11<00:00, 24.40it/s]
========== Evaluation ==========
Accuracy     : 0.733147
Macro F1     : 0.656789
Weighted F1  : 0.711495
ROC-AUC      : 0.760748
PR-AUC       : 0.599729
```

### embedding

```py
{'eval_loss': 0.026808280497789383, 'eval_runtime': 0.1705, 'eval_samples_per_second': 2445.87, 'eval_steps_per_second': 23.462, 'epoch': 1.0}
{'loss': 0.0302, 'grad_norm': 0.16186240315437317, 'learning_rate': 1.864268960125098e-05, 'epoch': 1.55}
{'eval_loss': 0.026901183649897575, 'eval_runtime': 0.1677, 'eval_samples_per_second': 2486.925, 'eval_steps_per_second': 23.855, 'epoch': 2.0}
{'eval_loss': 0.02705613523721695, 'eval_runtime': 0.1669, 'eval_samples_per_second': 2498.46, 'eval_steps_per_second': 23.966, 'epoch': 3.0}
 15%|█▌        | 969/6460 [04:59<14:48,  6.18{'train_runtime': 304.8795, 'train_samples_per_second': 2713.334, 'train_steps_per_second': 21.189, 'train_loss': 0.028000206647150534, 'epoch': 3.0}
 15%|█▌        | 969/6460 [05:04<28:46,  3.18it/s]
Done. Saved to: ./model/XLM-RoBERTa-Base
Batches: 100%|██████████| 2586/2586 [00:16<00:00, 157.04it/s]
Batches: 100%|██████████| 2586/2586 [00:50<00:00, 51.00it/s]
Batches: 100%|██████████| 27/27 [00:00<00:00, 137.89it/s]
Batches: 100%|██████████| 27/27 [00:00<00:00, 51.25it/s]
[Train] Best threshold = 0.702875 (optimized for macro_f1)
[Train] Accuracy     : 0.657778
[Train] Macro F1     : 0.615917
[Train] Weighted F1  : 0.656640
[Train] ROC-AUC      : 0.667702
[Train] PR-AUC       : 0.499804

[Test] Using train-derived threshold (official similarity)
Accuracy     : 0.652278
Macro F1     : 0.616107
Weighted F1  : 0.653691
ROC-AUC      : 0.665198
PR-AUC       : 0.490233
```

### GR

```py
{'eval_loss': 0.5468779802322388, 'eval_runtime': 1.0261, 'eval_samples_per_second': 406.4, 'eval_steps_per_second': 6.822, 'epoch': 1.0}
{'loss': 0.7301, 'grad_norm': 3.633409261703491, 'learning_rate': 9.715724496426252e-05, 'epoch': 1.54}
{'eval_loss': 0.5007753372192383, 'eval_runtime': 1.0254, 'eval_samples_per_second': 406.686, 'eval_steps_per_second': 6.827, 'epoch': 2.0}
{'eval_loss': 0.5136165022850037, 'eval_runtime': 1.0228, 'eval_samples_per_second': 407.713, 'eval_steps_per_second': 6.844, 'epoch': 3.0}
{'loss': 0.3836, 'grad_norm': 3.8488874435424805, 'learning_rate': 8.903508771929825e-05, 'epoch': 3.09}
{'eval_loss': 0.7819629311561584, 'eval_runtime': 1.029, 'eval_samples_per_second': 405.267, 'eval_steps_per_second': 6.803, 'epoch': 4.0}
{'train_runtime': 1230.4514, 'train_samples_per_second': 672.306, 'train_steps_per_second': 5.266, 'train_loss': 0.47267684524441944, 'epoch': 4.0}
 20%|██        | 1296/6480 [20:31<1:22:04,  1.05it/s]
  0%|          | 0/581 [00:00<?, ?it/s]
100%|██████████| 581/581 [01:06<00:00,  8.69it/s]
100%|██████████| 581/581 [01:07<00:00,  8.66it/s]
100%|██████████| 581/581 [01:07<00:00,  8.64it/s]
100%|██████████| 581/581 [01:07<00:00,  8.64it/s]
100%|██████████| 581/581 [01:07<00:00,  8.64it/s]
100%|█████████▉| 580/581 [01:07<00:00,  8.77it/s]
100%|██████████| 581/581 [01:07<00:00,  8.63it/s]
 98%|█████████▊| 571/581 [01:07<00:01,  8.95it/s]
100%|██████████| 581/581 [01:07<00:00,  8.61it/s]
 99%|█████████▊| 573/581 [01:07<00:00,  9.29it/s]
 99%|█████████▉| 574/581 [01:07<00:00,  8.74it/s]
 99%|█████████▉| 575/581 [01:07<00:00,  8.68it/s]
100%|█████████▉| 579/581 [01:08<00:00,  9.10it/s][rank0]:[W421 14:31:02.247307220 ProcessGroupNCCL.cpp:1496] Warning: WARNING: destroy_process_group() was not called before program exit, which can leak resources. For more info, please see https://pytorch.org/docs/stable/distributed.html#shutdown (function operator())
100%|██████████| 581/581 [01:08<00:00,  8.47it/s]
    
Accuracy:   0.739823
Macro F1:   0.712431
Weighted F1:0.742423
ROC-AUC:    0.803304
PR-AUC:     0.662307
```





