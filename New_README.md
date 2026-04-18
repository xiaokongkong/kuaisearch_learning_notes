
模型下载失败：采用魔搭


运行 bash scripts/recall_doc2query.sh 的时候报错？

You are using the default legacy behaviour of the <class 'transformers.models.t5.tokenization_t5.T5Tokenizer'>. This is expected, and simply means that the `legacy` (previous) behavior will be used so nothing changes for you. If you want to use the new behaviour, set `legacy=False`. This should only be set if you understand what it means, and thoroughly read the reason why this was added as explained in https://github.com/huggingface/transformers/pull/24565
Downloading Model from https://www.modelscope.cn to directory: /home/work/xx/workspace/llm_projects/kuaisearch/model/google/mt5-base
[rank4]: Traceback (most recent call last):
[rank4]:   File "/home/work/xx/workspace/llm_projects/kuaisearch/recall/BM25/doc2query.py", line 207, in <module>
[rank4]:     main()
[rank4]:   File "/home/work/xx/workspace/llm_projects/kuaisearch/recall/BM25/doc2query.py", line 63, in main
[rank4]:     model = MT5ForConditionalGeneration.from_pretrained(
[rank4]:   File "/root/mambaforge/envs/llm/lib/python3.9/site-packages/transformers/modeling_utils.py", line 277, in _wrapper
[rank4]:     return func(*args, **kwargs)
[rank4]:   File "/root/mambaforge/envs/llm/lib/python3.9/site-packages/transformers/modeling_utils.py", line 5048, in from_pretrained
[rank4]:     ) = cls._load_pretrained_model(
[rank4]:   File "/root/mambaforge/envs/llm/lib/python3.9/site-packages/transformers/modeling_utils.py", line 5316, in _load_pretrained_model
[rank4]:     load_state_dict(checkpoint_files[0], map_location="meta", weights_only=weights_only).keys()
[rank4]:   File "/root/mambaforge/envs/llm/lib/python3.9/site-packages/transformers/modeling_utils.py", line 508, in load_state_dict
[rank4]:     check_torch_load_is_safe()
[rank4]:   File "/root/mambaforge/envs/llm/lib/python3.9/site-packages/transformers/utils/import_utils.py", line 1647, in check_torch_load_is_safe
[rank4]:     raise ValueError(
[rank4]: ValueError: Due to a serious vulnerability issue in `torch.load`, even with `weights_only=True`, we now require users to upgrade torch to at least v2.6 in order to use the function. This version restriction does not apply when loading files with safetensors.
[rank4]: See the vulnerability report here https://nvd.nist.gov/vuln/detail/CVE-2025-32434

关键报错：ValueError: Due to a serious vulnerability issue in torch.load, even with weights_only=True, we now require users to upgrade torch to at least v2.6
原因：HuggingFace transformers 库为了修复 CVE-2025-32434 安全漏洞，强制要求：
✅ 加载 PyTorch 模型文件（.bin/.pth）时，PyTorch 版本 ≥ 2.6
你的环境里 PyTorch 版本低于 2.6，所以加载 mt5-base 模型直接报错


解决方案：用 safetensors 格式加载模型
```py
model = MT5ForConditionalGeneration.from_pretrained(
    "google/mt5-base",
)

# =>

model = MT5ForConditionalGeneration.from_pretrained(
    "google/mt5-base",
    use_safetensors=True  # 关键：加载 safetensors 格式权重
)
```