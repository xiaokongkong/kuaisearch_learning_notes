import numpy as np
import pandas as pd
import json
from sklearn.metrics import pairwise_distances
from tqdm import tqdm
from einops import rearrange
from einops import pack
# load title embedding
data = np.load('recall/data/embeddings/item_emb_512.npy')
num, dim = data.shape
print(f"data.shape: {data.shape}")
batch = 16
clusters = [512,512,512]
datalen=512*4


def faiss_kmeans():
    import faiss  # 导入 FAISS 库，用于高效聚类和向量检索
    global data  # 使用全局变量 data（存储待聚类的原始向量，shape: [数据量, 向量维度dim]）

    codes = []  # 存储每一层聚类得到的编码（每个向量的簇中心索引）
    centroids_all = []  # 存储每一层聚类得到的簇中心

    # 遍历 clusters 列表，逐层进行 K-means 聚类（多层聚类 = 残差编码）
    for k in clusters:
        # 初始化 K-means 模型
        # d=dim: 向量维度
        # k=k: 当前层聚类的簇数量
        # niter=50: 聚类迭代次数
        # max_points_per_centroid: 限制每个簇中心对应的最大向量数
        kmeans = faiss.Kmeans(
            d=dim, k=k, niter=50, verbose=True, max_points_per_centroid=datalen
        )

        # 使用原始向量/残差向量训练 K-means 模型
        kmeans.train(data)

        # 获取当前层训练好的簇中心矩阵 shape: [k, dim]
        centroids = kmeans.centroids

        # 为每个向量查找最近的簇中心，返回距离和对应的簇中心索引
        # 取索引 labels shape: [数据量, 1]
        _, labels = kmeans.index.search(data, 1)

        # 将二维标签数组转为一维 shape: [数据量]
        labels = labels[:, 0]

        # 保存当前层的编码结果
        codes.append(labels)

        # 计算残差向量：原始向量 - 对应簇中心向量（用于下一层聚类）
        data = data - centroids[labels]

        # 保存当前层的簇中心
        centroids_all.append(centroids)

        # 打印残差向量的 shape，保持维度不变
        print(data.shape)

    # 将多层编码结果转为 numpy 数组保存
    codes = np.array(codes)

    # 打印最后一层簇中心的 shape
    print(centroids.shape)

    # 将多层编码保存到 .npy 文件
    np.save(f'recall/data/embeddings/codes_512{clusters}_{datalen}.npy', codes)

def _get_hits(query, key):
    """
    对比两组编码矩阵，找出完全相同的编码行
    Args:
        query: 待查询的编码矩阵 [B, D]
        key: 被查询的编码矩阵 [N, D]
    Returns:
        每个query是否与key完全相等的矩阵 [B, N]
    """
    # 维度扩展后逐元素对比，再对最后一维（编码维度）做全匹配判断
    return (rearrange(key, "b d -> 1 b d") == rearrange(query, "b d -> b 1 d")).all(axis=-1)

def code_check():
    """
    对聚类生成的编码进行重复检测 & 去重统计
    功能：统计每个item编码在之前出现过多少次，输出重复率
    """
    import torch
    from einops import rearrange, pack
    from tqdm import tqdm

    # 1. 加载之前聚类生成的编码文件，并转移到GPU
    codes = torch.tensor(
        np.load(f'recall/data/embeddings/codes_512{clusters}_{datalen}.npy')
    ).cuda().transpose(1, 0)  # 转置 → shape变为 [数据量num, 聚类层数]
    print(codes.shape)

    num = codes.shape[0]  # 总数据量（item数量）
    dedup_dim = []        # 存储每个编码的重复次数
    # 计算分批迭代的次数，防止OOM
    itr_codes = num // batch + 1 if num % batch else num // batch

    # 2. 逐批检查编码重复（核心逻辑）
    for i in tqdm(range(itr_codes)):
        # 当前批次的查询编码
        code_query = codes[i*batch : (i+1)*batch]
        # 之前所有批次的编码（作为被检索库）
        code_key = codes[: i*batch]

        # 第一步：在当前批次内部，找重复（只看对角线下方，避免自己匹配自己）
        is_hit = _get_hits(code_query, code_query)
        hits = torch.tril(is_hit, diagonal=-1).sum(axis=-1)  # 统计内部重复次数

        # 第二步：如果不是第一批，再和之前所有批次对比重复
        if i:
            is_hit = _get_hits(code_query, code_key)
            hits += is_hit.sum(axis=-1)  # 累加外部重复次数

        dedup_dim.append(hits)

    # 3. 把所有批次的重复次数拼接成一维数组
    dedup_dim_array = pack(dedup_dim, "*")[0]
    # 把原始编码 + 重复次数拼在一起
    corpus_ids = pack([codes, dedup_dim_array], "b *")[0]
    print(f"dedup_dim_array.shape: {dedup_dim_array.shape}, corpus_ids.shape: {corpus_ids.shape}")

    # 4. 统计重复信息（用于日志/分析）
    usage_list = []
    max_duplicates = corpus_ids[:, -1].max()  # 最大重复次数
    duplicates_rate = (corpus_ids[:, -1] > 0).sum() / corpus_ids.shape[0]  # 重复率

    # 5. 保存最终编码+重复标记文件
    torch.save(corpus_ids, 'recall/data/embeddings/item_code.pt')



if __name__ == '__main__':
    faiss_kmeans()
    code_check()
