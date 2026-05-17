"""
数据准备模块
- HVG选择（top 3000）
- 空间KNN图构建（K=10）
- 表达图构建（皮尔逊相关 + top-k稀疏化）
- 数据加载与预处理
"""

import scanpy as sc
import numpy as np
import scipy.sparse as sp
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import torch


def select_hvg(adata, n_top_genes=3000):
    """
    选择高变基因（HVG）
    Args:
        adata: AnnData对象
        n_top_genes: 保留的高变基因数量
    Returns:
        处理后的adata
    """
    print(f"选择高变基因 (top {n_top_genes})...")
    
    # 过滤低表达基因
    sc.pp.filter_genes(adata, min_counts=1)
    sc.pp.filter_cells(adata, min_counts=1)
    
    # 选择高变基因
    sc.pp.highly_variable_genes(
        adata, 
        flavor="seurat_v3", 
        layer="count" if "count" in adata.layers else None,
        n_top_genes=n_top_genes,
        subset=False
    )
    
    # 提取高变基因
    adata = adata[:, adata.var["highly_variable"] == True]
    
    # 标准化
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata)
    
    print(f"  基因数: {adata.shape[1]}")
    return adata


def build_spatial_knn_graph(coords, n_neighbors=10, self_weight=0.3):
    """
    构建空间KNN图
    Args:
        coords: (N, 2) 空间坐标
        n_neighbors: K近邻数
        self_weight: 自环权重
    Returns:
        归一化的邻接矩阵 (scipy sparse)
    """
    print(f"构建空间KNN图 (K={n_neighbors})...")
    n_spots = coords.shape[0]
    
    # 计算距离矩阵
    dist = cdist(coords, coords, "euclidean")
    
    # 转换为相似度权重
    weights = 1.0 / (dist + 1e-8)
    
    # KNN稀疏化：保留每个节点的前K个邻居
    threshold = np.sort(weights, axis=1)[:, -n_neighbors-1:-n_neighbors]
    mask = weights >= threshold
    
    # 对称化
    adj = np.zeros_like(weights)
    for i in range(n_spots):
        for j in range(n_spots):
            if mask[i, j] or mask[j, i]:
                adj[i, j] = (weights[i, j] + weights[j, i]) / 2
    
    # 移除对角线
    adj = adj * (1 - np.eye(n_spots))
    
    # 对称归一化
    adj_norm = symm_norm(adj, self_weight=self_weight)
    
    print(f"  边数: {adj_norm.nnz}")
    return adj_norm


def build_expr_graph(expr, n_neighbors=10, self_weight=0.3, n_pcs=50):
    """
    构建表达图（基于皮尔逊相关）
    Args:
        expr: (N, G) 基因表达矩阵
        n_neighbors: 保留的邻居数
        self_weight: 自环权重
        n_pcs: PCA降维维度
    Returns:
        归一化的邻接矩阵
    """
    print(f"构建表达图 (K={n_neighbors}, PCA={n_pcs})...")
    n_spots = expr.shape[0]
    
    # PCA降维
    if expr.shape[1] > n_pcs:
        expr_pca = PCA(n_components=n_pcs, random_state=0).fit_transform(expr)
    else:
        expr_pca = expr
    
    # 计算皮尔逊相关矩阵
    expr_centered = expr_pca - expr_pca.mean(axis=0, keepdims=True)
    corr = np.corrcoef(expr_centered)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    
    # KNN稀疏化
    threshold = np.sort(corr, axis=1)[:, -n_neighbors-1:-n_neighbors]
    mask = corr >= threshold
    
    # 对称化
    adj = np.zeros_like(corr)
    for i in range(n_spots):
        for j in range(n_spots):
            if mask[i, j] or mask[j, i]:
                adj[i, j] = (corr[i, j] + corr[j, i]) / 2
    
    # 移除对角线
    adj = adj * (1 - np.eye(n_spots))
    
    # 阈值过滤（去除负相关）
    adj[adj < 0.1] = 0
    
    # 对称归一化
    adj_norm = symm_norm(adj, self_weight=self_weight)
    
    print(f"  边数: {adj_norm.nnz}")
    return adj_norm


def symm_norm(adj, self_weight=0.3, eps=1e-8):
    """
    对称归一化: D^{-1/2} A D^{-1/2}
    Args:
        adj: 邻接矩阵
        self_weight: 自环权重
        eps: 防止除零
    Returns:
        归一化的稀疏邻接矩阵
    """
    # 添加自环
    adj = adj + self_weight * np.eye(adj.shape[0])
    
    # 度矩阵
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = np.diag(d_inv_sqrt)
    
    # 对称归一化
    adj_normalized = d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
    
    return sp.coo_matrix(adj_normalized)


def load_dlpfc_sample(sample_id, data_dir="data"):
    """
    加载单个DLPFC样本的完整数据
    Args:
        sample_id: 样本ID (如 "151507")
        data_dir: 数据目录
    Returns:
        dict: {
            'adata': AnnData对象,
            'patches': numpy数组,
            'masks': numpy数组,
            'A_spa': 稀疏邻接矩阵,
            'A_expr': 稀疏邻接矩阵,
        }
    """
    print(f"\n{'='*50}")
    print(f"加载样本: {sample_id}")
    print(f"{'='*50}")
    
    # 加载h5ad
    h5ad_path = f"{data_dir}/raw/{sample_id}.h5ad"
    adata = sc.read_h5ad(h5ad_path)
    print(f"  原始数据: {adata.shape}")
    
    # 选择HVG
    adata = select_hvg(adata, n_top_genes=3000)
    
    # 加载预处理结果
    patches_path = f"{data_dir}/preprocessed/{sample_id}/patches.npy"
    masks_path = f"{data_dir}/preprocessed/{sample_id}/masks.npy"
    
    patches = np.load(patches_path)
    masks = np.load(masks_path)
    print(f"  patches: {patches.shape}")
    print(f"  masks: {masks.shape}, 组织占比: {masks.mean():.2%}")
    
    # 构建空间图
    coords = adata.obsm["spatial"]
    A_spa = build_spatial_knn_graph(coords, n_neighbors=10)
    
    # 构建表达图
    A_expr = build_expr_graph(adata.X, n_neighbors=10, n_pcs=50)
    
    return {
        'adata': adata,
        'patches': patches,
        'masks': masks,
        'A_spa': A_spa,
        'A_expr': A_expr,
    }


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """将scipy稀疏矩阵转换为PyTorch稀疏张量"""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64)
    )
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)


if __name__ == "__main__":
    # 测试数据加载
    sample_id = "151507"
    data = load_dlpfc_sample(sample_id)
    
    print("\n数据加载测试:")
    print(f"  基因表达: {data['adata'].X.shape}")
    print(f"  空间坐标: {data['adata'].obsm['spatial'].shape}")
    print(f"  patches: {data['patches'].shape}")
    print(f"  masks: {data['masks'].shape}")
    print(f"  A_spa: {data['A_spa'].shape}, nnz={data['A_spa'].nnz}")
    print(f"  A_expr: {data['A_expr'].shape}, nnz={data['A_expr'].nnz}")
    
    # 转换为PyTorch格式
    A_spa_torch = sparse_mx_to_torch_sparse_tensor(data['A_spa'])
    A_expr_torch = sparse_mx_to_torch_sparse_tensor(data['A_expr'])
    print(f"\nPyTorch稀疏张量:")
    print(f"  A_spa: {A_spa_torch.shape}")
    print(f"  A_expr: {A_expr_torch.shape}")
