"""
基因表达数据预处理脚本
========================

预处理流程：
1. 过滤低表达基因 (min_cells)
2. 过滤低质量细胞 (min_genes)  
3. 计算线粒体比例
4. 保留高变基因 (HVG)
5. Library Size 标准化
6. Log 转换
7. Z-Score 标准化
8. PCA 降维

使用方法：
    python preprocess_expression.py
"""

import os
import scanpy as sc
import scipy.sparse as sparse
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

# ==================== 配置参数 ====================
SEED = 42
np.random.seed(SEED)

RAW_DATA_DIR = r"C:\Users\13617\PycharmProjects\sp_CLUE\data\raw"
OUTPUT_DIR = r"C:\Users\13617\PycharmProjects\sp_CLUE\data\expression_preprocessed"

# 过滤参数
MIN_CELLS = 3          # 基因必须在至少 3 个细胞中表达
MIN_GENES = 100        # 每个细胞至少表达 100 个基因
MT_PERCENT_MAX = 20    # 线粒体基因比例不超过 20%

# 特征选择
HVG_NUMBER = 3000      # 保留 3000 个高变基因

# 降维参数
N_PCA = 200            # PCA 降维到 200 维


def preprocess_single_sample(adata_raw, sample_name):
    """
    单样本预处理
    
    Parameters:
    -----------
    adata_raw : AnnData
        原始数据
    sample_name : str
        样本名称
        
    Returns:
    --------
    adata : AnnData - 预处理后的数据
    pca : PCA - 训练好的 PCA 模型
    """
    print(f"\n{'='*50}")
    print(f"处理样本: {sample_name}")
    print(f"{'='*50}")
    
    adata = adata_raw.copy()
    adata.var_names_make_unique()
    
    # 记录原始数据信息
    n_cells_raw = adata.n_obs
    n_genes_raw = adata.n_vars
    print(f"原始数据: {n_cells_raw} cells × {n_genes_raw} genes")
    
    # ========== Step 1: 过滤低表达基因 ==========
    print(f"\n[Step 1] 过滤低表达基因 (min_cells={MIN_CELLS})...")
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    print(f"  → 剩余基因: {adata.n_vars}")
    
    # ========== Step 2: 过滤低质量细胞 ==========
    print(f"\n[Step 2] 过滤低质量细胞 (min_genes={MIN_GENES})...")
    sc.pp.filter_cells(adata, min_genes=MIN_GENES)
    print(f"  → 剩余细胞: {adata.n_obs}")
    
    # ========== Step 3: 计算线粒体比例 ==========
    print(f"\n[Step 3] 计算线粒体基因比例...")
    mitochondrial_genes = adata.var_names.str.startswith('MT-')
    n_mt_genes = mitochondrial_genes.sum()
    print(f"  → 线粒体基因数: {n_mt_genes}")
    
    # 计算每个细胞的线粒体比例
    if sparse.issparse(adata.X):
        mt_counts = np.array(adata.X[:, mitochondrial_genes].sum(axis=1)).flatten()
    else:
        mt_counts = adata.X[:, mitochondrial_genes].sum(axis=1)
    
    total_counts = np.array(adata.X.sum(axis=1)).flatten()
    adata.obs['percent_mt'] = mt_counts / total_counts * 100
    
    print(f"  → 平均线粒体比例: {adata.obs['percent_mt'].mean():.2f}%")
    
    # 过滤高线粒体比例的细胞
    adata = adata[adata.obs['percent_mt'] < MT_PERCENT_MAX, :].copy()
    print(f"  → 过滤后细胞数: {adata.n_obs}")
    
    # ========== Step 4: 保存计数数据 ==========
    print(f"\n[Step 4] 保存原始计数...")
    adata.layers['counts'] = adata.X.copy()
    
    # ========== Step 5: Library Size 标准化 ==========
    print(f"\n[Step 5] Library Size 标准化 (target_sum=1e4)...")
    sc.pp.normalize_total(adata, target_sum=1e4)
    print(f"  → 标准化完成")
    
    # ========== Step 6: Log 转换 ==========
    print(f"\n[Step 6] Log 转换 (log1p)...")
    sc.pp.log1p(adata)
    print(f"  → Log 转换完成")
    
    # ========== Step 7: 选择高变基因 ==========
    print(f"\n[Step 7] 选择 {HVG_NUMBER} 个高变基因 (HVG)...")
    
    # 使用 scanpy 的 HVG 函数
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=HVG_NUMBER,
        flavor='seurat'  # 使用 Seurat 方法
    )
    
    # 标记 HVG
    n_hvg = adata.var['highly_variable'].sum()
    print(f"  → 选择了 {n_hvg} 个 HVG")
    
    # 子集化数据，只保留 HVG
    adata = adata[:, adata.var['highly_variable']].copy()
    print(f"  → 子集化后: {adata.n_vars} genes")
    
    # ========== Step 8: Z-Score 标准化 ==========
    print(f"\n[Step 8] Z-Score 标准化 (max_value=None)...")
    sc.pp.scale(adata, max_value=None)
    print(f"  → 标准化完成")
    
    # ========== Step 9: PCA 降维 ==========
    print(f"\n[Step 9] PCA 降维 (n_components={N_PCA})...")
    
    X = adata.X.toarray() if sparse.issparse(adata.X) else adata.X
    n_pca_actual = min(N_PCA, X.shape[0] - 1, X.shape[1])
    
    pca = PCA(n_components=n_pca_actual, random_state=SEED)
    X_pca = pca.fit_transform(X)
    
    # 保存 PCA 结果
    adata.obsm['X_pca'] = X_pca
    adata.varm['PCs'] = pca.components_.T
    adata.uns['pca_variance'] = pca.explained_variance_
    adata.uns['pca_variance_ratio'] = pca.explained_variance_ratio_
    
    var_explained = pca.explained_variance_ratio_.sum() * 100
    print(f"  → PCA 维度: {X_pca.shape}")
    print(f"  → 累计解释方差: {var_explained:.2f}%")
    
    # ========== 汇总 ==========
    print(f"\n{'='*50}")
    print(f"预处理完成!")
    print(f"  原始: {n_cells_raw} cells × {n_genes_raw} genes")
    print(f"  处理后: {adata.n_obs} cells × {adata.n_vars} genes")
    print(f"  PCA: {n_pca_actual} dimensions")
    print(f"  累计方差解释: {var_explained:.2f}%")
    print(f"{'='*50}")
    
    return adata, pca


def save_results(adata, pca, sample_name):
    """保存预处理结果"""
    
    sample_dir = os.path.join(OUTPUT_DIR, sample_name)
    os.makedirs(sample_dir, exist_ok=True)
    
    # 1. 保存完整 AnnData
    adata_file = os.path.join(sample_dir, "adata.h5ad")
    adata.write_h5ad(adata_file)
    print(f"[OK] Saved: {adata_file}")
    
    # 2. 保存 PCA 嵌入
    pca_file = os.path.join(sample_dir, "X_pca.npy")
    np.save(pca_file, adata.obsm['X_pca'])
    print(f"[OK] Saved: {pca_file}")
    
    # 3. 保存 HVG 基因列表
    hvg_genes = adata.var_names[adata.var['highly_variable']].tolist()
    genes_file = os.path.join(sample_dir, "hvg_genes.txt")
    with open(genes_file, 'w') as f:
        f.write('\n'.join(hvg_genes))
    print(f"[OK] Saved: {genes_file}")
    
    # 4. 保存元数据
    metadata = {
        'sample_name': sample_name,
        'n_cells_filtered': int(adata.n_obs),
        'n_genes_hvg': int(adata.n_vars),
        'n_pca': int(adata.obsm['X_pca'].shape[1]),
        'variance_explained': float(adata.uns['pca_variance_ratio'].sum()),
        'min_cells': MIN_CELLS,
        'min_genes': MIN_GENES,
        'hvg_number': HVG_NUMBER,
    }
    metadata_df = pd.DataFrame([metadata])
    metadata_file = os.path.join(sample_dir, "metadata.csv")
    metadata_df.to_csv(metadata_file, index=False)
    print(f"[OK] Saved: {metadata_file}")


def main():
    """主函数"""
    
    print("=" * 60)
    print("基因表达数据预处理")
    print("=" * 60)
    
    print(f"\n参数设置:")
    print(f"  原始数据目录: {RAW_DATA_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  最小基因表达细胞数: {MIN_CELLS}")
    print(f"  最小基因表达数: {MIN_GENES}")
    print(f"  最大线粒体比例: {MT_PERCENT_MAX}%")
    print(f"  HVG 数量: {HVG_NUMBER}")
    print(f"  PCA 维度: {N_PCA}")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 获取所有样本
    samples = sorted([
        f.replace('.h5ad', '') 
        for f in os.listdir(RAW_DATA_DIR) 
        if f.endswith('.h5ad')
    ])
    
    print(f"\n找到 {len(samples)} 个样本:")
    for s in samples:
        print(f"  - {s}")
    
    # 处理每个样本
    results = []
    for sample_name in samples:
        raw_file = os.path.join(RAW_DATA_DIR, f"{sample_name}.h5ad")
        
        if not os.path.exists(raw_file):
            print(f"\nSkip {sample_name}: file not found")
            continue
        
        try:
            # 读取数据
            adata_raw = sc.read_h5ad(raw_file)
            
            # 预处理
            adata, pca = preprocess_single_sample(adata_raw, sample_name)
            
            # 保存结果
            save_results(adata, pca, sample_name)
            
            results.append({
                'sample': sample_name,
                'cells': adata.n_obs,
                'genes': adata.n_vars,
                'pca': adata.obsm['X_pca'].shape[1],
                'var': f"{adata.uns['pca_variance_ratio'].sum()*100:.1f}%"
            })
            
        except Exception as e:
            print(f"\n[ERROR] {sample_name}: {e}")
            import traceback
            traceback.print_exc()
    
    # 打印汇总
    print("\n" + "=" * 60)
    print("处理结果汇总")
    print("=" * 60)
    print(f"{'样本':<12} {'细胞数':<10} {'HVG数':<10} {'PCA维':<8} {'方差%':<8}")
    print("-" * 60)
    for r in results:
        print(f"{r['sample']:<12} {r['cells']:<10} {r['genes']:<10} {r['pca']:<8} {r['var']:<8}")
    
    print(f"\n所有结果已保存至: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
