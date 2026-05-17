"""
DLPFC H&E 图像预处理 Pipeline
- 从 h5ad 读取空间坐标并转换为像素坐标
- 加载全分辨率 TIF 图像，按 spot 切分 224x224 RGB patches
- 使用 HSV-S 通道 + Otsu 阈值生成组织掩码
- 支持 12 个 DLPFC 样本批量处理
"""

import scanpy as sc
import numpy as np
from PIL import Image
from skimage import filters, morphology
from skimage.color import rgb2hsv
import os
import time

# ── 配置 ──────────────────────────────────────────────────────
DATA_DIR = "data/raw"
OUTPUT_DIR = "data/preprocessed"
PATCH_SIZE = 224
SAMPLE_IDS = [
    "151507", "151508", "151509", "151510",
    "151669", "151670", "151671", "151672",
    "151673", "151674", "151675", "151676",
]

# 允许 PIL 打开超大图像
Image.MAX_IMAGE_PIXELS = None


def get_pixel_coords(adata):
    """从 h5ad 提取空间坐标并转换为全分辨率像素坐标"""
    coords = adata.obsm["spatial"].copy()  # (N, 2) [x, y]

    lib_id = list(adata.uns["spatial"].keys())[0]
    sf = adata.uns["spatial"][lib_id]["scalefactors"]
    img_hires = adata.uns["spatial"][lib_id]["images"]["hires"]
    hires_scale = sf["tissue_hires_scalef"]

    # 自动检测坐标单位
    expected_fullres_size = img_hires.shape[0] / hires_scale  # ~13333
    coord_max = coords.max(axis=0).max()

    if coord_max > expected_fullres_size * 1.5:
        # 坐标单位是微米，需要转换
        coords = coords * hires_scale
        print("  检测到微米坐标，已转换为 hires 像素")
    else:
        print("  检测到全分辨率像素坐标，无需转换")

    return coords  # (N, 2) 全分辨率像素坐标 [x_col, y_row]


def extract_patches(image_array, pixel_coords, patch_size):
    """
    从全分辨率图像中提取 patches
    image_array: (H, W, 3) uint8 RGB
    pixel_coords: (N, 2) [x_col, y_row]
    返回: (N, patch_size, patch_size, 3) uint8 RGB
    """
    H, W = image_array.shape[:2]
    half = patch_size // 2
    patches = np.empty((len(pixel_coords), patch_size, patch_size, 3), dtype=np.uint8)

    for i, (x, y) in enumerate(pixel_coords):
        x_min, x_max = int(x) - half, int(x) + half
        y_min, y_max = int(y) - half, int(y) + half

        # 计算边界 padding
        pad_left = max(0, -x_min)
        pad_right = max(0, x_max - W)
        pad_top = max(0, -y_min)
        pad_bottom = max(0, y_max - H)

        # 裁剪有效区域
        x1, x2 = max(0, x_min), min(W, x_max)
        y1, y2 = max(0, y_min), min(H, y_max)

        patch = image_array[y1:y2, x1:x2].copy()

        # reflect padding 处理越界
        if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
            patch = np.pad(
                patch,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="reflect",
            )

        patches[i] = patch

        if (i + 1) % 1000 == 0:
            print(f"    已处理 {i+1}/{len(pixel_coords)} patches")

    return patches


def generate_masks(patches):
    """
    生成组织掩码
    patches: (N, 224, 224, 3) uint8 RGB
    返回: (N, 224, 224) uint8 二值掩码 (1=组织, 0=背景)
    """
    masks = np.empty(patches.shape[:3], dtype=np.uint8)

    for i, patch in enumerate(patches):
        # 转 HSV，取 S 通道（保留 H&E 染色对比度）
        hsv = rgb2hsv(patch)
        s_channel = hsv[:, :, 1]  # Saturation

        # Otsu 阈值分割
        thresh = filters.threshold_otsu(s_channel)
        mask = (s_channel > thresh).astype(np.uint8)

        # 形态学开运算去噪
        mask = morphology.opening(mask, morphology.disk(2))

        masks[i] = mask

        if (i + 1) % 1000 == 0:
            print(f"    已生成 {i+1}/{len(patches)} masks")

    return masks


def process_sample(sample_id):
    """处理单个样本的完整流程"""
    print(f"\n{'='*50}")
    print(f"处理样本: {sample_id}")
    print(f"{'='*50}")

    h5ad_path = os.path.join(DATA_DIR, f"{sample_id}.h5ad")
    tif_path = os.path.join(DATA_DIR, f"{sample_id}_full_image.tif")
    out_dir = os.path.join(OUTPUT_DIR, sample_id)
    os.makedirs(out_dir, exist_ok=True)

    # 1. 读取 h5ad，获取坐标
    print("[1/4] 读取 h5ad 文件...")
    adata = sc.read_h5ad(h5ad_path)
    pixel_coords = get_pixel_coords(adata)
    n_spots = len(pixel_coords)
    print(
        f"  共 {n_spots} spots，坐标范围: "
        f"x[{pixel_coords[:,0].min():.0f},{pixel_coords[:,0].max():.0f}] "
        f"y[{pixel_coords[:,1].min():.0f},{pixel_coords[:,1].max():.0f}]"
    )

    # 2. 读取 H&E 全分辨率图像
    print(f"[2/4] 读取 H&E 图像 ({tif_path})...")
    t0 = time.time()
    image = Image.open(tif_path)
    image_array = np.array(image.convert("RGB"))  # (H, W, 3) uint8
    image.close()
    print(f"  图像尺寸: {image_array.shape}，耗时 {time.time()-t0:.1f}s")

    # 3. 切分 patches
    print(f"[3/4] 切分 patches ({PATCH_SIZE}x{PATCH_SIZE})...")
    t0 = time.time()
    patches = extract_patches(image_array, pixel_coords, PATCH_SIZE)
    print(f"  patches shape: {patches.shape}，耗时 {time.time()-t0:.1f}s")
    del image_array  # 释放大图内存

    # 4. 生成组织掩码
    print("[4/4] 生成组织掩码...")
    t0 = time.time()
    masks = generate_masks(patches)
    print(
        f"  masks shape: {masks.shape}，组织占比: {masks.mean():.2%}，"
        f"耗时 {time.time()-t0:.1f}s"
    )

    # 保存结果
    np.save(os.path.join(out_dir, "patches.npy"), patches)
    np.save(os.path.join(out_dir, "masks.npy"), masks)
    print(f"  [OK] 结果已保存到: {out_dir}/")

    return patches, masks


def main():
    print("=" * 60)
    print("DLPFC H&E 图像预处理 Pipeline")
    print(f"样本数: {len(SAMPLE_IDS)}")
    print(f"Patch 尺寸: {PATCH_SIZE}x{PATCH_SIZE}")
    print("=" * 60)

    total_t0 = time.time()
    success_count = 0

    for sid in SAMPLE_IDS:
        try:
            process_sample(sid)
            success_count += 1
        except Exception as e:
            print(f"[FAIL] 样本 {sid} 处理失败: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"全部样本处理完成！成功: {success_count}/{len(SAMPLE_IDS)}")
    print(f"总耗时: {time.time()-total_t0:.1f}s")
    print(f"输出目录: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
