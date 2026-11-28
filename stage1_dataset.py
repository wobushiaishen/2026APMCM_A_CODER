# -*- coding: utf-8 -*-
"""
阶段1：洪水遥感图像数据预处理与数据集构建
================================================
依赖库（请先安装）：
    pip install numpy rasterio scipy scikit-image torch tqdm pandas bm3d

本版修复清单：
    【修复-致命】bm3d_filter 内 denoise_bm3d 未定义（NameError）
                 文件顶部已 `import bm3d`，但函数内仍调用旧名 denoise_bm3d。
                 现改为 bm3d.bm3d(arr, sigma_psd)，与所用包 API 对齐。
    【修复-致命】CSV 读回时 image_id 被 pandas 推断为 int64
                 主流程 common_ids 为字符串 '1002'，list_tif_files 的 key 也是字符串，
                 但 pd.read_csv 把纯数字列读成 int64 -> 1002 not in {'1002': ...}
                 现 read_csv 指定 dtype={'image_id': str} 并 .astype(str)，
                 同时保住前导零（'0100' 不会被截成 '100'）。
    【加固】load_split() / _load_preprocessed_image() /
            get_permanent_water_mask() / get_landcover_index() 统一 str 化

历史修复清单（致命 / 严重级）：
    【修复-致命】单图加载与主流程光学归一化口径不一致 -> 共用 _process_single_image
    【修复-严重】原始DN极值未被单图加载复用 -> 持久化于 assumptions + load_rgb_raw_range()
    【修复-严重】set_seed 可复现性不完整 -> 补 PYTHONHASHSEED / cudnn 确定性
    【修复-严重】BM3D 逐图 min-max 导致去噪强度漂移 -> 固定全局dB值域[-30,0]归一化
    【修复-严重】滑窗丢弃图像边缘像素 -> 末行/末列追加patch（USE_EDGE_PATCHES开关）

对外接口（保持不变）：
    CHANNEL_NAMES, FloodDataset, build_datasets, load_stats, load_split,
    get_permanent_water_mask, get_landcover_index, load_rgb_raw_range, USE_EDGE_PATCHES
"""

import os
import json
import random
import warnings
from collections import OrderedDict
import re
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
from scipy.ndimage import uniform_filter
import bm3d

from tqdm import tqdm

import torch
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")

# ============================================================
# 0. 全局默认参数（全部写死，保证可复现）
# ============================================================
SEED = 42

PRE_OPTICAL_DIR = r'./data/attachment1/pre-disaster optical images'
POST_SAR_DIR    = r'./data/attachment1/post-disaster SAR images'
LABEL_DIR       = r'./data/attachment1/label information'
INTERMEDIATE_DIR = r'./intermediate_results'

SPLIT_CSV            = os.path.join(INTERMEDIATE_DIR, 'stage1_train_val_split.csv')
STATS_LEE_NPY        = os.path.join(INTERMEDIATE_DIR, 'stage1_stats_lee.npy')
STATS_BM3D_NPY       = os.path.join(INTERMEDIATE_DIR, 'stage1_stats_bm3d.npy')
RGB_DIST_BM3D_NPY    = os.path.join(INTERMEDIATE_DIR, 'stage1_rgb_dist_01_bm3d.npy')
SAR_DIST_BM3D_NPY    = os.path.join(INTERMEDIATE_DIR, 'stage1_sar_dist_db_bm3d.npy')
TRAIN_CH_DIST_BM3D   = os.path.join(INTERMEDIATE_DIR, 'stage1_train_channel_dist_bm3d.npy')
PERM_WATER_DIR       = os.path.join(INTERMEDIATE_DIR, 'stage1_permanent_water_mask')
LANDCOVER_DIR        = os.path.join(INTERMEDIATE_DIR, 'stage1_landcover_index')
TEXTURE_DIR          = os.path.join(INTERMEDIATE_DIR, 'stage1_texture_var_contrast')
ASSUMPTIONS_JSON     = os.path.join(INTERMEDIATE_DIR, 'stage1_assumptions.json')

SAR_DB_MIN      = -30.0
LEE_WIN         = 7
LEE_ENL         = 4.0
BM3D_SIGMA      = 2.5
TEXTURE_WIN     = 5

NDWI_PERM_THRESHOLD = 0.2

LABEL_BG, LABEL_WATER = 0, 1

PATCH_SIZE = 256
PATCH_STRIDE = 128
TRAIN_RATIO = 0.7

# 【修复-严重】滑窗口径开关：是否补全末行/末列patch，使边缘像素参与训练
#   True  : 本版默认，末行/末列追加 H-PATCH_SIZE / W-PATCH_SIZE 的patch
#   False : 严格回到方案第2条"边缘不足256x256的区域直接丢弃"
USE_EDGE_PATCHES = True

CHANNEL_NAMES = [
    'pre_optical_R', 'pre_optical_G', 'pre_optical_B',
    'post_sar_db',
    'NDWI', 'GLI', 'MNDWI',
    'sar_texture_mean'
]
N_CHANNELS = len(CHANNEL_NAMES)

GLI_VEG_THRESHOLD   = 0.3
GLI_CROP_THRESHOLD  = 0.1
RGB_BRIGHT_THRESHOLD = 0.6


# ============================================================
# 1. 工具函数
# ============================================================
def set_seed(seed=SEED):
    """
    全局固定随机种子，保证数据划分、模型初始化、预处理完全可复现

    【修复-严重】补全 PYTHONHASHSEED 与 cudnn 确定性开关
    提示：os.environ 在解释器启动后设置仅对子进程生效，
         若需对当前进程完全生效，请在启动前设置：
         Linux/Mac: export PYTHONHASHSEED=42
         Windows  : set PYTHONHASHSEED=42
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dirs():
    for d in [INTERMEDIATE_DIR, PERM_WATER_DIR, LANDCOVER_DIR, TEXTURE_DIR]:
        os.makedirs(d, exist_ok=True)


def list_tif_files(directory):
    """
    列出目录下所有tif，返回 {image_id: path}
    image_id 统一为文件名末尾数字串的 **字符串** 形式（如 '1002'）
    """
    result = OrderedDict()
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"目录不存在: {directory}")
    for fn in sorted(os.listdir(directory)):
        if fn.lower().endswith(('.tif', '.tiff')):
            stem = os.path.splitext(fn)[0]
            m = re.search(r'(\d+)$', stem)
            if m is None:
                print(f"[警告] 无法从文件名提取数字ID，跳过: {fn}")
                continue
            # 【修复-致命】强制 str，防止后续与CSV读回的int类型比较失败
            image_id = str(m.group(1))
            if image_id in result:
                print(f"[警告] 目录 {directory} 中数字ID重复: {image_id}，后者覆盖前者")
            result[image_id] = os.path.join(directory, fn)
    return result


def validate_inputs(pre_files, sar_files, lbl_files):
    """三源文件名一致性校验，明确提示缺失文件"""
    pre_ids = set(pre_files.keys())
    sar_ids = set(sar_files.keys())
    lbl_ids = set(lbl_files.keys())

    common = pre_ids & sar_ids & lbl_ids
    if len(common) == 0:
        raise RuntimeError(
            f"三个目录无任何同名文件！\n"
            f"  光学: {len(pre_ids)} 个\n"
            f"  SAR : {len(sar_ids)} 个\n"
            f"  标签: {len(lbl_ids)} 个\n"
            f"请检查文件名是否一一对应。"
        )

    missing_sar = pre_ids - sar_ids
    missing_pre = sar_ids - pre_ids
    missing_lbl = (pre_ids | sar_ids) - lbl_ids

    if missing_sar:
        print(f"[警告] 以下光学影像缺少对应SAR: {sorted(missing_sar)[:10]}"
              f"{' ...' if len(missing_sar) > 10 else ''}")
    if missing_pre:
        print(f"[警告] 以下SAR影像缺少对应光学: {sorted(missing_pre)[:10]}"
              f"{' ...' if len(missing_pre) > 10 else ''}")
    if missing_lbl:
        print(f"[警告] 以下影像缺少对应标签: {sorted(missing_lbl)[:10]}"
              f"{' ...' if len(missing_lbl) > 10 else ''}")

    print(f"[阶段1] 有效匹配 {len(common)} 组影像")
    return sorted(common)


def read_tif(path):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        profile = src.profile.copy()
        nodata = src.nodata
    return arr, profile, nodata


def build_nodata_mask(arr, nodata):
    if nodata is not None:
        valid = ~np.all(arr == nodata, axis=0) if arr.ndim == 3 else (arr != nodata)
    else:
        valid = ~np.all(arr == 0, axis=0) if arr.ndim == 3 else (arr != 0)
    return valid.astype(bool)


def align_to_reference(src_arr, src_profile, ref_profile, is_label=False):
    resampling = Resampling.nearest if is_label else Resampling.bilinear
    n_band = src_arr.shape[0]
    dst = np.zeros((n_band, ref_profile['height'], ref_profile['width']), dtype=np.float32)
    for b in range(n_band):
        reproject(
            source=src_arr[b],
            destination=dst[b],
            src_transform=src_profile['transform'],
            src_crs=src_profile['crs'],
            dst_transform=ref_profile['transform'],
            dst_crs=ref_profile['crs'],
            resampling=resampling,
        )
    return dst


# ============================================================
# 2. SAR 处理
# ============================================================
def sar_to_db(arr, valid_mask):
    out = arr.copy()
    out[out <= 0] = 1e-10
    out = 10.0 * np.log10(out)
    out = np.maximum(out, SAR_DB_MIN)
    out[~valid_mask] = SAR_DB_MIN
    return out


def lee_filter(img, win=LEE_WIN, enl=LEE_ENL):
    """
    Lee滤波（单通道2D）
    按方案第5条在dB域执行（标准Lee通常在线性域，此处遵循方案既定顺序）
    """
    img = img.astype(np.float64)
    mean = uniform_filter(img, size=win, mode='reflect')
    mean_sq = uniform_filter(img * img, size=win, mode='reflect')
    var = np.maximum(mean_sq - mean * mean, 0.0)
    noise_var = (mean ** 2) / enl
    k = var / (var + noise_var + 1e-12)
    out = mean + k * (img - mean)
    return out.astype(np.float32)


def bm3d_filter(img, sigma=BM3D_SIGMA):
    """
    BM3D 滤波（dB域，单通道2D）

    【修复-致命】原代码调用 denoise_bm3d(...)，但模块内只 import 了 bm3d 包，
    该名字不存在 -> NameError。现改为调用 bm3d.bm3d(arr, sigma_psd)，
    与顶部 `import bm3d` 一致。

    【修复-严重】原实现用逐图 min/max 做归一化，导致 sigma/rng 随影像动态范围
    变化，同一地物在不同影像中被不同程度平滑，去噪口径不可控。
    现固定使用全局dB值域 [SAR_DB_MIN, 0] 归一化，使全部影像
    归一化后噪声强度 sigma/rng 完全一致。

    越界保护：强散射体 dB>0（线性值>1）在归一化时被 clamp 到 1.0，
    去噪后对这些越界像素还原原值，避免强回波信息丢失。

    注：bm3d 包的 sigma_psd 需与输入图像同尺度；输入已归一化到[0,1]，
        故 sigma 同步除以 rng。
    """
    vmin, vmax = SAR_DB_MIN, 0.0
    rng = max(vmax - vmin, 1e-8)
    norm = np.clip((img - vmin) / rng, 0.0, 1.0)

    # 【修复-致命】使用 bm3d 包 API，替代未定义的 denoise_bm3d
    arr_in = np.ascontiguousarray(norm, dtype=np.float64)
    sigma_psd = float(sigma / rng)
    den = bm3d.bm3d(arr_in, sigma_psd)
    den = np.asarray(den, dtype=np.float32)

    out = den * rng + vmin
    outside = (img < vmin) | (img > vmax)
    out[outside] = img[outside]
    return out.astype(np.float32)


def sar_texture(img, win=TEXTURE_WIN):
    img = img.astype(np.float64)
    mean = uniform_filter(img, size=win, mode='reflect')
    mean_sq = uniform_filter(img * img, size=win, mode='reflect')
    var = np.maximum(mean_sq - mean * mean, 0.0)
    contrast = np.sqrt(var)
    return mean.astype(np.float32), var.astype(np.float32), contrast.astype(np.float32)


# ============================================================
# 3. 光学处理
# ============================================================
def compute_indices(rgb_01):
    """
    输入 rgb_01: [3,H,W] 已min-max到[0,1]
    返回 NDWI, GLI, MNDWI 各 [H,W]

    命名说明：本处 ndwi 为基于可见光波段的近似水体指数 (G-R)/(G+R)，
    因输入仅RGB三通道、无NIR波段，非标准NDWI (G-NIR)/(G+NIR)。
    函数名保留 ndwi 以兼容阶段2接口，论文中表述为"可见光近似水体指数"。
    """
    R, G, B = rgb_01[0], rgb_01[1], rgb_01[2]
    eps = 1e-8
    ndwi  = (G - R) / (G + R + eps)
    gli   = (2 * G - R - B) / (2 * G + R + B + eps)
    mndwi = (G - B) / (G + B + eps)
    return ndwi.astype(np.float32), gli.astype(np.float32), mndwi.astype(np.float32)


# ============================================================
# 4. 标准化参数拟合
# ============================================================
def fit_minmax_zscore(values, valid_mask):
    v = values[valid_mask]
    if v.size == 0:
        return dict(min=0.0, max=1.0, mean=0.0, std=1.0)
    vmin, vmax = float(v.min()), float(v.max())
    rng = max(vmax - vmin, 1e-8)
    norm = (v - vmin) / rng
    mean, std = float(norm.mean()), float(norm.std())
    if std < 1e-8:
        std = 1.0
    return dict(min=vmin, max=vmax, mean=mean, std=std)


def apply_minmax_zscore(values, stats):
    rng = max(stats['max'] - stats['min'], 1e-8)
    norm = (values - stats['min']) / rng
    return (norm - stats['mean']) / stats['std']


def compute_percentiles(values, valid_mask, step=1):
    v = values[valid_mask]
    if v.size == 0:
        return np.zeros(99, dtype=np.float32)
    qs = np.arange(1, 100, step)
    return np.percentile(v, qs).astype(np.float32)


# ============================================================
# 5. 单图预处理核心（主流程与单图加载共用，保证口径唯一）
# ============================================================
def _process_single_image(image_id, pre_path, sar_path, lbl_path,
                          filter_method, rgb_raw_min, rgb_raw_max,
                          stats=None, return_raw=False):
    """
    【修复-致命 / 严重】单图预处理核心函数
    主流程 preprocess_all 与单图加载 _load_preprocessed_image 共用本函数，
    从架构上杜绝"训练/推理归一化口径分叉"。

    光学归一化严格两步：
        ① 用训练集原始DN极值 rgb_raw_min / rgb_raw_max 归一化到 [0,1]
        ② 用训练集 stats 做 min-max + z-score

    参数:
        rgb_raw_min / rgb_raw_max : 训练集原始DN极值 [3]
        stats    : 提供则直接做z-score；None 时仅返回原始尺度通道
        return_raw : True 返回原始尺度通道（供拟合stats，不做z-score）
    返回 dict:
        raw_channels, label, valid_mask, profile, tex_var, tex_contrast,
        rgb01, ndwi, gli, mndwi, opt_raw, (image8 当 return_raw=False)
    """
    # ---- 标签（作为配准基准） ----
    lbl_arr, lbl_profile, _ = read_tif(lbl_path)
    lbl = lbl_arr[0] if lbl_arr.ndim == 3 else lbl_arr
    lbl_bin = np.where(lbl > 0, LABEL_WATER, LABEL_BG).astype(np.uint8)
    ref_profile = lbl_profile

    # ---- 光学 ----
    opt_arr, opt_profile, opt_nodata = read_tif(pre_path)
    opt_arr = align_to_reference(opt_arr, opt_profile, ref_profile, is_label=False)
    opt_valid = build_nodata_mask(opt_arr, opt_nodata)

    # ---- SAR ----
    sar_arr, sar_profile, sar_nodata = read_tif(sar_path)
    sar_arr = align_to_reference(sar_arr, sar_profile, ref_profile, is_label=False)
    sar_valid = build_nodata_mask(sar_arr, sar_nodata)

    valid_mask = opt_valid & sar_valid & (lbl >= 0)

    # ---- 光学第一步归一化：训练集原始DN极值 -> [0,1] ----
    rgb01 = np.zeros_like(opt_arr)
    for c in range(3):
        rng_c = max(rgb_raw_max[c] - rgb_raw_min[c], 1e-8)
        rgb01[c] = np.clip((opt_arr[c] - rgb_raw_min[c]) / rng_c, 0.0, 1.0)

    # ---- 指数在[0,1]尺度上计算（与NDWI阈值0.2语义匹配） ----
    ndwi, gli, mndwi = compute_indices(rgb01)

    # ---- SAR: dB -> 截断 -> 去噪（串联顺序按方案第5条） ----
    sar_db = sar_to_db(sar_arr[0], valid_mask)
    sar_den = lee_filter(sar_db) if filter_method == 'lee' else bm3d_filter(sar_db)
    sar_den[~valid_mask] = SAR_DB_MIN
    tex_mean, tex_var, tex_contrast = sar_texture(sar_den)

    # 8通道原始尺度（z-score前）
    raw_channels = [rgb01[0], rgb01[1], rgb01[2], sar_den, ndwi, gli, mndwi, tex_mean]

    result = dict(
        raw_channels=raw_channels,
        label=lbl_bin,
        valid_mask=valid_mask,
        profile=ref_profile,
        tex_var=tex_var,
        tex_contrast=tex_contrast,
        rgb01=rgb01,
        ndwi=ndwi, gli=gli, mndwi=mndwi,
        opt_raw=opt_arr,
    )

    if return_raw:
        return result

    # ---- 光学/SAR第二步：z-score（统一使用训练集stats） ----
    image8 = np.zeros((N_CHANNELS,) + lbl_bin.shape, dtype=np.float32)
    for c in range(N_CHANNELS):
        image8[c] = apply_minmax_zscore(raw_channels[c], stats[c])
        image8[c][~valid_mask] = 0.0
    result['image8'] = image8
    return result


# ============================================================
# 6. 主预处理流程
# ============================================================
def preprocess_all(filter_method='bm3d', verbose=True):
    assert filter_method in ('lee', 'bm3d')
    ensure_dirs()
    set_seed(SEED)

    pre_files = list_tif_files(PRE_OPTICAL_DIR)
    sar_files = list_tif_files(POST_SAR_DIR)
    lbl_files = list_tif_files(LABEL_DIR)

    common_ids = validate_inputs(pre_files, sar_files, lbl_files)   # 全部为 str

    # ---------- 6.1 整图7:3划分（先划分再裁剪，同图不跨集） ----------
    rng = random.Random(SEED)
    shuffled = common_ids.copy()
    rng.shuffle(shuffled)
    n_train = int(len(shuffled) * TRAIN_RATIO)
    train_ids = sorted(shuffled[:n_train])
    val_ids   = sorted(shuffled[n_train:])

    split_df = pd.DataFrame({
        'image_id': [str(i) for i in common_ids],   # 【修复-致命】显式 str 写入
        'split': ['train' if i in train_ids else 'val' for i in common_ids]
    })
    split_df.to_csv(SPLIT_CSV, index=False)
    if verbose:
        print(f"[阶段1] 划分完成: train={len(train_ids)}, val={len(val_ids)} -> {SPLIT_CSV}")

    # ---------- 6.2 训练集原始DN极值扫描（光学第一步归一化基准） ----------
    rgb_min = np.full(3, np.inf, dtype=np.float64)
    rgb_max = np.full(3, -np.inf, dtype=np.float64)
    for image_id in tqdm(train_ids, desc="[阶段1] 扫描训练集DN极值", disable=not verbose):
        opt_arr, opt_profile, opt_nodata = read_tif(pre_files[image_id])
        _, lbl_profile, _ = read_tif(lbl_files[image_id])
        opt_arr = align_to_reference(opt_arr, opt_profile, lbl_profile, is_label=False)
        m = build_nodata_mask(opt_arr, opt_nodata)
        for c in range(3):
            v = opt_arr[c][m]
            if v.size:
                rgb_min[c] = min(rgb_min[c], v.min())
                rgb_max[c] = max(rgb_max[c], v.max())
    rgb_min = np.where(np.isfinite(rgb_min), rgb_min, 0.0)
    rgb_max = np.where(np.isfinite(rgb_max), rgb_max, 1.0)
    if verbose:
        print(f"[阶段1] 训练集原始DN极值: min={rgb_min}, max={rgb_max}")

    # ---------- 6.3 逐图预处理（返回原始尺度通道） ----------
    records = {}
    for image_id in tqdm(common_ids, desc=f"[阶段1] 预处理({filter_method})", disable=not verbose):
        r = _process_single_image(
            image_id, pre_files[image_id], sar_files[image_id], lbl_files[image_id],
            filter_method, rgb_min, rgb_max, stats=None, return_raw=True
        )
        r['split'] = 'train' if image_id in train_ids else 'val'
        records[image_id] = r

    # ---------- 6.4 训练集拟合8通道标准化参数 ----------
    train_recs = [records[i] for i in train_ids]
    stats = {}
    for c in range(N_CHANNELS):
        vals = np.concatenate([r['raw_channels'][c][r['valid_mask']] for r in train_recs])
        stats[c] = fit_minmax_zscore(vals, np.ones_like(vals, dtype=bool))

    stats_path = STATS_LEE_NPY if filter_method == 'lee' else STATS_BM3D_NPY
    np.save(stats_path, stats, allow_pickle=True)
    if verbose:
        print(f"[阶段1] 标准化参数已保存: {stats_path}")

    # ---------- 6.5 BM3D配置下保存直方图匹配分位数 ----------
    if filter_method == 'bm3d':
        rgb_dist = {}
        for c in range(3):
            vals = np.concatenate([r['rgb01'][c][r['valid_mask']] for r in train_recs])
            rgb_dist[c] = compute_percentiles(vals, np.ones_like(vals, dtype=bool))
        np.save(RGB_DIST_BM3D_NPY, rgb_dist, allow_pickle=True)

        sar_vals = np.concatenate([r['raw_channels'][3][r['valid_mask']] for r in train_recs])
        sar_dist = compute_percentiles(sar_vals, np.ones_like(sar_vals, dtype=bool))
        np.save(SAR_DIST_BM3D_NPY, sar_dist, allow_pickle=True)

        ch_dist = {}
        for c in range(N_CHANNELS):
            all_vals = []
            for r in train_recs:
                z = apply_minmax_zscore(r['raw_channels'][c], stats[c])
                all_vals.append(z[r['valid_mask']])
            all_vals = np.concatenate(all_vals)
            ch_dist[c] = compute_percentiles(all_vals, np.ones_like(all_vals, dtype=bool))
        np.save(TRAIN_CH_DIST_BM3D, ch_dist, allow_pickle=True)
        if verbose:
            print("[阶段1] BM3D直方图匹配分位数已保存")

    # ---------- 6.6 保存永久水体掩码 / 地物指数 / 纹理 ----------
    for image_id, r in tqdm(records.items(), desc="[阶段1] 保存中间产物", disable=not verbose):
        perm_water = ((r['ndwi'] > NDWI_PERM_THRESHOLD) & r['valid_mask']).astype(np.uint8)
        _save_single_tif(os.path.join(PERM_WATER_DIR, f'{image_id}.tif'),
                         perm_water, r['profile'])

        gli_norm = _minmax_single(r['gli'], r['valid_mask'])
        rgb_bright = r['opt_raw'].mean(axis=0)
        np.save(os.path.join(LANDCOVER_DIR, f'{image_id}.npy'),
                {'gli_norm': gli_norm.astype(np.float32),
                 'rgb_bright': rgb_bright.astype(np.float32),
                 'valid_mask': r['valid_mask']})

        np.save(os.path.join(TEXTURE_DIR, f'{image_id}.npy'),
                {'tex_var': r['tex_var'].astype(np.float32),
                 'tex_contrast': r['tex_contrast'].astype(np.float32)})

    # ---------- 6.7 保存假设文件（含原始DN极值，供单图加载与阶段4复用） ----------
    _save_assumptions(records, train_ids, val_ids, stats, rgb_min, rgb_max, filter_method)

    return records, stats


def _minmax_single(arr, valid_mask):
    v = arr[valid_mask]
    if v.size == 0:
        return np.zeros_like(arr)
    vmin, vmax = v.min(), v.max()
    rng = max(vmax - vmin, 1e-8)
    return np.clip((arr - vmin) / rng, 0.0, 1.0)


def _save_single_tif(path, arr, profile):
    prof = profile.copy()
    prof.update(count=1, dtype='uint8', compress='lzw')
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(arr.astype(np.uint8), 1)


def _save_assumptions(records, train_ids, val_ids, stats, rgb_min, rgb_max, filter_method):
    rgb_range = {f'ch{c}': [float(rgb_min[c]), float(rgb_max[c])] for c in range(3)}
    water_ratio = {}
    for image_id, r in records.items():
        m = r['valid_mask']
        if m.sum() > 0:
            water_ratio[image_id] = float((r['label'][m] == LABEL_WATER).mean())

    assumptions = {
        'stage': 1,
        'filter_method': filter_method,
        'seed': SEED,
        'n_images': len(records),
        'train_ids': [str(i) for i in train_ids],
        'val_ids': [str(i) for i in val_ids],
        'image_id_dtype': 'str',          # 【修复-致命】明确ID类型口径
        'train_ratio': TRAIN_RATIO,
        'patch_size': PATCH_SIZE,
        'patch_stride': PATCH_STRIDE,
        'use_edge_patches': USE_EDGE_PATCHES,
        'channel_names': CHANNEL_NAMES,
        'n_channels': N_CHANNELS,
        'sar_params': {
            'db_min': SAR_DB_MIN,
            'lee_win': LEE_WIN, 'lee_enl': LEE_ENL,
            'bm3d_sigma': BM3D_SIGMA,
            'bm3d_norm_range': [SAR_DB_MIN, 0.0],
            'bm3d_impl': 'bm3d.bm3d (pypi bm3d, 官方参考实现)',
            'texture_win': TEXTURE_WIN,
        },
        'optical_params': {
            'ndwi_perm_threshold': NDWI_PERM_THRESHOLD,
            'channel_order': ['R', 'G', 'B'],
            'ndwi_note': '可见光近似水体指数(G-R)/(G+R)，非标准NDWI(无NIR波段)',
        },
        'label_mapping': {'0': 'background', '255': 'water', 'mapped_to': [0, 1]},
        'train_rgb_raw_range': rgb_range,
        'sar_raw_dimension': 'linear backscatter coefficient (GRD) -> dB',
        'percentile_scale': 'RGB: [0,1] normalized; SAR: dB after denoise',
        'water_pixel_ratio_per_image': water_ratio,
        'stats_keys': [int(k) for k in stats.keys()],
        'landcover_thresholds': {
            'GLI_veg': GLI_VEG_THRESHOLD,
            'GLI_crop': GLI_CROP_THRESHOLD,
            'RGB_bright': RGB_BRIGHT_THRESHOLD,
        },
        'notes': [
            'NoData在原始影像上判定，预处理全程复用该掩码',
            'Lee/BM3D各自独立拟合全套标准化参数，分开保存',
            '光学两步归一化：①训练集原始DN极值->[0,1] ②stats->z-score',
            '主流程与单图加载共用 _process_single_image，保证口径唯一',
            '指数在[0,1]归一化尺度上计算，与NDWI阈值0.2语义匹配',
            'BM3D使用全局dB值域[-30,0]归一化，全部影像去噪强度一致',
            'image_id 全链路统一为字符串，CSV读写指定 dtype=str',
            'min-max后std<1e-8的常量通道，std置为1.0',
        ]
    }
    with open(ASSUMPTIONS_JSON, 'w', encoding='utf-8') as f:
        json.dump(assumptions, f, ensure_ascii=False, indent=2)


# ============================================================
# 7. PyTorch Dataset
# ============================================================
class FloodDataset(Dataset):
    """
    参数:
        input_mode   : 'sar' 单SAR(1通道) | 'fusion' 多源融合(8通道)
        filter_method: 'lee' | 'bm3d'
        split        : 'train' | 'val'
    返回字段: image, label, nodata_mask, image_id, patch_top_left, original_image_size
    """
    def __init__(self, input_mode='fusion', filter_method='bm3d', split='train'):
        super().__init__()
        assert input_mode in ('sar', 'fusion')
        assert filter_method in ('lee', 'bm3d')
        assert split in ('train', 'val')

        self.input_mode = input_mode
        self.filter_method = filter_method
        self.split = split

        # 【修复-致命】pd.read_csv 默认会把纯数字 image_id 推断为 int64，
        # 而 list_tif_files 的 key 是字符串，导致
        # 1002 not in {'1002': ...} 报"影像不完整"。
        # 现强制 dtype=str，并 .astype(str) 双保险，同时保住前导零。
        split_df = pd.read_csv(SPLIT_CSV, dtype={'image_id': str})
        self.image_ids = (
            split_df[split_df['split'] == split]['image_id']
            .astype(str)
            .tolist()
        )

        self.stats = load_stats(filter_method)
        # 【修复-严重】读取训练集原始DN极值，与主流程共用同一归一化基准
        self.rgb_raw_min, self.rgb_raw_max = load_rgb_raw_range()

        self.patches = []
        self._image_cache = {}
        for image_id in self.image_ids:
            data = self._load_image(image_id)
            H, W = data['label'].shape

            # 图像本身小于patch尺寸时无法裁剪，按方案丢弃
            if H < PATCH_SIZE or W < PATCH_SIZE:
                print(f"[警告] {image_id} 尺寸 {H}x{W} < {PATCH_SIZE}，无有效patch，跳过")
                continue

            # ---- 滑窗位置生成 ----
            tops = list(range(0, H - PATCH_SIZE + 1, PATCH_STRIDE))
            lefts = list(range(0, W - PATCH_SIZE + 1, PATCH_STRIDE))

            # 【修复-严重】补全末行/末列，使边缘像素参与训练
            # 追加一个 H-PATCH_SIZE / W-PATCH_SIZE 位置的patch，不引入任何填充像素，
            # 与padding有本质区别；追加值严格大于末位值，不会产生重复patch。
            # 方案第2条原文为"边缘不足256x256的区域直接丢弃"，
            # 置 USE_EDGE_PATCHES=False 可回到方案原口径。
            if USE_EDGE_PATCHES:
                if tops[-1] + PATCH_SIZE < H:
                    tops.append(H - PATCH_SIZE)
                if lefts[-1] + PATCH_SIZE < W:
                    lefts.append(W - PATCH_SIZE)

            for top in tops:
                for left in lefts:
                    self.patches.append((image_id, top, left))

    def _load_image(self, image_id):
        image_id = str(image_id)          # 【加固】
        if image_id in self._image_cache:
            return self._image_cache[image_id]
        data = _load_preprocessed_image(
            image_id, self.filter_method,
            self.rgb_raw_min, self.rgb_raw_max, self.stats
        )
        self._image_cache[image_id] = data
        return data

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, idx):
        image_id, top, left = self.patches[idx]
        data = self._load_image(image_id)

        img8 = data['image8']
        label = data['label']
        valid = data['valid_mask']

        img = img8[3:4] if self.input_mode == 'sar' else img8

        img_patch = img[:, top:top+PATCH_SIZE, left:left+PATCH_SIZE]
        lbl_patch = label[top:top+PATCH_SIZE, left:left+PATCH_SIZE]
        valid_patch = valid[top:top+PATCH_SIZE, left:left+PATCH_SIZE]

        nodata_mask = ~valid_patch

        return {
            'image': torch.from_numpy(img_patch.astype(np.float32)),
            'label': torch.from_numpy(lbl_patch.astype(np.float32)),
            'nodata_mask': torch.from_numpy(nodata_mask.astype(np.bool_)),
            'image_id': image_id,
            'patch_top_left': torch.tensor([top, left], dtype=torch.int32),
            'original_image_size': torch.tensor(data['label'].shape, dtype=torch.int32),
        }


def _load_preprocessed_image(image_id, filter_method, rgb_raw_min, rgb_raw_max, stats):
    """
    【修复-致命 / 严重】单图加载
    与主流程共用 _process_single_image，归一化口径完全一致：
        ① 训练集原始DN极值 -> [0,1]
        ② 训练集 stats -> min-max + z-score
    优先读取缓存；缓存不存在则按同一核心函数重算。
    """
    image_id = str(image_id)      # 【加固】入口统一转 str，防 int/str 混用

    cache_path = os.path.join(INTERMEDIATE_DIR, f'stage1_cache_{filter_method}_{image_id}.npz')
    if os.path.exists(cache_path):
        d = np.load(cache_path, allow_pickle=True)
        return {
            'image8': d['image8'],
            'label': d['label'],
            'valid_mask': d['valid_mask'],
        }

    pre_files = list_tif_files(PRE_OPTICAL_DIR)
    sar_files = list_tif_files(POST_SAR_DIR)
    lbl_files = list_tif_files(LABEL_DIR)

    if image_id not in pre_files or image_id not in sar_files or image_id not in lbl_files:
        raise FileNotFoundError(f"影像 {image_id} 在三个目录中不完整")

    r = _process_single_image(
        image_id, pre_files[image_id], sar_files[image_id], lbl_files[image_id],
        filter_method, rgb_raw_min, rgb_raw_max, stats=stats, return_raw=False
    )

    np.savez_compressed(cache_path,
                        image8=r['image8'], label=r['label'], valid_mask=r['valid_mask'])

    return {'image8': r['image8'], 'label': r['label'], 'valid_mask': r['valid_mask']}


# ============================================================
# 8. 对外接口（名称与返回值保持不变）
# ============================================================
def load_stats(filter_method='bm3d'):
    """读取标准化参数字典"""
    path = STATS_LEE_NPY if filter_method == 'lee' else STATS_BM3D_NPY
    if not os.path.exists(path):
        raise FileNotFoundError(f"标准化参数不存在: {path}，请先运行 preprocess_all()")
    return np.load(path, allow_pickle=True).item()


def load_split():
    """
    读取划分清单

    【修复-致命】指定 dtype={'image_id': str}，
    防止 pandas 把纯数字ID推断为 int64，导致阶段2同样报"不完整"
    """
    if not os.path.exists(SPLIT_CSV):
        raise FileNotFoundError(f"划分清单不存在: {SPLIT_CSV}")
    return pd.read_csv(SPLIT_CSV, dtype={'image_id': str})


def load_rgb_raw_range():
    """
    【修复-严重】读取训练集原始DN极值
    供单图加载与阶段4横州推理复用，保证与训练集同口径
    返回: (rgb_min[3], rgb_max[3]) 均为 np.float64 数组
    """
    if not os.path.exists(ASSUMPTIONS_JSON):
        raise FileNotFoundError(f"假设文件不存在: {ASSUMPTIONS_JSON}")
    with open(ASSUMPTIONS_JSON, 'r', encoding='utf-8') as f:
        a = json.load(f)
    rng = a['train_rgb_raw_range']
    rgb_min = np.array([rng[f'ch{c}'][0] for c in range(3)], dtype=np.float64)
    rgb_max = np.array([rng[f'ch{c}'][1] for c in range(3)], dtype=np.float64)
    return rgb_min, rgb_max


def get_permanent_water_mask(image_id):
    """读取永久水体掩码"""
    image_id = str(image_id)      # 【加固】
    path = os.path.join(PERM_WATER_DIR, f'{image_id}.tif')
    with rasterio.open(path) as src:
        return src.read(1).astype(np.uint8)


def get_landcover_index(image_id):
    """读取地物分类指数"""
    image_id = str(image_id)      # 【加固】
    path = os.path.join(LANDCOVER_DIR, f'{image_id}.npy')
    return np.load(path, allow_pickle=True).item()


def build_datasets(input_mode='fusion', filter_method='bm3d'):
    """构建 train/val Dataset（名称与返回值保持不变）"""
    train_ds = FloodDataset(input_mode=input_mode, filter_method=filter_method, split='train')
    val_ds   = FloodDataset(input_mode=input_mode, filter_method=filter_method, split='val')
    return train_ds, val_ds


# ============================================================
# 9. 主函数
# ============================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--filter', default='both', choices=['lee', 'bm3d', 'both'],
                        help='选择滤波方法，both=两套都跑（默认）')
    args = parser.parse_args()

    print("=" * 70)
    print("阶段1：数据预处理与数据集构建")
    print("=" * 70)

    ensure_dirs()
    set_seed(SEED)

    filters = ['lee', 'bm3d'] if args.filter == 'both' else [args.filter]

    for fm in filters:
        print(f"\n{'='*70}\n开始预处理: filter_method={fm}\n{'='*70}")
        records, stats = preprocess_all(filter_method=fm, verbose=True)

        train_ids = [i for i, r in records.items() if r['split'] == 'train']
        val_ids   = [i for i, r in records.items() if r['split'] == 'val']

        print(f"\n[{fm}] 训练集影像数: {len(train_ids)}")
        print(f"[{fm}] 验证集影像数: {len(val_ids)}")

        total_water, total_valid = 0, 0
        for r in records.values():
            m = r['valid_mask']
            total_water += (r['label'][m] == LABEL_WATER).sum()
            total_valid += m.sum()
        print(f"[{fm}] 全局水体像素占比: {total_water/max(total_valid,1):.4f}")

        train_ds, val_ds = build_datasets(input_mode='fusion', filter_method=fm)
        print(f"[{fm}] 训练集patch数: {len(train_ds)}")
        print(f"[{fm}] 验证集patch数: {len(val_ds)}")

        sample = train_ds[0]
        print(f"[{fm}] 样本字段: {list(sample.keys())}")
        print(f"[{fm}] image shape: {tuple(sample['image'].shape)}")
        print(f"[{fm}] label shape: {tuple(sample['label'].shape)}")
        print(f"[{fm}] image_id 类型: {type(sample['image_id']).__name__}")

    print("\n" + "=" * 70)
    print("参数口径清单")
    print("=" * 70)
    print(f"随机种子: {SEED}")
    print(f"SAR dB最小值截断: {SAR_DB_MIN}")
    print(f"Lee滤波: 窗口{LEE_WIN}x{LEE_WIN}, ENL={LEE_ENL} (dB域)")
    print(f"BM3D滤波: sigma={BM3D_SIGMA} (dB域), 全局归一化值域[{SAR_DB_MIN}, 0], 实现=bm3d.bm3d")
    print(f"SAR纹理窗口: {TEXTURE_WIN}x{TEXTURE_WIN}")
    print(f"NDWI永久水体阈值: {NDWI_PERM_THRESHOLD} (可见光近似水体指数)")
    print(f"滑窗: {PATCH_SIZE}x{PATCH_SIZE}, 步长{PATCH_STRIDE}, 边缘补全={USE_EDGE_PATCHES}")
    print(f"划分比例: train={TRAIN_RATIO}, val={1-TRAIN_RATIO}")
    print(f"image_id 类型: str")
    print(f"8通道: {CHANNEL_NAMES}")
    print(f"\n中间产物目录: {INTERMEDIATE_DIR}")
    print("阶段1完成。")


if __name__ == '__main__':
    main()