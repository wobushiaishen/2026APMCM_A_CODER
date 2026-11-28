# -*- coding: utf-8 -*-
"""
阶段2：主模型训练（单源2x2析因 + 自动选优 + 多源融合压轴）
================================================
依赖库：
    pip install numpy pandas scipy rasterio torch tqdm

运行：
    python stage2_train.py

前置：阶段1已完成（./intermediate_results 下需存在）
    stage1_train_val_split.csv
    stage1_stats_lee.npy / stage1_stats_bm3d.npy
    stage1_assumptions.json
    stage1_permanent_water_mask/{image_id}.tif
    stage1_landcover_index/{image_id}.npy
    stage1_cache_{lee|bm3d}_{image_id}.npz

实验组织方式：
    第一阶段（单源 2x2 析因，4组）：
        {Lee, BM3D} × {LossA, LossB}，输入通道固定为 1（单SAR）
        ① 基线组          : Lee  + A
        ② 单模优化组      : BM3D + B
        ③ 单源_BM3D_LossA : BM3D + A
        ④ 单源_Lee_LossB  : Lee  + B
    第二阶段（多源融合压轴，1组）：
        ⑤ 多源融合组      : 8通道 = 单源冠军的 {filter, loss} 组合

选优优先级：新增面积相对误差 > IoU/Dice > 假阴性率

本版修改：
    【修改1】GROUPS 拆为 SINGLE_SOURCE_GROUPS + FUSION_GROUP_TEMPLATE
    【修改2】main() 改为两阶段：单源4组 -> 挑冠军 -> 融合组用冠军配置
    【安全加固】融合组强制重训前先归档旧权重（.bak_时间戳），不删除不覆盖
    【安全加固】续训配置不匹配时不再 raise，改为自动归档+重训，避免5组连跑中断
    【安全加固】RESUME_IF_EXISTS 临时开关用 try/finally 保证恢复

历史修复（沿用）：
    【修复-致命】del 语句含条件表达式导致 SyntaxError
    【修复-严重】tn/wtn 与 region 取交集，NoData 不计入 TN
    【修复-严重】area_gt=0 时 area_rel_err 置 NaN，排序 na_position='last'
    【修复-严重】per_group_result 经 _to_py 归一，避免 json.dump 崩溃
    【修复-严重】final_metrics 可能为 None 导致末步崩溃 -> 已加兜底
    【修复-中】每组训练前重置后处理参数，保证早停口径一致
    【修复-中】save_best_outputs 只构建验证集
    【修复-中】_set_postproc_params 直接写 globals()

  ⚠ 方案异议（已上报，未擅改方案）：
    逐组挑选后处理参数与"统一后处理"的控制变量要求冲突。
    本版默认 PER_GROUP_POSTPROC_TUNING=True，
    同时额外记录每组在方案原口径(0.5/10/1.0)下的 *_unified 指标，
    总表同时打印"调参口径"与"统一口径"两张表。置 False 即回到严格控变量。
"""

import os
import gc
import math
import json
import time
import random
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.ndimage import (binary_opening, binary_closing,
                           label as cc_label, gaussian_filter)
from tqdm import tqdm
import rasterio

from stage1_dataset import (
    FloodDataset, build_datasets, set_seed, load_split, list_tif_files,
    get_permanent_water_mask, get_landcover_index,
    INTERMEDIATE_DIR, LABEL_DIR, PERM_WATER_DIR, LANDCOVER_DIR,
    PATCH_SIZE, N_CHANNELS, CHANNEL_NAMES, SEED,
    GLI_VEG_THRESHOLD, GLI_CROP_THRESHOLD, RGB_BRIGHT_THRESHOLD,
)

warnings.filterwarnings("ignore")

# ============================================================
# 0. 全局配置（所有实验组共用，严格控变量）
# ============================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BATCH_SIZE   = 8
EPOCHS       = 50
LR           = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE     = 20

# 数据增强（仅训练集）
MIXUP_ALPHA  = 0.4
MIXUP_PROB   = 0.5
ROT_DEG      = 30.0
ROT_PROB     = 0.5
HFLIP_PROB   = 0.5

# 损失参数
WATER_W_CAP    = 50.0
FOCAL_GAMMA    = 2.0
TVERSKY_ALPHA  = 0.3
TVERSKY_BETA   = 0.7

# ---------------- 后处理参数 ----------------
# 方案原口径（统一参数）：用于①早停指标 ②统一口径参考列
PP_UNIFIED_THR    = 0.50
PP_UNIFIED_MIN_CC = 10
PP_UNIFIED_SIGMA  = 1.00

# 当前生效的后处理参数（模块级可变，由 _set_postproc_params 修改）
THR = PP_UNIFIED_THR
MIN_CC = PP_UNIFIED_MIN_CC
GAUSS_SIGMA = PP_UNIFIED_SIGMA
MORPH_KERNEL = np.ones((3, 3), dtype=bool)

# 开关
RESUME_IF_EXISTS          = True    # 权重+历史都存在时跳过训练
PER_GROUP_POSTPROC_TUNING = True    # True=逐组测试后处理参数；False=严格统一口径
PP_DICE_GATE              = 0.70    # 参数测试的 Dice 门槛

# 融合组是否强制重新训练
#   True  : 先归档旧权重(.bak_时间戳)再重训，保证不受历史配置干扰（默认，按指令）
#   False : 走正常断点续训，配置一致则直接复用
FORCE_RETRAIN_FUSION = True

# 后处理候选参数组合
POSTPROC_CANDIDATES = [
    dict(name='原版(0.5, 10, 1.0)', THR=0.50, MIN_CC=10, GAUSS_SIGMA=1.0),
    dict(name='严格A(0.55, 10, 1.0)', THR=0.55, MIN_CC=10, GAUSS_SIGMA=1.0),
    dict(name='严格B(0.60, 10, 1.0)', THR=0.60, MIN_CC=10, GAUSS_SIGMA=1.0),
    dict(name='严格C(0.55, 20, 1.5)', THR=0.55, MIN_CC=20, GAUSS_SIGMA=1.5),
    dict(name='极严(0.60, 50, 2.0)', THR=0.60, MIN_CC=50, GAUSS_SIGMA=2.0),
]

# 保存最优结果前是否强制覆盖后处理参数：(thr, min_cc, sigma) 或 None
#   None = 使用"最优组自己选出的参数"（推荐，保证总表与掩码一致）
FORCE_SAVE_POSTPROC = None

# 输出路径
COMPARISON_CSV   = os.path.join(INTERMEDIATE_DIR, 'stage2_comparison_result.csv')
ASSUMPTIONS_JSON = os.path.join(INTERMEDIATE_DIR, 'stage2_assumptions.json')
BEST_MASK_DIR    = os.path.join(INTERMEDIATE_DIR, 'stage2_best_pred_mask')
BEST_PROB_DIR    = os.path.join(INTERMEDIATE_DIR, 'stage2_best_prob')

# ============================================================
# 实验组定义
# ============================================================
# 第一阶段：单源 2x2 交叉实验（输入通道固定为1，只交叉 滤波 × 损失）
SINGLE_SOURCE_GROUPS = [
    dict(name='基线组',          input_mode='sar', filter_method='lee',  loss='A'),
    dict(name='单模优化组',      input_mode='sar', filter_method='bm3d', loss='B'),
    dict(name='单源_BM3D_LossA', input_mode='sar', filter_method='bm3d', loss='A'),
    dict(name='单源_Lee_LossB',  input_mode='sar', filter_method='lee',  loss='B'),
]

# 第二阶段：多源融合（动态模板）
# 初始配置将在 main() 中被动态覆盖为单源冠军的 {filter_method, loss}
FUSION_GROUP_TEMPLATE = dict(name='多源融合组', input_mode='fusion',
                             filter_method='bm3d', loss='B')

# 缓存
_LBL_FILES = None
_PERM_CACHE = {}
_LC_CACHE = {}
_WARN_FLAGS = set()


# ============================================================
# 0.1 工具函数
# ============================================================
def _to_py(v):
    """numpy 标量 -> Python 原生类型，避免 json.dump 崩溃"""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _warn_once(key, msg):
    if key not in _WARN_FLAGS:
        _WARN_FLAGS.add(key)
        print(msg)


def _set_postproc_params(thr, min_cc, sigma):
    """
    【关键】修改本模块的全局后处理参数

    为什么不能用 `import stage2_train as st2; st2.THR = ...`：
        以 `python stage2_train.py` 运行时模块名是 __main__，
        import stage2_train 会把同一文件再加载一份副本，
        参数只改到副本；而 main()/save_best_outputs 用的是 __main__ 的那份，
        结果"总表报告的参数"与"实际落盘掩码用的参数"不一致。
    写 globals() 则无论作为 __main__ 还是被 import 都直接作用于当前模块。
    """
    g = globals()
    g['THR'] = float(thr)
    g['MIN_CC'] = int(min_cc)
    g['GAUSS_SIGMA'] = float(sigma)


def _archive_run_files(group_name):
    """
    把某组的权重与训练历史改名备份（保留，不删除）

    用途：
        ① 融合组强制重训前，避免"覆盖已有权重"
        ② 续训时发现配置不匹配，归档后重训，避免整轮实验中断
    返回: 已归档的文件名列表
    """
    stamp = time.strftime('%Y%m%d_%H%M%S')
    moved = []
    for fname, suffix in ((f'stage2_model_{group_name}.pth', '.pth'),
                          (f'stage2_history_{group_name}.csv', '.csv')):
        src = os.path.join(INTERMEDIATE_DIR, fname)
        if os.path.exists(src):
            dst = src[:-len(suffix)] + f'.bak_{stamp}{suffix}'
            try:
                os.replace(src, dst)
                moved.append(os.path.basename(dst))
            except OSError as e:
                print(f"[警告] 归档失败 {src}: {e}")
    return moved


def _lbl_files():
    global _LBL_FILES
    if _LBL_FILES is None:
        _LBL_FILES = list_tif_files(LABEL_DIR)
    return _LBL_FILES


def _label_profile(image_id):
    image_id = str(image_id)
    with rasterio.open(_lbl_files()[image_id]) as src:
        return src.profile.copy()


def _perm_water(image_id):
    image_id = str(image_id)
    if image_id not in _PERM_CACHE:
        _PERM_CACHE[image_id] = get_permanent_water_mask(image_id).astype(bool)
    return _PERM_CACHE[image_id]


def _landcover(image_id):
    image_id = str(image_id)
    if image_id not in _LC_CACHE:
        _LC_CACHE[image_id] = get_landcover_index(image_id)
    return _LC_CACHE[image_id]


def _fmt_pct(v):
    """NaN 安全的百分比格式"""
    if isinstance(v, float) and math.isnan(v):
        return 'N/A'
    try:
        return f"{float(v)*100:.2f}%"
    except (TypeError, ValueError):
        return 'N/A'


# ============================================================
# 1. 模型：U-Net + CBAM（编码器每层跳跃连接处）
# ============================================================
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CBAM(nn.Module):
    """通道注意力 + 空间注意力"""
    def __init__(self, ch, reduction=8, kernel=7):
        super().__init__()
        hid = max(ch // reduction, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, hid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hid, ch, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        x = x * self.sigmoid(avg + mx)
        a = torch.mean(x, dim=1, keepdim=True)
        m = torch.max(x, dim=1, keepdim=True)[0]
        s = self.sigmoid(self.spatial(torch.cat([a, m], dim=1)))
        return x * s


class UNetCBAM(nn.Module):
    """标准U-Net，编码器每个跳跃连接前加入CBAM"""
    def __init__(self, in_ch, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.pool = nn.MaxPool2d(2)

        self.e1 = DoubleConv(in_ch, c[0])
        self.e2 = DoubleConv(c[0], c[1])
        self.e3 = DoubleConv(c[1], c[2])
        self.e4 = DoubleConv(c[2], c[3])
        self.bott = DoubleConv(c[3], c[4])

        self.a1 = CBAM(c[0])
        self.a2 = CBAM(c[1])
        self.a3 = CBAM(c[2])
        self.a4 = CBAM(c[3])

        self.u4 = nn.ConvTranspose2d(c[4], c[3], 2, 2)
        self.d4 = DoubleConv(c[4], c[3])
        self.u3 = nn.ConvTranspose2d(c[3], c[2], 2, 2)
        self.d3 = DoubleConv(c[3], c[2])
        self.u2 = nn.ConvTranspose2d(c[2], c[1], 2, 2)
        self.d2 = DoubleConv(c[2], c[1])
        self.u1 = nn.ConvTranspose2d(c[1], c[0], 2, 2)
        self.d1 = DoubleConv(c[1], c[0])

        self.out = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        s1 = self.a1(self.e1(x))
        s2 = self.a2(self.e2(self.pool(s1)))
        s3 = self.a3(self.e3(self.pool(s2)))
        s4 = self.a4(self.e4(self.pool(s3)))
        b = self.bott(self.pool(s4))

        d = self.d4(torch.cat([self.u4(b), s4], dim=1))
        d = self.d3(torch.cat([self.u3(d), s3], dim=1))
        d = self.d2(torch.cat([self.u2(d), s2], dim=1))
        d = self.d1(torch.cat([self.u1(d), s1], dim=1))
        return self.out(d)


# ============================================================
# 2. 损失函数
# ============================================================
def _masked_mean(x, m):
    m = m.float()
    return (x * m).sum() / torch.clamp(m.sum(), min=1.0)


def dice_loss(prob, target, valid, eps=1e-6):
    p = prob * valid
    t = target * valid
    inter = (p * t).sum()
    return 1.0 - (2.0 * inter + eps) / (p.sum() + t.sum() + eps)


def _sobel_edges(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 4.0
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


def boundary_loss(prob, target, valid):
    ep = _sobel_edges(prob.unsqueeze(1))
    et = _sobel_edges(target.unsqueeze(1))
    return _masked_mean(torch.abs(ep - et).squeeze(1), valid)


def tversky_loss(prob, target, valid, alpha=TVERSKY_ALPHA, beta=TVERSKY_BETA, eps=1e-6):
    p = prob * valid
    t = target * valid
    tp = (p * t).sum()
    fp = (p * (1.0 - t) * valid).sum()
    fn = ((1.0 - p) * t * valid).sum()
    return 1.0 - (tp + eps) / (tp + eps + alpha * fp + beta * fn)


def focal_loss_soft(logits, target, valid, weight, gamma=FOCAL_GAMMA):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    p = torch.sigmoid(logits)
    p_t = target * p + (1.0 - target) * (1.0 - p)
    mod = torch.pow(torch.clamp(1.0 - p_t, min=0.0, max=1.0), gamma)
    return _masked_mean(bce * mod * weight, valid)


def class_weight_map(target, w_water):
    return 1.0 + (w_water - 1.0) * target


def compute_loss(loss_type, logits, label, nmask, w_water):
    logits = logits.squeeze(1)
    valid = (nmask < 0.5).float()
    prob = torch.sigmoid(logits)
    w = class_weight_map(label, w_water)

    if loss_type == 'A':
        ce = _masked_mean(
            F.binary_cross_entropy_with_logits(logits, label, reduction='none') * w,
            valid)
        dice = dice_loss(prob, label, valid)
        bnd = boundary_loss(prob, label, valid)
        return ce + 0.5 * dice + 0.5 * bnd, dict(ce=ce.item(), dice=dice.item(), bnd=bnd.item())

    tv = tversky_loss(prob, label, valid)
    fo = focal_loss_soft(logits, label, valid, w)
    return tv + 0.5 * fo, dict(tversky=tv.item(), focal=fo.item())


# ============================================================
# 3. 数据增强（先几何增强，再MixUp）
# ============================================================
def _rotate_triple(img, lbl, nm, angle_deg):
    C, H, W = img.shape
    rad = math.radians(angle_deg)
    cos, sin = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[cos, sin, 0.0], [-sin, cos, 0.0]],
                         dtype=img.dtype, device=img.device).unsqueeze(0)
    grid = F.affine_grid(theta, (1, C, H, W), align_corners=False)

    img_r = F.grid_sample(img.unsqueeze(0), grid, mode='bilinear',
                          padding_mode='zeros', align_corners=False)[0]
    lbl_r = F.grid_sample(lbl.unsqueeze(0).unsqueeze(0), grid, mode='nearest',
                          padding_mode='zeros', align_corners=False)[0, 0]
    nm_r = F.grid_sample(nm.unsqueeze(0).unsqueeze(0), grid, mode='nearest',
                         padding_mode='zeros', align_corners=False)[0, 0]

    ones = torch.ones_like(nm).unsqueeze(0).unsqueeze(0)
    inside = F.grid_sample(ones, grid, mode='nearest',
                           padding_mode='zeros', align_corners=False)[0, 0]
    nm_r = torch.clamp(nm_r + (1.0 - (inside > 0.5).float()), 0.0, 1.0)
    return img_r, lbl_r, nm_r


def geo_augment(img, lbl, nm):
    outs = []
    B = img.shape[0]
    for i in range(B):
        im, lb, nk = img[i], lbl[i], nm[i]
        if random.random() < ROT_PROB:
            im, lb, nk = _rotate_triple(im, lb, nk, random.uniform(-ROT_DEG, ROT_DEG))
        if random.random() < HFLIP_PROB:
            im = torch.flip(im, dims=[-1])
            lb = torch.flip(lb, dims=[-1])
            nk = torch.flip(nk, dims=[-1])
        outs.append((im, lb, nk))
    return (torch.stack([o[0] for o in outs]),
            torch.stack([o[1] for o in outs]),
            torch.stack([o[2] for o in outs]))


def mixup_batch(img, lbl, nm):
    if random.random() >= MIXUP_PROB:
        return img, lbl, nm
    lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
    idx = torch.randperm(img.shape[0], device=img.device)
    img2 = lam * img + (1.0 - lam) * img[idx]
    lbl2 = lam * lbl + (1.0 - lam) * lbl[idx]
    nm2 = lam * nm + (1.0 - lam) * nm[idx]
    return img2, lbl2, nm2


# ============================================================
# 4. 后处理（参数读取模块级全局，支持动态切换）
# ============================================================
def postprocess(prob, valid, perm_water):
    """
    THR阈值二值化 -> 形态学开、闭 -> 过滤<MIN_CC像素连通域 ->
    GAUSS_SIGMA像素高斯平滑 -> THR再二值化 -> 扣除永久水体
    """
    p = np.where(np.isnan(prob), 0.0, prob)
    m = (p > THR) & valid

    m = binary_opening(m, structure=MORPH_KERNEL)
    m = binary_closing(m, structure=MORPH_KERNEL)

    lab, n = cc_label(m)
    if n > 0:
        sizes = np.bincount(lab.ravel())
        small_labels = np.where(sizes < MIN_CC)[0]
        small_labels = small_labels[small_labels != 0]
        if small_labels.size > 0:
            m = m & (~np.isin(lab, small_labels))

    f = gaussian_filter(m.astype(np.float32), sigma=GAUSS_SIGMA, mode='constant', cval=0.0)
    m = f > THR

    m = m & valid & (~perm_water)
    return m


# ============================================================
# 5. 验证集整图拼接推理
# ============================================================
def predict_whole(model, ds, device=DEVICE, batch_size=BATCH_SIZE):
    model.eval()
    groups = defaultdict(list)
    for i, (img_id, top, left) in enumerate(ds.patches):
        groups[str(img_id)].append(i)

    results = {}
    for image_id, idxs in groups.items():
        data = ds._load_image(image_id)
        H, W = data['label'].shape
        prob_sum = np.zeros((H, W), np.float32)
        cnt = np.zeros((H, W), np.float32)
        valid_sum = np.zeros((H, W), np.float32)

        for s in range(0, len(idxs), batch_size):
            batch = [ds[j] for j in idxs[s:s + batch_size]]
            imgs = torch.stack([b['image'] for b in batch]).to(device)
            with torch.no_grad():
                logits = model(imgs)
                probs = torch.sigmoid(logits)[:, 0].float().cpu().numpy()
            for b, p in zip(batch, probs):
                top, left = b['patch_top_left'].numpy().tolist()
                h, w = p.shape
                prob_sum[top:top + h, left:left + w] += p
                cnt[top:top + h, left:left + w] += 1.0
                valid_sum[top:top + h, left:left + w] += \
                    (~b['nodata_mask'].numpy()).astype(np.float32)

        covered = cnt > 0
        prob = np.full((H, W), np.nan, np.float32)
        prob[covered] = prob_sum[covered] / cnt[covered]
        valid = covered & ((valid_sum / np.maximum(cnt, 1.0)) >= 0.5)

        results[image_id] = dict(prob=prob, valid=valid, label=data['label'])
    return results


# ============================================================
# 6. 指标计算（全局混淆矩阵）
# ============================================================
def evaluate_from_preds(preds):
    tp = fp = fn = tn = 0
    wtp = wfp = wfn = wtn = 0
    area_pred = area_gt = 0
    cls = {k: dict(tp=0, fp=0, fn=0, tn=0) for k in ('veg', 'crop', 'build')}

    for image_id, r in preds.items():
        prob, valid, label = r['prob'], r['valid'], r['label']
        perm = _perm_water(image_id)
        region = valid

        pred = postprocess(prob, valid, perm) & region
        gt_new = (label == 1) & (~perm) & region
        gt_wat = (label == 1) & region

        tp += int((pred & gt_new).sum())
        fp += int((pred & ~gt_new).sum())
        fn += int((~pred & gt_new).sum())
        tn += int((~pred & ~gt_new & region).sum())

        wtp += int((pred & gt_wat).sum())
        wfp += int((pred & ~gt_wat).sum())
        wfn += int((~pred & gt_wat).sum())
        wtn += int((~pred & ~gt_wat & region).sum())

        area_pred += int(pred.sum())
        area_gt += int(gt_new.sum())

        lc = _landcover(image_id)
        gli = lc['gli_norm']
        bright = lc['rgb_bright']
        veg = (gli > GLI_VEG_THRESHOLD)
        build = (gli < GLI_CROP_THRESHOLD) & (bright > RGB_BRIGHT_THRESHOLD)
        crop = (~veg) & (~build)
        for cname, cm in (('veg', veg), ('crop', crop), ('build', build)):
            cm = cm & region
            c = cls[cname]
            c['tp'] += int((pred & cm & gt_new).sum())
            c['fp'] += int((pred & cm & ~gt_new).sum())
            c['fn'] += int((~pred & cm & gt_new).sum())
            c['tn'] += int((~pred & cm & ~gt_new).sum())

    def _safe(a, b):
        return float(a) / float(b) if b > 0 else 0.0

    oa = _safe(tp + tn, tp + fp + fn + tn)
    prec = _safe(tp, tp + fp)
    rec = _safe(tp, tp + fn)
    f1 = _safe(2 * prec * rec, prec + rec)
    iou = _safe(tp, tp + fp + fn)
    dice = _safe(2 * tp, 2 * tp + fp + fn)
    fn_rate = _safe(fn, tp + fn)
    fp_rate = _safe(fp, fp + tn)

    abs_err = abs(area_pred - area_gt)
    if area_gt > 0:
        rel_err = abs_err / float(area_gt)
    else:
        rel_err = float('nan')
        _warn_once('area_gt_zero',
                   "[警告] 验证集新增淹没真值面积为0，area_rel_err 记为 NaN（不参与选优首位）")

    w_iou = _safe(wtp, wtp + wfp + wfn)
    w_dice = _safe(2 * wtp, 2 * wtp + wfp + wfn)

    sub = {}
    for cname, c in cls.items():
        sub[f'FN_{cname}'] = _safe(c['fn'], c['tp'] + c['fn'])
        sub[f'FP_{cname}'] = _safe(c['fp'], c['fp'] + c['tn'])

    out = dict(
        OA=oa, precision=prec, recall=rec, F1=f1, IoU=iou, Dice=dice,
        FN_rate=fn_rate, FP_rate=fp_rate,
        water_IoU=w_iou, water_Dice=w_dice,
        area_pred=area_pred, area_gt=area_gt,
        area_abs_err=abs_err, area_rel_err=rel_err,
    )
    out.update(sub)
    return out


# ============================================================
# 7. 类别权重（所有组共用）
# ============================================================
def compute_class_weights():
    split = load_split()
    train_ids = split[split['split'] == 'train']['image_id'].astype(str).tolist()

    cache_paths = []
    missing = []
    for image_id in train_ids:
        p_bm3d = os.path.join(INTERMEDIATE_DIR, f'stage1_cache_bm3d_{image_id}.npz')
        p_lee = os.path.join(INTERMEDIATE_DIR, f'stage1_cache_lee_{image_id}.npz')
        if os.path.exists(p_bm3d):
            cache_paths.append(p_bm3d)
        elif os.path.exists(p_lee):
            cache_paths.append(p_lee)
        else:
            missing.append(image_id)

    if missing:
        print(f"[警告] 训练集 {len(missing)}/{len(train_ids)} 张影像缺少阶段1缓存，"
              f"整体降级为 stage1_assumptions.json 近似口径")
        a_path = os.path.join(INTERMEDIATE_DIR, 'stage1_assumptions.json')
        with open(a_path, 'r', encoding='utf-8') as f:
            a = json.load(f)
        ratios = [a['water_pixel_ratio_per_image'][i] for i in train_ids
                  if i in a['water_pixel_ratio_per_image']]
        ratio = float(np.mean(ratios)) if ratios else 0.2
        source = 'assumptions_json_approx'
    else:
        water = total = 0
        for path in tqdm(cache_paths, desc="[阶段2] 统计训练集水体占比"):
            d = np.load(path, allow_pickle=True)
            v = d['valid_mask']
            lb = d['label']
            water += int(((lb == 1) & v).sum())
            total += int(v.sum())
        ratio = float(water / total) if total > 0 else 0.2
        source = 'stage1_npz_cache_exact'

    w_water = min((1.0 - ratio) / max(ratio, 1e-6), WATER_W_CAP)
    print(f"[阶段2] 训练集水体占比 p={ratio:.6f} (来源={source}) "
          f"-> 水体类别权重={w_water:.4f}")
    return float(ratio), float(w_water), source


# ============================================================
# 8. 单组训练（含断点续训 + 后处理参数测试）
# ============================================================
def train_one_group(group, w_water):
    name = group['name']
    in_ch = 1 if group['input_mode'] == 'sar' else N_CHANNELS

    print(f"\n{'='*74}")
    print(f"开始训练: {name} | input_mode={group['input_mode']} "
          f"| filter={group['filter_method']} | loss={group['loss']} | in_ch={in_ch}")
    print(f"{'='*74}")

    set_seed(SEED)

    # 【修复-中】每组训练前强制重置后处理参数，
    # 保证所有组的"早停指标"都用方案统一口径(0.5/10/1.0)计算，
    # 避免上一组调参后污染下一组早停
    _set_postproc_params(PP_UNIFIED_THR, PP_UNIFIED_MIN_CC, PP_UNIFIED_SIGMA)

    train_ds, val_ds = build_datasets(input_mode=group['input_mode'],
                                      filter_method=group['filter_method'])
    print(f"[{name}] 训练patch={len(train_ds)}, 验证patch={len(val_ds)}")

    model = UNetCBAM(in_ch=in_ch).to(DEVICE)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"[{name}] 模型参数量: {n_param/1e6:.2f} M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                        num_workers=0, drop_last=False)

    ckpt_path = os.path.join(INTERMEDIATE_DIR, f'stage2_model_{name}.pth')
    hist_path = os.path.join(INTERMEDIATE_DIR, f'stage2_history_{name}.csv')

    best_dice = -1.0
    best_epoch = 0
    patience_cnt = 0
    history = []
    val_time_total = 0.0
    train_time = 0.0
    avg_val_time = 0.0
    resumed = False
    t0 = time.time()

    # ================= 1. 断点续训检测 =================
    can_resume = (RESUME_IF_EXISTS
                  and os.path.exists(ckpt_path)
                  and os.path.exists(hist_path))

    if can_resume:
        ckpt = torch.load(ckpt_path, map_location=DEVICE)

        # 校验 ckpt 与当前组配置一致
        mismatch = []
        for key, expect in (('input_mode', group['input_mode']),
                            ('filter_method', group['filter_method']),
                            ('loss_type', group['loss']),
                            ('in_ch', in_ch)):
            if key in ckpt and ckpt[key] != expect:
                mismatch.append(f"{key}(ckpt={ckpt[key]}, now={expect})")

        if mismatch:
            # 【安全加固】原实现直接 raise，会导致 5 组连跑在第5组开头崩溃；
            # 现改为归档旧权重（保留、不删除）后重训
            print(f"\n[{name}] [警告] 断点权重与当前配置不一致: {', '.join(mismatch)}")
            moved = _archive_run_files(name)
            print(f"[{name}] 旧文件已归档（保留）：{moved}")
            print(f"[{name}] 将使用当前配置重新训练")
            can_resume = False

    if can_resume:
        print(f"\n[{name}] 检测到已有权重与历史记录，跳过训练，直接加载！")
        model.load_state_dict(ckpt['model'])
        best_epoch = int(ckpt.get('epoch', 0))
        best_dice = float(ckpt.get('val_dice_new', -1.0))
        history = pd.read_csv(hist_path).to_dict('records')
        resumed = True
        print(f"[{name}] 已加载: 最佳epoch={best_epoch}, 历史轮数={len(history)}, "
              f"最佳Dice={best_dice:.4f}")

    else:
        for epoch in range(1, EPOCHS + 1):
            model.train()
            ep_loss = 0.0
            n_batch = 0

            for batch in loader:
                img = batch['image'].to(DEVICE)
                lbl = batch['label'].to(DEVICE).float()
                nm = batch['nodata_mask'].to(DEVICE).float()

                img, lbl, nm = geo_augment(img, lbl, nm)
                img, lbl, nm = mixup_batch(img, lbl, nm)

                logits = model(img)
                loss, _parts = compute_loss(group['loss'], logits, lbl, nm, w_water)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                ep_loss += float(loss.item())
                n_batch += 1

            scheduler.step()

            tv0 = time.time()
            preds_ep = predict_whole(model, val_ds, DEVICE)
            m_ep = evaluate_from_preds(preds_ep)
            val_time_total += time.time() - tv0

            lr_now = optimizer.param_groups[0]['lr']
            print(f"[{name}] Epoch {epoch:02d}/{EPOCHS} | loss={ep_loss/max(n_batch,1):.4f} "
                  f"| val Dice={m_ep['Dice']:.4f} IoU={m_ep['IoU']:.4f} "
                  f"| areaRelErr={m_ep['area_rel_err']:.4f} | lr={lr_now:.2e}")

            history.append(dict(epoch=epoch,
                                loss=ep_loss / max(n_batch, 1),
                                dice=m_ep['Dice'], iou=m_ep['IoU'],
                                f1=m_ep['F1'],
                                area_rel_err=m_ep['area_rel_err']))

            if m_ep['Dice'] > best_dice + 1e-6:
                best_dice = m_ep['Dice']
                best_epoch = epoch
                patience_cnt = 0
                torch.save({
                    'model': model.state_dict(),
                    'group': name,
                    'input_mode': group['input_mode'],
                    'filter_method': group['filter_method'],
                    'loss_type': group['loss'],
                    'in_ch': in_ch,
                    'epoch': epoch,
                    'val_dice_new': best_dice,
                }, ckpt_path)
                print(f"[{name}]   -> 新的最佳权重已保存 (Dice={best_dice:.4f})")
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE:
                    print(f"[{name}] 早停触发: 连续{PATIENCE}轮验证Dice未提升")
                    break

        train_time = (time.time() - t0) / 60.0
        avg_val_time = (val_time_total / max(len(history), 1)) / 60.0
        hist_df = pd.DataFrame(history)
        hist_df.to_csv(hist_path, index=False, encoding='utf-8-sig')
        print(f"[{name}] 训练历史已保存: {hist_path}")

    print(f"[{name}] 训练阶段结束 | 最佳epoch={best_epoch} | 用时={train_time:.1f} min"
          f"{' (续训)' if resumed else ''}")

    # ================= 2. 后处理参数测试 =================
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model'])
    final_preds = predict_whole(model, val_ds, DEVICE)   # 概率图只算一次，多个参数组合复用

    # 先算"方案统一口径"参考指标（必须在任何参数改动前算）
    _set_postproc_params(PP_UNIFIED_THR, PP_UNIFIED_MIN_CC, PP_UNIFIED_SIGMA)
    m_unified = evaluate_from_preds(final_preds)

    if not PER_GROUP_POSTPROC_TUNING:
        chosen = dict(name='统一参数(方案原口径)', THR=PP_UNIFIED_THR,
                      MIN_CC=PP_UNIFIED_MIN_CC, GAUSS_SIGMA=PP_UNIFIED_SIGMA)
        final_metrics = m_unified
        print(f"[{name}] PER_GROUP_POSTPROC_TUNING=False，采用方案统一后处理参数")
    else:
        print(f"\n[{name}] 开始测试不同后处理参数组合...")
        print("-" * 88)
        print(f"{'参数组合':<22} | {'Dice':>7} | {'IoU':>7} | {'面积相对误差':>12} | "
              f"{'预测面积':>10} | {'真值面积':>10}")
        print("-" * 88)

        chosen = None
        best_err = float('inf')

        for p in POSTPROC_CANDIDATES:
            _set_postproc_params(p['THR'], p['MIN_CC'], p['GAUSS_SIGMA'])
            m = evaluate_from_preds(final_preds)

            print(f"{p['name']:<22} | {m['Dice']:>7.4f} | {m['IoU']:>7.4f} | "
                  f"{_fmt_pct(m['area_rel_err']):>12} | {m['area_pred']:>10} | {m['area_gt']:>10}")

            # 选择规则：Dice 不低于门槛的前提下，面积相对误差最小
            # area_rel_err 为 NaN 时比较结果为 False，天然不会被选中
            if m['Dice'] >= PP_DICE_GATE and m['area_rel_err'] < best_err:
                best_err = m['area_rel_err']
                chosen = p

        print("-" * 88)

        if chosen is None:
            # 【修复-严重】兜底：无候选通过 Dice 门槛，回退方案统一参数，
            # 否则 final_metrics 为 None 会在后面 row.update 时崩溃
            print(f"[{name}] [警告] 无参数组合满足 Dice>={PP_DICE_GATE}，"
                  f"回退方案统一口径(0.5/10/1.0)")
            chosen = dict(name='统一参数(兜底)', THR=PP_UNIFIED_THR,
                          MIN_CC=PP_UNIFIED_MIN_CC, GAUSS_SIGMA=PP_UNIFIED_SIGMA)
            final_metrics = m_unified
            best_err = m_unified['area_rel_err']
        else:
            # 用选定参数重算，保证 final_metrics 与实际落盘口径一致
            _set_postproc_params(chosen['THR'], chosen['MIN_CC'], chosen['GAUSS_SIGMA'])
            final_metrics = evaluate_from_preds(final_preds)

        print(f"[{name}] 自动选定最优参数: {chosen['name']} "
              f"(面积相对误差: {_fmt_pct(best_err)})")
        print(f"[{name}] 统一口径参考: Dice={m_unified['Dice']:.4f} "
              f"IoU={m_unified['IoU']:.4f} "
              f"面积相对误差={_fmt_pct(m_unified['area_rel_err'])}")
        print("-" * 88)

    # 参数写回（保证后续保存与总表一致）
    _set_postproc_params(chosen['THR'], chosen['MIN_CC'], chosen['GAUSS_SIGMA'])

    print(f"\n[{name}] 最终指标(选定参数): Dice={final_metrics['Dice']:.4f} "
          f"IoU={final_metrics['IoU']:.4f} F1={final_metrics['F1']:.4f} "
          f"面积相对误差={final_metrics['area_rel_err']:.4f}")

    # 训练历史落盘（续训时已存在，重写一次保证格式一致）
    if not resumed and history:
        pd.DataFrame(history).to_csv(hist_path, index=False, encoding='utf-8-sig')

    row = dict(group=name, input_mode=group['input_mode'],
               filter_method=group['filter_method'], loss=group['loss'],
               best_epoch=best_epoch, epochs_run=len(history),
               resumed=resumed,
               train_time_min=round(train_time, 1),
               avg_val_time_min=round(avg_val_time, 2),
               pp_param=chosen['name'],
               thr=float(chosen['THR']), min_cc=int(chosen['MIN_CC']),
               gauss_sigma=float(chosen['GAUSS_SIGMA']))
    row.update({k: final_metrics[k] for k in
                ('area_pred', 'area_gt', 'area_abs_err', 'area_rel_err',
                 'OA', 'precision', 'recall', 'F1', 'IoU', 'Dice',
                 'FN_rate', 'FP_rate', 'water_IoU', 'water_Dice',
                 'FN_veg', 'FN_crop', 'FN_build', 'FP_veg', 'FP_crop', 'FP_build')})
    # 统一口径参考列
    row.update(dict(area_rel_err_unified=m_unified['area_rel_err'],
                    Dice_unified=m_unified['Dice'],
                    IoU_unified=m_unified['IoU'],
                    F1_unified=m_unified['F1']))

    # 【修复-致命】原写法 `del a, b if cond else c` 不是合法语法（del 不能跟条件表达式），
    # 会在解析期直接 SyntaxError。改为分开清理，
    # 并用 try/except NameError 兼容"续训分支未定义 preds_ep"
    del train_ds, val_ds, model, optimizer, scheduler, loader, ckpt
    del final_preds
    try:
        del preds_ep          # 仅在"未续训"分支中存在
    except NameError:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return row, ckpt_path, history


# ============================================================
# 9. 保存最优结果
# ============================================================
def save_best_outputs(group, ckpt_path):
    """用最优权重重新推理验证集；后处理参数由调用方通过 _set_postproc_params 设定"""
    os.makedirs(BEST_MASK_DIR, exist_ok=True)
    os.makedirs(BEST_PROB_DIR, exist_ok=True)

    print(f"[阶段2] 保存最优结果使用的后处理参数: "
          f"THR={THR}, MIN_CC={MIN_CC}, GAUSS_SIGMA={GAUSS_SIGMA}")

    set_seed(SEED)
    in_ch = 1 if group['input_mode'] == 'sar' else N_CHANNELS
    model = UNetCBAM(in_ch=in_ch).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt['model'])
    model.eval()

    val_ds = FloodDataset(input_mode=group['input_mode'],
                          filter_method=group['filter_method'],
                          split='val')
    preds = predict_whole(model, val_ds, DEVICE)

    for image_id, r in tqdm(preds.items(), desc="[阶段2] 保存最优结果"):
        prob, valid = r['prob'], r['valid']
        perm = _perm_water(image_id)
        new_mask = postprocess(prob, valid, perm) & valid

        profile = _label_profile(image_id)

        out = np.zeros(new_mask.shape, np.uint8)
        out[new_mask] = 1
        out[~valid] = 255
        prof = profile.copy()
        prof.update(count=1, dtype='uint8', compress='lzw', nodata=255)
        with rasterio.open(os.path.join(BEST_MASK_DIR, f'{image_id}.tif'), 'w', **prof) as dst:
            dst.write(out, 1)

        prob_out = np.where(valid, prob, -9999.0).astype(np.float32)
        prof = profile.copy()
        prof.update(count=1, dtype='float32', compress='lzw', nodata=-9999.0)
        with rasterio.open(os.path.join(BEST_PROB_DIR, f'{image_id}.tif'), 'w', **prof) as dst:
            dst.write(prob_out, 1)

    del val_ds, model, ckpt, preds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 10. 辅助打印：单源 2x2 析因矩阵
# ============================================================
def _print_factorial_matrix(df_single):
    """打印 2x2 析因矩阵：行=滤波，列=损失，格内为 Dice/面积误差"""
    def cell(fm, ls):
        sub = df_single[(df_single['filter_method'] == fm)
                        & (df_single['loss'] == ls)]
        if sub.empty:
            return '    ----    '
        r = sub.iloc[0]
        return f"D={r['Dice']:.4f}/E={_fmt_pct(r['area_rel_err'])}"

    print(f"{'':<8} | {'LossA':<26} | {'LossB':<26}")
    print("-" * 70)
    for fm in ('lee', 'bm3d'):
        print(f"{fm:<8} | {cell(fm, 'A'):<26} | {cell(fm, 'B'):<26}")
    print("-" * 70)
    print("注：D=Dice(新增淹没区)，E=新增面积相对误差，越小越好")


# ============================================================
# 11. 主流程
# ============================================================
def main():
    # 声明全局变量，防止后面的赋值操作引发 UnboundLocalError
    global RESUME_IF_EXISTS

    print("=" * 88)
    print("阶段2：单源2x2析因 + 自动选优 + 多源融合压轴")
    print("=" * 88)
    print(f"设备: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"断点续训: {RESUME_IF_EXISTS} | 逐组后处理调参: {PER_GROUP_POSTPROC_TUNING} "
          f"| Dice门槛: {PP_DICE_GATE} | 融合组强制重训: {FORCE_RETRAIN_FUSION}")

    set_seed(SEED)
    os.makedirs(INTERMEDIATE_DIR, exist_ok=True)

    resume_default = RESUME_IF_EXISTS   # 记录初始值，供 assumptions 与恢复使用

    # ================= 0. 类别权重（所有组共用同一浮点值） =================
    water_ratio, w_water, w_source = compute_class_weights()

    rows = []
    ckpts = {}

    # ================= 1. 第一阶段：单源 2x2 析因（4组） =================
    print("\n" + "=" * 74)
    print(">>> 第一阶段：单源 2x2 交叉实验（滤波 × 损失）<<<")
    print("=" * 74)
    for g in SINGLE_SOURCE_GROUPS:
        row, ckpt_path, hist = train_one_group(g, w_water)
        rows.append(row)
        ckpts[g['name']] = ckpt_path

    # ================= 2. 自动挑出单源冠军配置 =================
    print("\n" + "=" * 74)
    print(">>> 正在根据单源结果自动挑选最优配置 <<<")
    print("=" * 74)

    df_single = pd.DataFrame(rows)

    # 与方案选优优先级一致：面积相对误差 > IoU/Dice > 假阴性率
    df_single_sorted = df_single.sort_values(
        by=['area_rel_err', 'Dice', 'FN_rate'],
        ascending=[True, False, True],
        na_position='last'
    ).reset_index(drop=True)

    best_single_row = df_single_sorted.iloc[0]
    best_filter = best_single_row['filter_method']
    best_loss = best_single_row['loss']

    print("\n单源 2x2 析因矩阵：")
    _print_factorial_matrix(df_single)

    print(f"\n🏆 单源冠军配置: 滤波={best_filter}, 损失={best_loss}")
    print(f"   (来自单源组: {best_single_row['group']}, "
          f"Dice={best_single_row['Dice']:.4f}, "
          f"面积误差={_fmt_pct(best_single_row['area_rel_err'])})")

    # 将冠军配置写入多源融合模板
    FUSION_GROUP_TEMPLATE['filter_method'] = best_filter
    FUSION_GROUP_TEMPLATE['loss'] = best_loss

    # ================= 3. 第二阶段：多源融合（用冠军配置） =================
    print("\n" + "=" * 88)
    print(f">>> 第二阶段：多源融合，使用单源最优配置 ({best_filter} + {best_loss}) <<<")
    print("=" * 88)

    fusion_name = FUSION_GROUP_TEMPLATE['name']

    # 关键：融合组可强制重训，避免历史错误配置的权重干扰。
    # 注意：重训前先把旧权重与历史改名归档（保留、不删除），
    #      这样既满足"不覆盖已有权重"，又保证不受旧配置影响。
    _old_resume = RESUME_IF_EXISTS
    if FORCE_RETRAIN_FUSION:
        moved = _archive_run_files(fusion_name)
        if moved:
            print(f"[{fusion_name}] 旧权重已归档（保留）：{moved}")
        RESUME_IF_EXISTS = False
        print(f"[{fusion_name}] 已临时关闭断点续训，本次将重新训练")

    try:
        row_fusion, ckpt_fusion, hist_fusion = train_one_group(FUSION_GROUP_TEMPLATE, w_water)
    finally:
        # 无论融合组训练成功或异常，都必须恢复全局开关，
        # 避免影响其他组的断点续训行为
        RESUME_IF_EXISTS = _old_resume
        print(f"[阶段2] 断点续训开关已恢复为 {RESUME_IF_EXISTS}")

    rows.append(row_fusion)
    ckpts[fusion_name] = ckpt_fusion

    # 全部实际运行过的组（单源4 + 融合1）
    all_groups = list(SINGLE_SOURCE_GROUPS) + [dict(FUSION_GROUP_TEMPLATE)]

    # ================= 4. 最终 5 组合并选优 =================
    df = pd.DataFrame(rows)

    ranked = df.sort_values(
        by=['area_rel_err', 'Dice', 'FN_rate'],
        ascending=[True, False, True],
        na_position='last'
    ).reset_index(drop=True)
    ranked['rank'] = np.arange(1, len(ranked) + 1)

    if df['area_gt'].fillna(0).sum() == 0:
        print("\n[严重警告] 所有实验组验证集新增淹没真值面积均为0，"
              "area_rel_err 全为 NaN，选优已退化为按 Dice / FN_rate 排序。")

    best_group = ranked.iloc[0]['group']
    df = df.merge(ranked[['group', 'rank']], on='group', how='left')
    df['is_best'] = (df['group'] == best_group)
    df = df.sort_values('rank').reset_index(drop=True)

    df.to_csv(COMPARISON_CSV, index=False, encoding='utf-8-sig')
    print(f"\n[阶段2] 对比总表已保存: {COMPARISON_CSV}")

    # ---------------- 保存最优结果 ----------------
    best_cfg = next(g for g in all_groups if g['name'] == best_group)
    best_row = df[df['group'] == best_group].iloc[0]

    if FORCE_SAVE_POSTPROC is not None:
        thr, mcc, gs = FORCE_SAVE_POSTPROC
        print(f"[阶段2] FORCE_SAVE_POSTPROC 生效，强制参数: {thr}/{mcc}/{gs}")
    else:
        thr = float(best_row['thr'])
        mcc = int(best_row['min_cc'])
        gs = float(best_row['gauss_sigma'])
    _set_postproc_params(thr, mcc, gs)

    print(f"\n[阶段2] 最优方案: {best_group} "
          f"(input_mode={best_cfg['input_mode']}, "
          f"filter={best_cfg['filter_method']}, loss={best_cfg['loss']})")
    save_best_outputs(best_cfg, ckpts[best_group])
    print(f"[阶段2] 最优掩码目录: {BEST_MASK_DIR}")
    print(f"[阶段2] 最优概率目录: {BEST_PROB_DIR}")

    _set_postproc_params(thr, mcc, gs)

    # ---------------- 假设文件 ----------------
    per_group = [{k: _to_py(v) for k, v in r.items()} for r in df.to_dict('records')]

    assumptions = dict(
        stage=2,
        device=str(DEVICE),
        seed=SEED,
        n_groups=len(all_groups),
        design=dict(
            single_source='2x2 析因：{lee, bm3d} × {LossA, LossB}，输入通道=1(单SAR)',
            fusion='8通道融合，采用单源冠军的 {filter_method, loss} 组合',
            champion_selected_by='新增面积相对误差 > Dice > 假阴性率 (NaN排末位)',
            single_source_champion=dict(
                group=best_single_row['group'],
                filter_method=best_filter,
                loss=best_loss,
                dice=_to_py(best_single_row['Dice']),
                area_rel_err=_to_py(best_single_row['area_rel_err']),
            ),
        ),
        batch_size=BATCH_SIZE,
        epochs_max=EPOCHS,
        optimizer='AdamW',
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        scheduler='CosineAnnealingLR',
        early_stop_patience=PATIENCE,
        early_stop_metric='验证集整图拼接 + 完整后处理后的 新增淹没区Dice（全局累计）',
        early_stop_postproc='固定使用方案统一参数(0.5/10/1.0)，各组一致',
        resume_if_exists=resume_default,
        force_retrain_fusion=FORCE_RETRAIN_FUSION,
        resume_note='融合组强制重训前会先把旧权重/历史改名为 .bak_时间戳 归档保留；'
                    '续训时若配置不匹配同样先归档再重训，不再中断整轮实验',
        train_water_ratio=_to_py(water_ratio),
        class_weight_source=w_source,
        class_weight=dict(background=1.0, water=_to_py(w_water), cap=WATER_W_CAP,
                          note='所有实验组共用同一浮点权重'),
        loss_A=dict(formula='weighted_CE + 0.5*Dice + 0.5*SobelBoundary',
                    weights='1:0.5:0.5'),
        loss_B=dict(formula='Tversky + 0.5*Focal',
                    tversky_alpha=TVERSKY_ALPHA, tversky_beta=TVERSKY_BETA,
                    focal_gamma=FOCAL_GAMMA, weights='1:0.5'),
        augmentation=dict(
            order='geometric -> MixUp',
            mixup_alpha=MIXUP_ALPHA, mixup_prob=MIXUP_PROB,
            rotate_deg=ROT_DEG, rotate_prob=ROT_PROB, hflip_prob=HFLIP_PROB,
        ),
        postprocess=dict(
            unified_params=dict(THR=PP_UNIFIED_THR, MIN_CC=PP_UNIFIED_MIN_CC,
                                GAUSS_SIGMA=PP_UNIFIED_SIGMA),
            per_group_tuning=PER_GROUP_POSTPROC_TUNING,
            candidates=[{k: _to_py(v) for k, v in c.items()} for c in POSTPROC_CANDIDATES],
            dice_gate=PP_DICE_GATE,
            selection_rule='Dice不低于门槛的候选中，取面积相对误差最小者；'
                           '无候选通过则回退统一参数',
            order=['THR二值化', '形态学开运算', '形态学闭运算',
                   '过滤<MIN_CC像素连通域', 'GAUSS_SIGMA像素高斯平滑',
                   'THR再二值化', '扣除永久水体'],
            note='per_group_tuning=True 与方案"统一后处理"的控制变量要求冲突，'
                 '已同时记录 *_unified 参考列供论文使用统一口径表',
        ),
        metrics=dict(
            pixel_level='所有验证图累计全局混淆矩阵统一计算（非逐图平均）',
            noidata_rule='tn/wtn 均与 region 取交集，NoData 不计入任何混淆矩阵项',
            area_unit='像素',
            area_rel_err='绝对误差 / 真值新增面积；真值面积为0时记为NaN，不参与选优首位',
            gt_new_def='标签水体 - 永久水体',
        ),
        groups=[dict(name=g['name'], input_mode=g['input_mode'],
                     filter_method=g['filter_method'], loss=g['loss'])
                for g in all_groups],
        channel_names=CHANNEL_NAMES,
        selection_priority='新增面积相对误差 > IoU/Dice > 假阴性率 (NaN排末位)',
        best_group=best_group,
        best_ckpt=ckpts[best_group],
        best_postproc=dict(THR=_to_py(thr), MIN_CC=_to_py(mcc), GAUSS_SIGMA=_to_py(gs),
                           source='FORCE_SAVE_POSTPROC' if FORCE_SAVE_POSTPROC else 'best_group_tuned'),
        best_pred_mask_dir=BEST_MASK_DIR,
        best_prob_dir=BEST_PROB_DIR,
        comparison_csv=COMPARISON_CSV,
        history_csv_template=os.path.join(INTERMEDIATE_DIR, 'stage2_history_{group}.csv'),
        model_save_template=os.path.join(INTERMEDIATE_DIR, 'stage2_model_{group}.pth'),
        archive_note='归档文件命名为 *.bak_YYYYmmdd_HHMMSS.*，保留不删除',
        per_group_result=per_group,
        notes=[
            '所有实验组共用同一随机种子42、同一划分清单、同一类别权重',
            '早停指标固定用方案统一后处理参数计算，各组口径一致',
            '单源4组构成2x2析因，可分离"滤波"与"损失"各自的贡献',
            '融合组不参与冠军挑选，仅用于验证多源融合的增益',
            '新增淹没区真值 = 标签水体 - 永久水体',
            '面积单位为像素，阶段4转地理面积时不可直接复用',
        ],
    )

    try:
        json.dumps(assumptions, ensure_ascii=False)
    except TypeError as e:
        raise RuntimeError(f"assumptions 存在不可序列化对象: {e}")

    with open(ASSUMPTIONS_JSON, 'w', encoding='utf-8') as f:
        json.dump(assumptions, f, ensure_ascii=False, indent=2)
    print(f"[阶段2] 假设文件已保存: {ASSUMPTIONS_JSON}")

    # ---------------- 表1：调参口径对比表 ----------------
    print("\n" + "=" * 88)
    print("表1 调参口径对比表（每组使用自己选定的后处理参数；选优依据此表）")
    print("=" * 88)
    show_cols = ['rank', 'group', 'is_best', 'input_mode', 'filter_method', 'loss',
                 'pp_param', 'area_rel_err', 'Dice', 'IoU', 'F1',
                 'FN_rate', 'FP_rate', 'OA', 'best_epoch', 'resumed']
    show_cols = [c for c in show_cols if c in df.columns]
    print(df[show_cols].round(4).to_string(index=False, na_rep='N/A'))

    # ---------------- 表2：统一口径参考表 ----------------
    print("\n" + "=" * 88)
    print("表2 统一口径参考表（全部使用方案原口径 0.5/10/1.0，控制变量更严格）")
    print("=" * 88)
    unified_cols = ['group', 'area_rel_err_unified', 'Dice_unified',
                    'IoU_unified', 'F1_unified']
    unified_cols = [c for c in unified_cols if c in df.columns]
    print(df[unified_cols].round(4).to_string(index=False, na_rep='N/A'))

    print("\n" + "-" * 88)
    print("单源 2x2 析因矩阵")
    print("-" * 88)
    _print_factorial_matrix(df[df['group'].isin([g['name'] for g in SINGLE_SOURCE_GROUPS])])

    print("\n" + "-" * 88)
    print("面积精度（单位：像素）")
    print("-" * 88)
    print(df[['group', 'area_pred', 'area_gt', 'area_abs_err', 'area_rel_err']]
          .round(4).to_string(index=False, na_rep='N/A'))

    print("\n" + "-" * 88)
    print("分地物误差分析（假阴率 / 假阳率）")
    print("-" * 88)
    print(df[['group', 'FN_veg', 'FN_crop', 'FN_build', 'FP_veg', 'FP_crop', 'FP_build']]
          .round(4).to_string(index=False))

    print("\n" + "=" * 88)
    print(f"最终最优方案: ★ {best_group} ★")
    print("=" * 88)
    print(f"权重文件  : {ckpts[best_group]}")
    print(f"后处理参数: THR={thr}, MIN_CC={mcc}, GAUSS_SIGMA={gs}")
    print(f"预测掩码  : {BEST_MASK_DIR}")
    print(f"概率图    : {BEST_PROB_DIR}")

    print("\n" + "=" * 88)
    print("本次实验口径清单")
    print("=" * 88)
    print(f"随机种子          : {SEED}")
    print(f"设备              : {DEVICE}")
    print(f"实验组数          : {len(all_groups)} (单源{len(SINGLE_SOURCE_GROUPS)} + 融合1)")
    print(f"单源冠军配置      : {best_filter} + {best_loss} (来自{best_single_row['group']})")
    print(f"输入通道          : 单SAR=1(第4通道) / 融合=8")
    print(f"损失A             : weighted_CE + 0.5*Dice + 0.5*SobelBoundary")
    print(f"损失B             : Tversky(α={TVERSKY_ALPHA},β={TVERSKY_BETA}) + 0.5*Focal(γ={FOCAL_GAMMA})")
    print(f"类别权重          : 背景=1.0, 水体={w_water:.4f} (上限{WATER_W_CAP})")
    print(f"优化器/调度       : AdamW(lr={LR}, wd={WEIGHT_DECAY}) + CosineAnnealingLR")
    print(f"批次/轮次/早停    : {BATCH_SIZE} / {EPOCHS} / patience={PATIENCE}")
    print(f"早停后处理口径    : 统一 0.5/10/1.0（各组一致）")
    print(f"每组调参          : {PER_GROUP_POSTPROC_TUNING} (Dice门槛={PP_DICE_GATE})")
    print(f"融合组强制重训    : {FORCE_RETRAIN_FUSION}（旧权重归档保留）")
    print(f"评估口径          : 全局混淆矩阵；NoData(255) 全程排除")
    print(f"面积单位          : 像素")
    print(f"选优优先级        : 面积相对误差 > IoU/Dice > 假阴性率")
    print("阶段2完成。")


if __name__ == '__main__':
    main()