# -*- coding: utf-8 -*-
"""
阶段3：淹没强度分级 + 误差灵敏度分析（两段式：先算后画）
================================================
依赖库：
    pip install numpy pandas rasterio matplotlib tqdm

运行方式（三种，任选）：
    # 方式1：一条命令跑完（默认，同进程两段式）
    python stage3_intensity.py

    # 方式2：进程级隔离（Windows 闪退时的终极方案，推荐）
    #   PowerShell:
    $env:STAGE3_PHASE="compute"; python stage3_intensity.py
    $env:STAGE3_PHASE="plot";    python stage3_intensity.py
    #   CMD:
    set STAGE3_PHASE=compute && python stage3_intensity.py
    set STAGE3_PHASE=plot    && python stage3_intensity.py

    # 方式3：环境变量不设，等价于 both

为什么需要两段式：
    Windows 下 rasterio(底层 libgdal, C++) 与 matplotlib(底层 C) 在
    同一进程内交替调用时可能触发段错误而静默闪退。本版将流程拆为：
        阶段A(compute): 只做栅格读取与数值计算，【完全不导入 matplotlib】
        阶段B(plot)   : 只读临时文件出图，【完全不触碰 rasterio】
    延迟导入确保 compute 模式下 matplotlib 根本不会被加载。

输入：
    ./intermediate_results/stage2_best_pred_mask/{image_id}.tif
        1=新增淹没, 0=背景, 255=NoData

输出目录：./intermediate_results/stage3_results/
    # 阶段A
    temp_grids.npy                  各影像等级网格（object数组，allow_pickle）
    temp_grids_meta.json            与 temp_grids.npy 同序的影像信息
    stage3_intensity_stats.csv
    stage3_cells_detail.csv
    stage3_sensitivity_stats.csv
    stage3_assumptions.json
    # 阶段B
    stage3_intensity_map_{id}.png
    stage3_intensity_overview.png
    stage3_sensitivity_curve.png

本版修改：
    【改造1】main() 拆为 phase_compute() / phase_plot()
    【改造2】matplotlib 延迟导入：compute 模式全程不加载
    【改造3】等级网格经 temp_grids.npy 落盘，plot 模式零 rasterio 依赖
    【改造4】每画 20 张图 plt.close('all') + gc.collect()
    【改造5】STAGE3_PHASE 环境变量支持进程级隔离

沿用补丁：
    【致命】ABS_AREA_UPGRADE_THRESHOLD: 3000 -> 500
    【严重】MC 中 sim = clip(sim, 0, valid_px)
    【加固】上调阈值可达性自检
    【C方案】参考线取最优组；双线(表1/表2)+插值标注
    【地理】pixel_area_m2 自适应；无CRS退化为像素计数
    【英文】所有图表文字英文，无中文字形
"""

import os
import gc
import json
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
# ---------- 运行阶段 ----------
# 'both'    : 同进程先算后画（默认）
# 'compute' : 只计算并落盘
# 'plot'    : 只读临时文件出图
PHASE = os.environ.get('STAGE3_PHASE', 'both').strip().lower()
if PHASE not in ('both', 'compute', 'plot'):
    print(f"[警告] 未知 STAGE3_PHASE='{PHASE}'，回退为 'both'")
    PHASE = 'both'

# ---------- 路径 ----------
MASK_DIR = r'./intermediate_results/stage2_best_pred_mask'
OUT_DIR  = r'./intermediate_results/stage3_results'
STAGE2_ASSUMPTIONS = r'./intermediate_results/stage2_assumptions.json'
STAGE2_COMPARISON  = r'./intermediate_results/stage2_comparison_result.csv'

TEMP_GRIDS = os.path.join(OUT_DIR, 'temp_grids.npy')
TEMP_META  = os.path.join(OUT_DIR, 'temp_grids_meta.json')

# ---------- 网格 ----------
GRID_SIZE  = 100
GRID_STRIDE = 100
MAX_NODATA_RATIO = 0.5

# ---------- 分级阈值 ----------
THR_LEVEL1 = 0.10
THR_LEVEL2 = 0.25
THR_LEVEL3 = 0.50
LEVEL0_IF_EMPTY = True

# ---------- 辅助上调规则 ----------
UPGRADE_RULE_MODE = 'absolute'
ABS_AREA_UPGRADE_THRESHOLD = 500    # 像素（1级上限=1000px，故500可达）
RELATIVE_MULTIPLIER = 2.0

# ---------- 蒙特卡洛 ----------
MC_RUNS = 10000        # 冒烟测试可改 500
MC_SIGMAS = (0.05, 0.10, 0.15, 0.20)
SEED = 42

# ---------- 绘图 ----------
SAVE_PER_IMAGE_PNG = True
MAX_PNG_IMAGES = 0
OVERVIEW_TOP_K = 12
DPI = 300
SHOW_STAGE2_REF = True
CLOSE_ALL_EVERY = 20     # 每画 N 张图强制 plt.close('all') + gc.collect()

# ---------- 地理坐标 ----------
REPORT_NO_GEOREF_ONCE = True

# ---------- 等级命名（全英文） ----------
LEVEL_NAMES = ['None', 'General', 'Relatively Strong', 'Strong', 'Extremely Strong']
LEVEL_COLORS = ['#e6e6e6', '#fee8c8', '#fdbb84', '#e34a33', '#7f0000']

# ---------- matplotlib 延迟导入缓存 ----------
_MPL = {}


# ============================================================
# 0. 工具函数
# ============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def _init_mpl():
    """
    按需导入 matplotlib（延迟导入）

    关键：compute 阶段永远不会调用本函数，因此 matplotlib 及其底层 C 库
          在整个纯计算流程中不会被加载，从根本上避免与 GDAL 共存。
    """
    if _MPL:
        return _MPL

    import matplotlib
    matplotlib.use('Agg')          # 必须在 pyplot 之前
    import matplotlib.pyplot as mpl_plt
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    mpl_plt.rcParams['font.family'] = 'sans-serif'
    mpl_plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'sans-serif']
    mpl_plt.rcParams['axes.unicode_minus'] = False

    _MPL.update(plt=mpl_plt, ListedColormap=ListedColormap,
                BoundaryNorm=BoundaryNorm, Patch=Patch)
    print(f"[阶段3][plot] matplotlib 已加载 (backend=Agg, "
          f"font={mpl_plt.rcParams['font.sans-serif'][0]})")
    return _MPL


def _num(x):
    """安全转 float，失败或 NaN 返回 None"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _to_py(v):
    """numpy 标量 -> Python 原生类型，保证 JSON 可序列化"""
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _sanitize(obj):
    """递归清洗：numpy 标量 / NaN -> JSON 友好类型"""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return _to_py(obj)


# ============================================================
# 1. 栅格读取与像素面积（仅 compute 阶段使用）
# ============================================================
def compute_pixel_area(transform, crs):
    """
    像素面积 = |det(J)|, J 为 transform 的 2x2 线性部分
        | a b |
        | d e |  -> det = a*e - b*d
    投影坐标系需乘以线性单位换算系数的平方。
    """
    info = dict(pixel_area_m2=None, has_georef=False, reason='',
                res_x=None, res_y=None, crs_str=None)

    if transform is None:
        info['reason'] = '缺少 transform'
        return info

    info['res_x'] = abs(float(transform.a))
    info['res_y'] = abs(float(transform.e))

    det = abs(float(transform.a) * float(transform.e)
              - float(transform.b) * float(transform.d))
    if det == 0:
        info['reason'] = 'transform 行列式为 0，无法确定像素面积'
        return info

    if crs is None:
        info['reason'] = '缺少 CRS（无地理参考），退化为像素计数'
        return info

    try:
        info['crs_str'] = crs.to_string() if hasattr(crs, 'to_string') else str(crs)
    except Exception:
        info['crs_str'] = str(crs)

    try:
        if not crs.is_projected:
            info['reason'] = '地理坐标系（度为面积单位），退化为像素计数'
            return info

        factor = 1.0
        luf = getattr(crs, 'linear_units_factor', None)
        if isinstance(luf, (tuple, list)) and len(luf) >= 2:
            try:
                factor = float(luf[1])
            except (TypeError, ValueError):
                factor = 1.0
        elif luf is not None:
            try:
                factor = float(luf)
            except (TypeError, ValueError):
                factor = 1.0

        info['pixel_area_m2'] = det * factor * factor
        info['has_georef'] = True
        info['reason'] = f'投影坐标系，线性单位换算系数={factor:g}'
    except Exception as e:
        info['reason'] = f'CRS 解析失败: {e}'

    return info


def check_upgrade_threshold_reachable():
    """上调阈值可达性自检"""
    if UPGRADE_RULE_MODE not in ('absolute', 'both'):
        return

    max_l1_area = THR_LEVEL1 * GRID_SIZE * GRID_SIZE
    if ABS_AREA_UPGRADE_THRESHOLD >= max_l1_area:
        print("=" * 78)
        print("[严重警告] 上调规则永不触发！")
        print(f"  单元面积      = {GRID_SIZE}×{GRID_SIZE} = {GRID_SIZE**2} px")
        print(f"  1级最大面积   = {max_l1_area:.0f} px (占比 {THR_LEVEL1:.0%})")
        print(f"  当前上调阈值  = {ABS_AREA_UPGRADE_THRESHOLD} px")
        print("=" * 78)
    else:
        lo = ABS_AREA_UPGRADE_THRESHOLD
        print(f"[阶段3] 上调规则可达性检查通过："
              f"触发区间为 {lo} < 面积 < {max_l1_area:.0f} px "
              f"（占比 {lo/GRID_SIZE**2:.1%} ~ {THR_LEVEL1:.0%}）")


def list_masks(mask_dir):
    """列出预测掩码文件，返回 {image_id: path}"""
    if not os.path.isdir(mask_dir):
        raise FileNotFoundError(f"掩码目录不存在: {mask_dir}")
    out = {}
    for fn in sorted(os.listdir(mask_dir)):
        if fn.lower().endswith(('.tif', '.tiff')):
            out[str(os.path.splitext(fn)[0])] = os.path.join(mask_dir, fn)
    if not out:
        raise FileNotFoundError(f"掩码目录为空: {mask_dir}")
    print(f"[阶段3] 发现 {len(out)} 个预测掩码文件")
    return out


def read_mask(path):
    """读取预测掩码，返回 (water_bool, valid_bool, profile, geo_info)"""
    import rasterio   # 局部导入，确保仅 compute 阶段加载 GDAL

    with rasterio.open(path) as src:
        arr = src.read(1)
        profile = src.profile.copy()
        nodata = src.nodata
        transform = src.transform
        crs = src.crs

    if nodata is None:
        nodata = 255

    valid = (arr != nodata)
    water = valid & (arr.astype(np.float32) > 0.5)

    uniq = np.unique(arr)
    unexpected = [v for v in uniq.tolist()
                  if v not in (0, 1) and v != nodata
                  and not (isinstance(v, float) and math.isnan(v))]
    if unexpected:
        warnings.warn(f"{os.path.basename(path)} 存在非 {{0,1,{nodata}}} 取值: "
                      f"{unexpected[:5]}，按 >0.5 判为水体")

    geo = compute_pixel_area(transform, crs)
    return water, valid, profile, geo


def iter_grids(h, w, size, stride):
    """生成网格切片，边缘不足 size×size 的直接丢弃"""
    rows = range(0, h - size + 1, stride)
    cols = range(0, w - size + 1, stride)
    for i, r0 in enumerate(rows):
        for j, c0 in enumerate(cols):
            yield i, j, r0, c0, r0 + size, c0 + size


def classify_level(ratio, abs_area, mean_area=None):
    """按「占比 + 绝对像素数」分级，始终按像素判定"""
    ratio = np.clip(np.asarray(ratio, dtype=np.float64), 0.0, 1.0)
    abs_area = np.asarray(abs_area, dtype=np.float64)

    lvl = np.ones(ratio.shape, dtype=np.int8)
    lvl[ratio >= THR_LEVEL1] = 2
    lvl[ratio >= THR_LEVEL2] = 3
    lvl[ratio >= THR_LEVEL3] = 4

    if LEVEL0_IF_EMPTY:
        lvl[abs_area <= 0] = 0

    if UPGRADE_RULE_MODE in ('absolute', 'both'):
        m = (abs_area > ABS_AREA_UPGRADE_THRESHOLD) & (lvl == 1)
        lvl[m] = 2

    if UPGRADE_RULE_MODE in ('relative', 'both') and mean_area is not None and mean_area > 0:
        m = (abs_area > RELATIVE_MULTIPLIER * mean_area) & (lvl >= 1) & (lvl <= 3)
        lvl[m] = lvl[m] + 1

    return lvl.astype(np.int8)


def analyze_image(image_id, path):
    """对单张影像做网格分级，返回 (cells, level_grid, info)"""
    water, valid, profile, geo = read_mask(path)
    h, w = water.shape

    if h < GRID_SIZE or w < GRID_SIZE:
        print(f"[警告] {image_id} 尺寸 {h}x{w} < {GRID_SIZE}，无法分级，跳过")
        return [], None, dict(image_id=image_id, skipped=True,
                              reason=f'size {h}x{w} < {GRID_SIZE}',
                              has_georef=False, pixel_area_m2=None,
                              total_water_px=0)

    n_row_units = (h - GRID_SIZE) // GRID_STRIDE + 1
    n_col_units = (w - GRID_SIZE) // GRID_STRIDE + 1
    level_grid = np.full((n_row_units, n_col_units), np.nan, dtype=np.float32)

    pixel_area_m2 = geo['pixel_area_m2']

    raw_cells = []
    for i, j, r0, c0, r1, c1 in iter_grids(h, w, GRID_SIZE, GRID_STRIDE):
        v = valid[r0:r1, c0:c1]
        n_valid = int(v.sum())
        n_total = int(v.size)

        if (n_total - n_valid) / n_total > MAX_NODATA_RATIO:
            continue
        if n_valid == 0:
            continue

        n_water = int((water[r0:r1, c0:c1] & v).sum())
        cell = dict(
            image_id=image_id,
            row_idx=i, col_idx=j,
            top=r0, left=c0,
            valid_px=n_valid,
            water_px=n_water,
            ratio=n_water / n_valid,
            pixel_area_m2=np.nan if pixel_area_m2 is None else float(pixel_area_m2),
            water_area_m2=(np.nan if pixel_area_m2 is None
                           else float(n_water) * pixel_area_m2),
            valid_area_m2=(np.nan if pixel_area_m2 is None
                           else float(n_valid) * pixel_area_m2),
        )
        raw_cells.append(cell)

    if not raw_cells:
        print(f"[警告] {image_id} 无有效单元，跳过")
        return [], None, dict(image_id=image_id, skipped=True,
                              reason='no valid cell',
                              has_georef=geo['has_georef'],
                              pixel_area_m2=pixel_area_m2,
                              total_water_px=0)

    mean_area = float(np.mean([c['water_px'] for c in raw_cells]))

    ratios = np.array([c['ratio'] for c in raw_cells], dtype=np.float64)
    areas = np.array([c['water_px'] for c in raw_cells], dtype=np.float64)
    final_lvl = classify_level(ratios, areas, mean_area)

    base_only = np.ones(ratios.shape, dtype=np.int8)
    base_only[ratios >= THR_LEVEL1] = 2
    base_only[ratios >= THR_LEVEL2] = 3
    base_only[ratios >= THR_LEVEL3] = 4
    if LEVEL0_IF_EMPTY:
        base_only[areas <= 0] = 0

    for k, c in enumerate(raw_cells):
        c['level_base'] = int(base_only[k])
        c['level_final'] = int(final_lvl[k])
        c['upgraded'] = bool(final_lvl[k] > base_only[k])
        level_grid[c['row_idx'], c['col_idx']] = float(final_lvl[k])

    info = dict(
        image_id=image_id,
        skipped=False,
        height=int(h), width=int(w),
        n_cells=len(raw_cells),
        n_upgraded=int(sum(1 for c in raw_cells if c['upgraded'])),
        n_row_units=int(n_row_units), n_col_units=int(n_col_units),
        mean_water_area_px=mean_area,
        total_water_px=int(sum(c['water_px'] for c in raw_cells)),
        has_georef=bool(geo['has_georef']),
        pixel_area_m2=pixel_area_m2,
        geo_reason=geo['reason'],
        crs_str=geo.get('crs_str'),
    )
    return raw_cells, level_grid, info


# ============================================================
# 2. 统计与灵敏度（纯 numpy/pandas）
# ============================================================
def summarize_cells(all_cells, infos):
    """生成逐影像统计表（含 ALL 行）与单元明细表"""
    df_cells = pd.DataFrame(all_cells)
    if df_cells.empty:
        return pd.DataFrame(), pd.DataFrame()

    df_cells['ratio_pct'] = (df_cells['ratio'] * 100).round(4)

    rows = []
    for info in infos:
        iid = info['image_id']
        if info.get('skipped'):
            row = dict(image_id=iid, skipped=True, n_cells=0, n_valid_px=0,
                       n_upgraded=0, has_georef=info.get('has_georef', False),
                       pixel_area_m2=np.nan,
                       total_water_area_m2=np.nan,
                       total_valid_area_m2=np.nan,
                       total_water_area_km2=np.nan)
            for k in range(5):
                row[f'L{k}_count'] = 0
                row[f'L{k}_share_all'] = np.nan
                if k >= 1:
                    row[f'L{k}_share_flooded'] = np.nan
            rows.append(row)
            continue

        sub = df_cells[df_cells['image_id'] == iid]
        lv = sub['level_final'].to_numpy()
        n_cells = lv.size
        n_flooded = int((lv >= 1).sum())

        pa = info.get('pixel_area_m2')
        row = dict(image_id=iid, skipped=False, n_cells=int(n_cells),
                   n_valid_px=int(sub['valid_px'].sum()),
                   n_upgraded=int(sub['upgraded'].sum()),
                   has_georef=bool(info.get('has_georef', False)),
                   pixel_area_m2=np.nan if pa is None else float(pa))
        if pa is not None:
            row['total_water_area_m2'] = float(sub['water_area_m2'].sum())
            row['total_valid_area_m2'] = float(sub['valid_area_m2'].sum())
            row['total_water_area_km2'] = row['total_water_area_m2'] / 1e6
        else:
            row['total_water_area_m2'] = np.nan
            row['total_valid_area_m2'] = np.nan
            row['total_water_area_km2'] = np.nan

        for k in range(5):
            row[f'L{k}_count'] = int((lv == k).sum())
            row[f'L{k}_share_all'] = (
                row[f'L{k}_count'] / n_cells if n_cells > 0 else np.nan)
            if k >= 1:
                row[f'L{k}_share_flooded'] = (
                    row[f'L{k}_count'] / n_flooded if n_flooded > 0 else np.nan)
        rows.append(row)

    df_image = pd.DataFrame(rows)

    valid_infos = [i for i in infos if not i.get('skipped')]
    if valid_infos:
        lv_all = df_cells['level_final'].to_numpy()
        n_all = lv_all.size
        n_flooded_all = int((lv_all >= 1).sum())
        all_geo = all(bool(i.get('has_georef', False)) for i in valid_infos)

        agg = dict(image_id='ALL', skipped=False, n_cells=int(n_all),
                   n_valid_px=int(df_cells['valid_px'].sum()),
                   n_upgraded=int(df_cells['upgraded'].sum()),
                   has_georef=bool(all_geo), pixel_area_m2=np.nan)
        if all_geo:
            agg['total_water_area_m2'] = float(df_cells['water_area_m2'].sum())
            agg['total_valid_area_m2'] = float(df_cells['valid_area_m2'].sum())
            agg['total_water_area_km2'] = agg['total_water_area_m2'] / 1e6
        else:
            agg['total_water_area_m2'] = np.nan
            agg['total_valid_area_m2'] = np.nan
            agg['total_water_area_km2'] = np.nan

        for k in range(5):
            agg[f'L{k}_count'] = int((lv_all == k).sum())
            agg[f'L{k}_share_all'] = (
                agg[f'L{k}_count'] / n_all if n_all > 0 else np.nan)
            if k >= 1:
                agg[f'L{k}_share_flooded'] = (
                    agg[f'L{k}_count'] / n_flooded_all if n_flooded_all > 0 else np.nan)

        df_image = pd.concat([df_image, pd.DataFrame([agg])], ignore_index=True)

    return df_image, df_cells


def run_sensitivity(all_cells, mean_area_map):
    """
    area_sim = area * (1 + N(0, sigma))，截断到 [0, 单元有效像素数]
    纯 numpy，无绘图、无栅格 IO
    """
    if not all_cells:
        return [], []

    rng = np.random.default_rng(SEED)

    areas = np.array([c['water_px'] for c in all_cells], dtype=np.float64)
    valids = np.array([c['valid_px'] for c in all_cells], dtype=np.float64)
    base_lvl = np.array([c['level_final'] for c in all_cells], dtype=np.int8)
    means = np.array([mean_area_map[c['image_id']] for c in all_cells], dtype=np.float64)

    n_cells = areas.size
    print(f"[阶段3] 蒙特卡洛：{n_cells} 个单元 × {MC_RUNS} 次 × {len(MC_SIGMAS)} 个误差水平")

    rows, curve = [], []

    for sigma in MC_SIGMAS:
        mism_cnt = np.zeros(n_cells, dtype=np.int64)
        up_cnt = np.zeros(n_cells, dtype=np.int64)
        down_cnt = np.zeros(n_cells, dtype=np.int64)

        for i in range(n_cells):
            noise = rng.normal(0.0, sigma, MC_RUNS)
            sim = areas[i] * (1.0 + noise)
            sim = np.clip(sim, 0.0, valids[i])

            ratio = sim / valids[i]
            lvl = classify_level(ratio, sim, means[i])

            mism_cnt[i] = int((lvl != base_lvl[i]).sum())
            up_cnt[i] = int((lvl > base_lvl[i]).sum())
            down_cnt[i] = int((lvl < base_lvl[i]).sum())

        mismatch = float(mism_cnt.sum()) / (n_cells * MC_RUNS)
        upgrade = float(up_cnt.sum()) / (n_cells * MC_RUNS)
        downgrade = float(down_cnt.sum()) / (n_cells * MC_RUNS)

        rows.append(dict(sigma=sigma, sigma_pct=round(sigma * 100, 2),
                         n_cells=n_cells, mc_runs=MC_RUNS,
                         mismatch_rate=mismatch, upgrade_rate=upgrade,
                         downgrade_rate=downgrade))
        curve.append((sigma * 100.0, mismatch * 100.0))
        print(f"[阶段3]   sigma={sigma*100:>5.1f}%  ->  错配率={mismatch*100:6.2f}%  "
              f"(升级{upgrade*100:5.2f}% / 降级{downgrade*100:5.2f}%)")

    return rows, curve


def interp_mismatch_rate(target_x, xs, ys):
    """以 (0,0) 为锚点做分段线性插值"""
    if not xs or not ys:
        return None, False

    x_all = np.concatenate(([0.0], np.asarray(xs, dtype=np.float64)))
    y_all = np.concatenate(([0.0], np.asarray(ys, dtype=np.float64)))
    order = np.argsort(x_all)
    x_all, y_all = x_all[order], y_all[order]

    y = float(np.interp(float(target_x), x_all, y_all))
    in_range = (0.0 <= float(target_x) <= float(x_all[-1]))
    return y, in_range


def read_stage2_area_error():
    """
    读取阶段2最优组面积误差（纯 JSON/CSV，无栅格 IO）
    注意：assumptions 中 best_group 是字符串，不能 .get()
    """
    result = dict(line1_thr=None, line2_thr=None,
                  best_group_name=None, source=None)

    if os.path.exists(STAGE2_ASSUMPTIONS):
        try:
            with open(STAGE2_ASSUMPTIONS, 'r', encoding='utf-8') as f:
                data = json.load(f)

            best_name = data.get('best_group')
            per_group = data.get('per_group_result') or []

            row = None
            if best_name:
                row = next((r for r in per_group if r.get('group') == best_name), None)
            if row is None and per_group:
                cand = [r for r in per_group if _num(r.get('area_rel_err')) is not None]
                if cand:
                    row = min(cand, key=lambda r: _num(r.get('area_rel_err')))
                    best_name = row.get('group', best_name)

            if row is not None:
                v1 = _num(row.get('area_rel_err'))
                v2 = _num(row.get('area_rel_err_unified'))
                if v1 is not None:
                    result['line1_thr'] = v1 * 100.0
                if v2 is not None:
                    result['line2_thr'] = v2 * 100.0
                result['best_group_name'] = best_name or row.get('group')
                result['source'] = 'stage2_assumptions.json'
        except Exception as e:
            print(f"[提示] 读取 {STAGE2_ASSUMPTIONS} 失败: {e}")

    if result['line1_thr'] is None and os.path.exists(STAGE2_COMPARISON):
        try:
            df = pd.read_csv(STAGE2_COMPARISON, encoding='utf-8-sig')
            row = None
            if 'rank' in df.columns:
                rk = pd.to_numeric(df['rank'], errors='coerce')
                sub = df[rk == 1]
                if not sub.empty:
                    row = sub.iloc[0]
            if row is None and 'area_rel_err' in df.columns:
                sub = df.copy()
                sub['_err'] = pd.to_numeric(sub['area_rel_err'], errors='coerce')
                sub = sub.dropna(subset=['_err'])
                if not sub.empty:
                    row = sub.sort_values('_err').iloc[0]

            if row is not None:
                v1 = _num(row.get('area_rel_err'))
                v2 = _num(row.get('area_rel_err_unified'))
                if v1 is not None:
                    result['line1_thr'] = v1 * 100.0
                if v2 is not None:
                    result['line2_thr'] = v2 * 100.0
                result['best_group_name'] = str(row.get('group', 'N/A'))
                result['source'] = 'stage2_comparison_result.csv'
        except Exception as e:
            print(f"[提示] 读取 {STAGE2_COMPARISON} 失败: {e}")

    if result['line1_thr'] is None:
        print("[警告] 未能从阶段2结果读取面积误差，使用兜底常量")
        result['line1_thr'] = 1.16
        result['best_group_name'] = result['best_group_name'] or '未知'
        result['source'] = result['source'] or 'fallback_constant'

    if result['line2_thr'] is None:
        result['line2_thr'] = result['line1_thr']

    return result


# ============================================================
# 3. 绘图函数（仅 plot 阶段调用，全部依赖 _init_mpl）
# ============================================================
def _make_cmap_norm():
    m = _init_mpl()
    cmap = m['ListedColormap'](LEVEL_COLORS)
    cmap.set_bad(color='white', alpha=0.0)
    norm = m['BoundaryNorm'](np.arange(-0.5, 5.0, 1.0), cmap.N)
    return cmap, norm


def _cell_area_hint(info):
    """'approx X km2/cell'，无地理参考返回空串（纯 ASCII）"""
    pa = info.get('pixel_area_m2')
    if not pa:
        return ''
    cell_km2 = pa * GRID_SIZE * GRID_SIZE / 1e6
    return f', approx. {cell_km2:.4g} km2/cell'


def plot_heatmap(image_id, level_grid, info, out_dir):
    """单图淹没强度热力图（全英文）"""
    m = _init_mpl()
    plt = m['plt']
    cmap, norm = _make_cmap_norm()

    fig, ax = plt.subplots(figsize=(7, 6), dpi=DPI)
    im = ax.imshow(level_grid, cmap=cmap, norm=norm, origin='upper',
                   interpolation='nearest')

    ax.set_title(
        f'Flood Inundation Intensity - {image_id}\n'
        f'({GRID_SIZE}x{GRID_SIZE} px grid'
        f'{_cell_area_hint(info)}, '
        f'cells={info["n_cells"]}, upgraded={info.get("n_upgraded", 0)})',
        fontsize=11)
    ax.set_xlabel('Grid Column')
    ax.set_ylabel('Grid Row')

    cbar = fig.colorbar(im, ax=ax, ticks=np.arange(0, 5, 1),
                        fraction=0.046, pad=0.03)
    cbar.ax.set_yticklabels(LEVEL_NAMES, fontsize=9)
    cbar.set_label('Intensity Level', fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'stage3_intensity_map_{image_id}.png')
    plt.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_overview(items, out_dir, k=OVERVIEW_TOP_K):
    """总览图（全英文）。items: list[(image_id, level_grid, info)]"""
    items = [t for t in items if t[1] is not None][:k]
    if not items:
        return None

    m = _init_mpl()
    plt, Patch = m['plt'], m['Patch']
    cmap, norm = _make_cmap_norm()

    n = len(items)
    ncol = 4
    nrow = int(math.ceil(n / ncol))

    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.6 * nrow), dpi=DPI)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis('off')

    for ax, (image_id, level_grid, info) in zip(axes, items):
        ax.axis('on')
        ax.imshow(level_grid, cmap=cmap, norm=norm, origin='upper',
                  interpolation='nearest')
        ax.set_title(f'{image_id}', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    handles = [Patch(facecolor=LEVEL_COLORS[i], edgecolor='gray',
                     label=f'{i} {LEVEL_NAMES[i]}') for i in range(5)]
    fig.legend(handles=handles, loc='lower center', ncol=5,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle('Top Images by Newly Inundated Area - '
                 'Inundation Intensity Classification', fontsize=13)

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_path = os.path.join(out_dir, 'stage3_intensity_overview.png')
    plt.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out_path


def plot_sensitivity(curve, out_dir, stage2_info=None, interp=None):
    """误差-错配率曲线：双参考线 + 插值标注（全英文）"""
    if not curve:
        return None

    m = _init_mpl()
    plt = m['plt']

    xs = [c[0] for c in curve]
    ys = [c[1] for c in curve]

    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=DPI)
    ax.plot(xs, ys, marker='o', markersize=8, linewidth=2.2,
            color='#c0392b', markerfacecolor='white',
            markeredgewidth=2.0, label='Monte Carlo mismatch rate', zorder=3)

    for x, y in zip(xs, ys):
        ax.annotate(f'{y:.2f}%', (x, y), textcoords='offset points',
                    xytext=(8, 8), fontsize=9, color='#c0392b')

    if SHOW_STAGE2_REF and stage2_info is not None:
        x1 = stage2_info.get('line1_thr')
        x2 = stage2_info.get('line2_thr')
        name = stage2_info.get('best_group_name', '')

        if x1 is not None:
            ax.axvline(x=x1, color='red', linestyle='-', linewidth=2.0,
                       label=f'Stage-2 measured (tuned) = {x1:.2f}% [{name}]',
                       zorder=2)
        if x2 is not None and (x1 is None or abs(x2 - x1) > 0.05):
            ax.axvline(x=x2, color='gray', linestyle='--', linewidth=1.6,
                       label=f'Stage-2 measured (unified) = {x2:.2f}%', zorder=2)

        if interp is not None and interp.get('y') is not None and x1 is not None:
            iy = interp['y']
            ax.plot([x1], [iy], marker='X', markersize=11, color='red', zorder=5)

            text_x = x1 + max(xs) * 0.10
            text_y = max(ys) * 0.32
            note = f'at sigma = {x1:.2f}%\nexpected mismatch\n~ {iy:.2f}%'
            if not interp.get('in_range', True):
                note += '\n(outside sampled range)'
            ax.annotate(note, xy=(x1, iy), xytext=(text_x, text_y),
                        arrowprops=dict(facecolor='black', arrowstyle='->',
                                        connectionstyle='arc3,rad=0.15'),
                        fontsize=9.5, color='red',
                        bbox=dict(boxstyle='round,pad=0.4',
                                  facecolor='#fff5f5', edgecolor='red', alpha=0.9))

    ax.set_xlabel('Injected Area Error Level (%)', fontsize=11)
    ax.set_ylabel('Mismatch Rate of Intensity Class (%)', fontsize=11)
    ax.set_title('Sensitivity of Flood Intensity Classification to Area Error\n'
                 f'(Monte Carlo, {MC_RUNS} runs, '
                 f'{GRID_SIZE}x{GRID_SIZE} px grid)', fontsize=12)
    ax.grid(alpha=0.35, linestyle=':')

    xticks = [float(s * 100) for s in MC_SIGMAS]
    ax.set_xticks(xticks)
    ax.set_xticklabels([f'{v:.0f}' for v in xticks])
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5, loc='upper left')

    plt.tight_layout()
    out_path = os.path.join(out_dir, 'stage3_sensitivity_curve.png')
    plt.savefig(out_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    return out_path


# ============================================================
# 4. 阶段A：纯计算与落盘（不导入 matplotlib）
# ============================================================
def phase_compute():
    print("=" * 78)
    print("阶段A：淹没强度分级 + 灵敏度计算（纯计算，不加载绘图库）")
    print("=" * 78)

    ensure_dir(OUT_DIR)
    check_upgrade_threshold_reachable()

    stage2_info = read_stage2_area_error()
    print(f"[阶段3] 阶段2误差参考 (来源={stage2_info['source']})："
          f"最优组={stage2_info['best_group_name']}, "
          f"表1(调参)={stage2_info['line1_thr']:.2f}%, "
          f"表2(统一)={stage2_info['line2_thr']:.2f}%")

    masks = list_masks(MASK_DIR)

    if GRID_STRIDE < GRID_SIZE:
        print(f"[警告] GRID_STRIDE={GRID_STRIDE} < GRID_SIZE={GRID_SIZE}，"
              f"网格重叠会导致重复计数。")

    print(f"网格: {GRID_SIZE}×{GRID_SIZE} px, 步长={GRID_STRIDE}, "
          f"NoData剔除阈值={MAX_NODATA_RATIO:.0%}")
    print(f"分级阈值: <{THR_LEVEL1:.0%}=1, {THR_LEVEL1:.0%}~{THR_LEVEL2:.0%}=2, "
          f"{THR_LEVEL2:.0%}~{THR_LEVEL3:.0%}=3, >={THR_LEVEL3:.0%}=4")
    print(f"上调规则: {UPGRADE_RULE_MODE} "
          f"(absolute阈值={ABS_AREA_UPGRADE_THRESHOLD}px 按像素判定)")

    # ---------------- 逐图分级（无任何绘图调用） ----------------
    grids = []           # 与 meta 同序；skipped 影像为 None
    meta = []
    all_cells = []
    mean_area_map = {}
    no_geo_ids = []

    for image_id, path in tqdm(masks.items(), desc="[阶段3] 分级计算"):
        cells, level_grid, info = analyze_image(image_id, path)

        grids.append(level_grid)
        meta.append(_sanitize(info))

        if not info.get('has_georef', False):
            no_geo_ids.append(image_id)

        if cells:
            all_cells.extend(cells)
            mean_area_map[image_id] = info['mean_water_area_px']

    if not all_cells:
        raise RuntimeError("没有任何有效单元，请检查掩码内容与网格参数")

    # ---------------- 落盘：等级网格 + 元信息 ----------------
    grid_arr = np.empty(len(grids), dtype=object)
    for i, g in enumerate(grids):
        grid_arr[i] = g
    np.save(TEMP_GRIDS, grid_arr, allow_pickle=True)
    print(f"[阶段3] 等级网格已保存: {TEMP_GRIDS} ({len(grids)} 项)")

    with open(TEMP_META, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"[阶段3] 影像元信息已保存: {TEMP_META}")

    # ---------------- 统计表 ----------------
    df_image, df_cells = summarize_cells(all_cells, meta)

    stats_path = os.path.join(OUT_DIR, 'stage3_intensity_stats.csv')
    df_image.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"[阶段3] 分级统计表: {stats_path}")

    detail_path = os.path.join(OUT_DIR, 'stage3_cells_detail.csv')
    df_cells.to_csv(detail_path, index=False, encoding='utf-8-sig')
    print(f"[阶段3] 单元明细表: {detail_path}")

    # ---------------- 灵敏度 ----------------
    sens_rows, curve = run_sensitivity(all_cells, mean_area_map)
    sens_path = os.path.join(OUT_DIR, 'stage3_sensitivity_stats.csv')
    interp_info = None

    if sens_rows:
        pd.DataFrame(sens_rows).to_csv(sens_path, index=False, encoding='utf-8-sig')
        print(f"[阶段3] 灵敏度统计表: {sens_path}")

        xs = [c[0] for c in curve]
        ys = [c[1] for c in curve]
        target_x = stage2_info['line1_thr']
        interp_y, in_range = interp_mismatch_rate(target_x, xs, ys)
        interp_info = dict(target_x=target_x, y=interp_y, in_range=in_range)

        if interp_y is not None:
            flag = '' if in_range else '（超出采样区间，按端点取值）'
            print(f"[阶段3] 插值结果: 实测误差 {target_x:.2f}% 处，"
                  f"预期分级错配率 ≈ {interp_y:.2f}% {flag}")

    # ---------------- 控制台汇总 ----------------
    n_valid_img = len([i for i in meta if not i.get('skipped')])
    n_geo_img = len([i for i in meta
                     if (not i.get('skipped')) and i.get('has_georef')])
    print(f"\n[阶段3] 地理参考情况: {n_geo_img}/{n_valid_img} 张影像具备可用投影坐标")
    if no_geo_ids and REPORT_NO_GEOREF_ONCE:
        sample = ', '.join(no_geo_ids[:5])
        print(f"[警告] {len(no_geo_ids)} 张影像无投影坐标（示例: {sample}），"
              f"物理面积列将为 NaN")
    if 0 < n_geo_img < n_valid_img:
        print("[警告] 存在混合情况：ALL 行的物理面积将置为 NaN")

    all_row = df_image[df_image['image_id'] == 'ALL']
    if not all_row.empty:
        r = all_row.iloc[0]
        print("\n" + "=" * 78)
        print("全体验证集分级汇总（ALL 行）")
        print("=" * 78)
        print(f"有效单元总数        : {int(r['n_cells'])}")
        print(f"有效像素总数        : {int(r['n_valid_px'])}")
        print(f"触发上调的单元数    : {int(r['n_upgraded'])}")

        km2 = r.get('total_water_area_km2', np.nan)
        if not pd.isna(km2):
            print(f"新增淹没总面积      : {float(km2):.6f} km2 "
                  f"({float(km2)*100:.4f} ha)")
        else:
            print(f"新增淹没总面积      : N/A（地理参考不完整）")

        n_flooded = int(sum(r[f'L{k}_count'] for k in range(1, 5)))
        print(f"有淹没单元数(1~4级)  : {n_flooded}")
        if LEVEL0_IF_EMPTY:
            print(f"无淹没单元数(0级)    : {int(r['L0_count'])}")
        print("-" * 78)
        print(f"{'等级':<6}{'名称(EN)':<22}{'单元数':>10}"
              f"{'占淹没单元':>14}{'占全部单元':>14}")
        for k in range(5):
            share_f = r.get(f'L{k}_share_flooded', np.nan)
            share_a = r.get(f'L{k}_share_all', np.nan)
            sf = 'N/A' if (k == 0 or pd.isna(share_f)) else f'{share_f*100:.2f}%'
            sa = 'N/A' if pd.isna(share_a) else f'{share_a*100:.2f}%'
            print(f"{k:<6}{LEVEL_NAMES[k]:<22}{int(r[f'L{k}_count']):>10}"
                  f"{sf:>14}{sa:>14}")

    if sens_rows:
        print("\n" + "=" * 78)
        print("误差灵敏度（蒙特卡洛）")
        print("=" * 78)
        print(f"{'误差sigma':>10}{'错配率':>12}{'升级率':>12}{'降级率':>12}")
        for s in sens_rows:
            print(f"{s['sigma_pct']:>9.1f}%{s['mismatch_rate']*100:>11.2f}%"
                  f"{s['upgrade_rate']*100:>11.2f}%{s['downgrade_rate']*100:>11.2f}%")
        if interp_info and interp_info['y'] is not None:
            print("-" * 78)
            print(f"实测误差 {interp_info['target_x']:.2f}% 处，"
                  f"预期分级错配率 ≈ {interp_info['y']:.2f}%")

    # ---------------- 假设文件（阶段A版本） ----------------
    geo_stats = dict(
        n_images_total=len(masks),
        n_images_valid=n_valid_img,
        n_images_with_georef=n_geo_img,
        all_images_georef=(n_geo_img == n_valid_img and n_valid_img > 0),
        no_georef_examples=no_geo_ids[:10],
        pixel_area_samples=sorted(set(
            round(i['pixel_area_m2'], 6) for i in meta
            if (not i.get('skipped')) and i.get('pixel_area_m2')))[:5],
        method='pixel_area_m2 = |a*e - b*d| * linear_unit_factor^2',
        fallback_rule='无CRS / 地理坐标系(度) / 行列式为0 -> 退化为像素计数',
    )

    assumptions = dict(
        stage=3,
        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        execution=dict(
            phase_mode=PHASE,
            architecture='two-phase: compute(no matplotlib) -> plot(no rasterio)',
            lazy_matplotlib=True,
            process_isolation_supported=True,
            process_isolation_example='set STAGE3_PHASE=compute 然后 STAGE3_PHASE=plot',
        ),
        input_mask_dir=MASK_DIR,
        output_dir=OUT_DIR,
        n_images=len(masks),
        n_images_valid=n_valid_img,
        n_cells_total=len(all_cells),
        temp_files=dict(grids=TEMP_GRIDS, meta=TEMP_META,
                        grids_dtype='object array (allow_pickle=True)'),
        grid=dict(size_px=GRID_SIZE, stride_px=GRID_STRIDE,
                  noverlap=(GRID_STRIDE == GRID_SIZE),
                  max_nodata_ratio=MAX_NODATA_RATIO,
                  edge_rule='边缘不足GRID_SIZE的直接丢弃，不做padding',
                  cell_area_px=GRID_SIZE * GRID_SIZE),
        georeferencing=geo_stats,
        nodata_rule='优先读tif自带nodata，否则按255；既不计入分子也不计入分母',
        classification=dict(
            core_indicator='新增淹没面积占比 = 新增水体检出像素 / 单元内有效像素',
            thresholds=dict(L1_upper=THR_LEVEL1, L2_upper=THR_LEVEL2,
                            L3_upper=THR_LEVEL3),
            level_names=LEVEL_NAMES,
            level0_if_empty=LEVEL0_IF_EMPTY,
            level0_note='0水体像素记0级(None)，不参与1~4级占比',
            upgrade_rule_mode=UPGRADE_RULE_MODE,
            abs_area_upgrade_threshold_px=ABS_AREA_UPGRADE_THRESHOLD,
            abs_rule_reachable_range_px=[
                ABS_AREA_UPGRADE_THRESHOLD + 1,
                int(THR_LEVEL1 * GRID_SIZE * GRID_SIZE) - 1],
            relative_multiplier=RELATIVE_MULTIPLIER,
            threshold_basis='数据分位数 + 应急管理响应标准',
            physics_note='分级始终按像素判定；物理面积仅作附加输出',
        ),
        monte_carlo=dict(
            runs=MC_RUNS,
            sigmas=[float(s) for s in MC_SIGMAS],
            noise_model='area_sim = area * (1 + N(0, sigma))，'
                        '并截断到 [0, 单元有效像素数]',
            seed=SEED,
            mismatch_def='扰动后等级 != 原始等级 的单元占比',
        ),
        stage2_area_error_ref=dict(
            source=stage2_info['source'],
            best_group=stage2_info['best_group_name'],
            line1_tuned_pct=stage2_info['line1_thr'],
            line2_unified_pct=stage2_info['line2_thr'],
            note='line1=表1调参口径；line2=表2统一口径',
        ),
        interpolation=dict(
            anchor='(0%, 0%)：误差为0时等级不可能变化',
            method='分段线性插值(np.interp)',
            target_sigma_pct=(interp_info['target_x'] if interp_info else None),
            expected_mismatch_pct=(interp_info['y'] if interp_info else None),
            in_sampled_range=(interp_info['in_range'] if interp_info else None),
        ),
        plotting=dict(status='pending', note='由 phase_plot 回填'),
        outputs=dict(
            stats=stats_path,
            cells_detail=detail_path,
            sensitivity_stats=sens_path,
            per_image_png_template=os.path.join(
                OUT_DIR, 'stage3_intensity_map_{image_id}.png'),
            overview=os.path.join(OUT_DIR, 'stage3_intensity_overview.png'),
            sensitivity_curve=os.path.join(OUT_DIR, 'stage3_sensitivity_curve.png'),
        ),
        disagreements_with_plan=[
            '滑窗stride默认取GRID_SIZE(不重叠)，避免同一像素重复计数',
            '上调规则默认absolute(绝对面积阈值)，方案原文为relative(平均面积2倍)',
            '0淹没单元默认单独记0级，方案原文仅4级',
        ],
        caveats=[
            'line1(调参口径)是在验证集上搜索后处理参数后的结果，'
            '论文引用时须注明"经后处理参数选定后"',
            '观测面积相对误差(|err|/gt)与MC的sigma并非严格等价',
            '物理面积依赖影像地理参考；无CRS影像的面积列为NaN',
            '所有图表文字为英文；终端日志保留中文仅供本地调试',
        ],
    )

    ap_path = os.path.join(OUT_DIR, 'stage3_assumptions.json')
    with open(ap_path, 'w', encoding='utf-8') as f:
        json.dump(_sanitize(assumptions), f, ensure_ascii=False, indent=2)
    print(f"\n[阶段3] 假设文件(阶段A): {ap_path}")

    # ---------------- 阶段A收尾：释放全部计算与栅格资源 ----------------
    del grids, grid_arr, meta, all_cells, df_image, df_cells
    gc.collect()
    print("[阶段3] 阶段A完成，已释放栅格与计算资源")


# ============================================================
# 5. 阶段B：纯净画图（不触碰 rasterio）
# ============================================================
def _update_assumptions_plotting(png_count, n_skipped_png):
    """阶段B回填 plotting 信息"""
    ap_path = os.path.join(OUT_DIR, 'stage3_assumptions.json')
    if not os.path.exists(ap_path):
        return
    try:
        with open(ap_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"[提示] 回填 assumptions 失败: {e}")
        return

    m = _MPL if _MPL else {}
    data['plotting'] = dict(
        status='completed',
        backend='Agg',
        font_family=(m['plt'].rcParams['font.sans-serif']
                     if m else ['DejaVu Sans']),
        language='English only (no Chinese glyphs in any figure)',
        unicode_minus=False,
        per_image_png_count=png_count,
        skipped_png_count=n_skipped_png,
        close_all_every=CLOSE_ALL_EVERY,
        memory_guard='每 %d 张图 plt.close("all") + gc.collect()' % CLOSE_ALL_EVERY,
        rasterio_loaded_in_phase_b=False,
    )
    if 'outputs' in data:
        data['outputs']['per_image_png_count'] = png_count

    with open(ap_path, 'w', encoding='utf-8') as f:
        json.dump(_sanitize(data), f, ensure_ascii=False, indent=2)


def phase_plot():
    print("=" * 78)
    print("阶段B：纯净出图（不加载 rasterio）")
    print("=" * 78)

    ensure_dir(OUT_DIR)

    if not os.path.exists(TEMP_GRIDS) or not os.path.exists(TEMP_META):
        raise FileNotFoundError(
            f"缺少阶段A产物，请先运行 compute 阶段。\n"
            f"  期望文件1: {TEMP_GRIDS}\n"
            f"  期望文件2: {TEMP_META}\n"
            f"  命令示例: set STAGE3_PHASE=compute && python stage3_intensity.py")

    with open(TEMP_META, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    grid_arr = np.load(TEMP_GRIDS, allow_pickle=True)
    grid_arr = list(grid_arr)

    if len(meta) != len(grid_arr):
        raise RuntimeError(f"temp 文件数量不一致: meta={len(meta)}, "
                           f"grids={len(grid_arr)}，请重跑 compute 阶段")

    print(f"[阶段3][plot] 载入 {len(meta)} 条影像记录")

    # 初始化绘图库（此时 compute 已结束，栅格 IO 全部完成）
    _init_mpl()

    # ---------------- 逐图热力图 ----------------
    png_saved = 0
    png_skipped = 0
    overview_pool = []

    if SAVE_PER_IMAGE_PNG:
        total = len(meta)
        for idx in range(total):
            info = meta[idx]
            level_grid = grid_arr[idx]
            image_id = str(info.get('image_id', f'idx{idx}'))

            if info.get('skipped') or level_grid is None:
                png_skipped += 1
                continue

            if MAX_PNG_IMAGES and png_saved >= MAX_PNG_IMAGES:
                png_skipped += 1
                continue

            plot_heatmap(image_id, level_grid, info, OUT_DIR)
            png_saved += 1

            overview_pool.append(
                (image_id, level_grid, info, int(info.get('total_water_px', 0))))

            # 内存护栏：每 CLOSE_ALL_EVERY 张强制清理
            if CLOSE_ALL_EVERY > 0 and png_saved % CLOSE_ALL_EVERY == 0:
                m = _init_mpl()
                m['plt'].close('all')
                gc.collect()
                print(f"[阶段3][plot] 已输出 {png_saved}/{total} 张热力图，"
                      f"执行内存清理")

        print(f"[阶段3][plot] 单图热力图完成: {png_saved} 张"
              f"（跳过 {png_skipped}）")

    # ---------------- 总览图 ----------------
    if overview_pool:
        overview_pool.sort(key=lambda x: x[3], reverse=True)
        ov = plot_overview([(a, b, c) for a, b, c, _ in overview_pool], OUT_DIR)
        if ov:
            print(f"[阶段3][plot] 分级总览图: {ov}")

        m = _init_mpl()
        m['plt'].close('all')
        gc.collect()
    else:
        print("[警告] 无可用于总览图的影像")

    # ---------------- 灵敏度曲线 ----------------
    sens_path = os.path.join(OUT_DIR, 'stage3_sensitivity_stats.csv')
    if os.path.exists(sens_path):
        try:
            df = pd.read_csv(sens_path, encoding='utf-8-sig')
            curve = list(zip(df['sigma_pct'].astype(float).tolist(),
                             (df['mismatch_rate'].astype(float) * 100).tolist()))

            stage2_info = read_stage2_area_error()
            xs = [c[0] for c in curve]
            ys = [c[1] for c in curve]
            target_x = stage2_info['line1_thr']
            interp_y, in_range = interp_mismatch_rate(target_x, xs, ys)
            interp_info = dict(target_x=target_x, y=interp_y, in_range=in_range)

            cp = plot_sensitivity(curve, OUT_DIR, stage2_info, interp_info)
            if cp:
                print(f"[阶段3][plot] 灵敏度曲线: {cp}")

            m = _init_mpl()
            m['plt'].close('all')
            gc.collect()
        except Exception as e:
            print(f"[警告] 绘制灵敏度曲线失败: {e}")
    else:
        print(f"[警告] 未找到灵敏度统计表: {sens_path}")

    # ---------------- 回填 assumptions ----------------
    _update_assumptions_plotting(png_saved, png_skipped)

    del grid_arr, meta, overview_pool
    gc.collect()
    print("[阶段3] 阶段B完成")


# ============================================================
# 6. 入口
# ============================================================
def main():
    print("=" * 78)
    print(f"阶段3：淹没强度分级 + 误差灵敏度分析  [PHASE={PHASE}]")
    print("=" * 78)

    if PHASE in ('compute', 'both'):
        phase_compute()

    if PHASE == 'both':
        # 同进程切换前尽量清空，降低两个 C 库同时活跃的概率
        gc.collect()
        print("\n[阶段3] === 切换到阶段B（出图）===\n")

    if PHASE in ('plot', 'both'):
        phase_plot()

    print("\n阶段3完成。")
    if PHASE == 'both':
        print("提示：若 Windows 下仍出现无报错闪退，请改用进程级隔离运行：")
        print("  set STAGE3_PHASE=compute && python stage3_intensity.py")
        print("  set STAGE3_PHASE=plot    && python stage3_intensity.py")


if __name__ == '__main__':
    main()