# -*- coding: utf-8 -*-
"""
阶段4：横州市真实大图推理 + 三策略对比 + 面积分解 + 强度分级（完整版）
================================================
依赖库（统一在开头标注）：
    必需：numpy pandas scipy rasterio pillow tqdm torch pyproj pyshp
    可选：bm3d（缺失时自动降级为高斯）
    禁止：fiona / shapely / geopandas / matplotlib

    pip install numpy pandas scipy rasterio pillow tqdm torch pyproj pyshp

运行（一键输出全部结果）：
    python stage4_hengzhou.py

本文件自包含，不依赖任何临时脚本。

流程：
    [1] 全局固定种子 -> 通道顺序自检 -> 网格/边界/永久水体
    [2] 8 通道构建（光学分位对齐 + SAR dB 分位对齐）
    [3] 全图滑窗推理 -> 概率诊断 -> 阈值决策
    [4] 后处理 -> 基础面积统计
    [5] 面积分解（新增 / 消退 / 净增）
    [6] 灾情强度分级栅格（100x100 单元，解锁阶段5）
    [7] GeoTIFF / PNG 输出 -> 硬校验
    [8] 三种跨域迁移策略对比（直接迁移 / 分位对齐 / 伪标签微调）
    [9] JSON + CSV 全量落盘

产物（./intermediate_results/stage4_results/）：
    hengzhou_8ch_input.npz
    stage4_hengzhou_prob.tif
    stage4_hengzhou_mask.tif
    stage4_disaster_level.tif
    stage4_hengzhou_inundation_map.png
    stage4_assumptions.json          <- 规则8 合规主文件
    stage4_area_stats.json           <- 兼容别名，内容相同
    stage4_method_comparison.csv
    stage4_area_decomposition.csv

方案异议（已上报，未擅改方案）：
    (1) 三策略对比置于主推理之后：需用主推理结果定位淹没最密集子区，
        否则左上角可能无淹没，三策略全为 0，对比表失效
    (2) 面积分解的"灾后水体"默认用 water（含永久水体）而非 new_in，
        避免未被判为洪水的河道被误算成"消退"；可用 DECOMP_POST_SOURCE 切回
    (3) 灾前水体用可见光 NDWI=(G-R)/(G+R) 且阈值 0：该指数对植被同样为正，
        可能把植被误判为水体；已加占比诊断与告警
    (4) 三策略对比无真值，无法套用"新增面积相对误差>IoU>假阴性率"优先级，
        改用代理指标排序，已在 JSON 申报
    (5) 伪标签微调用策略2自身输出作标签，存在自确认风险，无独立验证集
    (6) 训练集 SAR 分位点使用 C 波段经验值 mean=-12/std=5（阶段1反推失真）
"""

import os
import gc
import json
import math
import random
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling, transform as rio_transform, \
    transform_geom, transform_bounds
from rasterio.transform import array_bounds, Affine
from rasterio.windows import from_bounds, Window
from rasterio.features import geometry_mask, rasterize
from scipy.ndimage import uniform_filter, gaussian_filter, binary_dilation, \
    binary_opening, label as cc_label
from scipy.interpolate import interp1d
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
BASE = r'./data/hengzhou'
PREP_DIR = os.path.join(BASE, 'preprocessed')

S2_B02 = os.path.join(PREP_DIR, 'S2_B02.tif')
S2_B03 = os.path.join(PREP_DIR, 'S2_B03.tif')
S2_B04 = os.path.join(PREP_DIR, 'S2_B04.tif')
SAR_CANDIDATES = [
    os.path.join(PREP_DIR, 'S1_VV_aligned.tif'),
    os.path.join(PREP_DIR, 'S1_VV.tif'),
    os.path.join(PREP_DIR, 'SAR_GF3B_DN.tif'),
]

GEOJSON_PATH = os.path.join(BASE, '横州市.geojson')
RIVER_SHP = os.path.join(BASE, 'NCDC_River', 'River network.shp')

INTERMEDIATE_DIR = r'./intermediate_results'
STATS_PATH = os.path.join(INTERMEDIATE_DIR, 'stage1_stats_bm3d.npy')
RGB_DIST_PATH = os.path.join(INTERMEDIATE_DIR, 'stage1_rgb_dist_01_bm3d.npy')
CKPT_PATH = os.path.join(INTERMEDIATE_DIR, 'stage2_model_多源融合组.pth')
STAGE2_JSON = os.path.join(INTERMEDIATE_DIR, 'stage2_assumptions.json')

OUT_DIR = os.path.join(INTERMEDIATE_DIR, 'stage4_results')

TRAIN_OPT_DIR = r'./data/attachment1/pre-disaster optical images'
TRAIN_LBL_DIR = r'./data/attachment1/label information'

# ---------- 网格 ----------
EXPECT_CRS = 'EPSG:32649'
EXPECT_RES = 10.0
EXPECT_ROI_KM2 = 3469.0

READ_WINDOW = None
MAX_WORK_PIXELS = 100_000_000
ALLOW_DOWNSAMPLE = False

# ---------- 光学 ----------
S2_AUTO_DETECT_REFLECTANCE = True
S2_REFLECTANCE_SCALE = 10000.0
OPTICAL_ALIGN_MODE = 'percentile'   # 'percentile' | 'scale_only' | 'none'

# ---------- SAR ----------
SAR_DB_MIN = -30.0
SAR_ZERO_AS_NODATA = True
SAR_TEXTURE_WIN = 5
SAR_DENOISE_MODE = 'auto'           # 'auto' | 'bm3d' | 'gauss'
BM3D_SIGMA = 2.5
GAUSS_FALLBACK_SIGMA = 0.8
AUTO_BIG_IMAGE_PX = 15_000_000
SAR_AMPLITUDE_P99_THRESHOLD = 100.0

SAR_QUANTILE_MATCH = True
SAR_TRAIN_FALLBACK_MEAN = -12.0
SAR_TRAIN_FALLBACK_STD = 5.0
SAR_QUANTILE_Z = [(-2.0, 0.01), (-1.6, 0.05), (-0.7, 0.25), (0.0, 0.50),
                  (0.7, 0.75), (1.6, 0.95), (2.0, 0.99)]
SAR_VALID_COVER_WARN = 0.70

# ---------- 河网 ----------
RIVER_SRC_CRS = None
RIVER_BUFFER_PX = 5
RIVER_BUFFER_SQUARE = True

# ---------- 模型与推理 ----------
ENCODER_BASE = 32
PATCH_SIZE = 256
PATCH_STRIDE = 128
INFER_BATCH = 4
BLEND_SIGMA_RATIO = 0.25

# ---------- 后处理 ----------
THR = 0.55
THR_FALLBACK = 0.45
THR_LAST_RESORT = 0.40
AUTO_RELAX_THR = True
MORPH_OPEN = True
MIN_CC_PX = 10

RUN_CHANNEL_ORDER_CHECK = True

# ---------- 出图 ----------
PNG_MAX_SIDE = 4000
COLOR_BG = (58, 58, 58)
COLOR_ROI = (75, 75, 75)
COLOR_NEW = (30, 90, 220)
COLOR_PERM = (150, 200, 255)
COLOR_BOUNDARY = (255, 255, 255)

CHANNEL_NAMES = ['R', 'G', 'B', 'SAR_dB', 'NDWI', 'GLI', 'MNDWI', 'SAR_texture']

SAR_PATH = None     # 运行时由 resolve_path 赋值

# ---------- 全局随机种子（规则4：控制变量） ----------
GLOBAL_SEED = 42

# ---------- 面积分解 ----------
PRE_NDWI_THR = 0.0                  # 灾前水体阈值 NDWI=(G-R)/(G+R)
PRE_WATER_MAX_REFL = None           # 可选亮度上限（如0.25），None=不启用
DECOMP_POST_SOURCE = 'water'        # 'water'（推荐）| 'new_in'（严格照原指令）
PRE_WATER_FRAC_WARN = 0.35

# ---------- 灾情强度分级（解锁阶段5） ----------
WRITE_DISASTER_LEVEL_TIF = True
LEVEL_GRID_M = 100.0
LEVEL_THRESHOLDS = (0.10, 0.25, 0.50)

# ---------- 三策略对比 ----------
RUN_STRATEGY_COMPARISON = True
COMPARE_SUBSET_PX = 2000
COMPARE_SUBSET_MODE = 'top_left'     # 'densest' | 'top_left' | 'manual'
COMPARE_SUBSET_MANUAL = None
COMPARE_MIN_FLOOD_PX = 200
COMPARE_DENOISE = 'gauss'
PSEUDO_POS_THR = 0.85
PSEUDO_NEG_THR = 0.15
FINETUNE_ITERS = 40
FINETUNE_BATCH = 4
FINETUNE_LR = 3e-5
FINETUNE_MIN_VALID_PX = 2000

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 0. 工具
# ============================================================
def die(msg):
    raise RuntimeError(f"[阶段4][错误] {msg}")


def log(msg):
    print(f"[阶段4] {msg}")


def set_global_seed(seed=GLOBAL_SEED):
    """规则4：全局固定随机种子，保证对比实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    log(f"全局随机种子已固定: {seed}")


def _to_py(v):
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
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize(obj.tolist())
    return _to_py(obj)


def _extract_id(fn):
    base = os.path.splitext(os.path.basename(fn))[0]
    buf, parts = '', []
    for ch in base:
        if ch.isdigit():
            buf += ch
        elif buf:
            parts.append(buf)
            buf = ''
    if buf:
        parts.append(buf)
    return parts[-1] if parts else None


def resolve_path(cands, label):
    for p in cands:
        if p and os.path.exists(p):
            log(f"{label}: {p}")
            return p
    die(f"{label} 不存在，已尝试:\n   " + '\n   '.join(cands))


# ============================================================
# 1. 参考网格
# ============================================================
def setup_ref_grid(ref_path, read_window=None):
    if not os.path.exists(ref_path):
        die(f"参考影像不存在: {ref_path}")
    with rasterio.open(ref_path) as src:
        if src.crs is None:
            die(f"{os.path.basename(ref_path)} 缺少 CRS")
        crs = src.crs
        tr = src.transform
        if read_window is not None:
            r0, c0, hh, ww = read_window
            tr = src.window_transform(Window(c0, r0, ww, hh))
            height, width = hh, ww
        else:
            height, width = src.height, src.width

    res = (abs(float(tr.a)), abs(float(tr.e)))
    total_px = height * width
    cube_gb = total_px * 8 * 4 / 1e9

    print("=" * 78)
    print("[阶段4] 参考网格（S2_B02）")
    print("=" * 78)
    print(f"  CRS    : {crs}")
    print(f"  尺寸   : {height} x {width} = {total_px:,} 像素")
    print(f"  分辨率 : {res[0]:.3f} x {res[1]:.3f} m")
    print(f"  8通道float32 cube 预计 {cube_gb:.2f} GB（峰值约 1.8 倍）")
    if '32649' not in str(crs):
        print(f"[阶段4][警告] CRS 非 EPSG:32649 (实际 {crs})")

    if total_px > MAX_WORK_PIXELS:
        if not ALLOW_DOWNSAMPLE:
            die(f"网格 {total_px:,} 像素超过上限 {MAX_WORK_PIXELS:,}。\n"
                f"  1) 调大 MAX_WORK_PIXELS\n"
                f"  2) 设 READ_WINDOW 分段处理\n"
                f"  3) ALLOW_DOWNSAMPLE=True（破坏10m尺度契约，不推荐）")
        print("[阶段4][严重警告] 超限但 ALLOW_DOWNSAMPLE=True")
    elif cube_gb > 2.5:
        print(f"[阶段4][提示] cube 约 {cube_gb:.2f} GB，"
              f"建议可用内存 >= {cube_gb*2.5:.1f} GB")

    return dict(crs=crs, transform=tr, height=height, width=width,
                res=res, crs_str=str(crs), ref_path=ref_path)


def read_aligned(path, grid, band=1, resampling=Resampling.bilinear,
                 fill=0.0, tag=''):
    if not os.path.exists(path):
        die(f"输入文件不存在: {path}")

    with rasterio.open(path) as src:
        same = (src.crs is not None and src.crs == grid['crs']
                and src.width == grid['width'] and src.height == grid['height']
                and src.transform.almost_equals(grid['transform'], precision=1e-6))
        if same:
            arr = src.read(band).astype(np.float32)
            nd = src.nodata
            if nd is not None:
                arr[arr == nd] = np.nan
            return arr

        print(f"[阶段4][提示] {tag or os.path.basename(path)} 与参考网格不一致，重投影")
        db = array_bounds(grid['height'], grid['width'], grid['transform'])
        sb = transform_bounds(grid['crs'], src.crs, *db, densify_pts=21)
        try:
            win = from_bounds(*sb, transform=src.transform)
            win = win.round_offsets(op='floor').round_lengths(op='ceil')
            win = win.intersection(Window(0, 0, src.width, src.height))
        except Exception:
            win = Window(0, 0, src.width, src.height)

        if win.width <= 0 or win.height <= 0:
            print(f"[阶段4][警告] {tag} 与参考范围无交集")
            return np.full((grid['height'], grid['width']), fill, np.float32)

        data = src.read(band, window=win).astype(np.float32)
        nd = src.nodata
        if nd is not None:
            data[data == nd] = np.nan
        src_tr = src.window_transform(win)
        src_crs = src.crs

    dst = np.full((grid['height'], grid['width']), fill, np.float32)
    reproject(source=data, destination=dst,
              src_transform=src_tr, src_crs=src_crs,
              dst_transform=grid['transform'], dst_crs=grid['crs'],
              resampling=resampling, src_nodata=np.nan, dst_nodata=fill)
    del data
    gc.collect()
    dst[~np.isfinite(dst)] = fill
    return dst


def read_region(path, grid, r0, c0, h, w, band=1,
                resampling=Resampling.bilinear, fill=0.0, tag=''):
    """读取与参考网格对齐影像的指定子窗口"""
    if not os.path.exists(path):
        die(f"输入文件不存在: {path}")

    sub_tr = grid['transform'] * Affine.translation(c0, r0)

    with rasterio.open(path) as src:
        aligned = (src.crs is not None and src.crs == grid['crs']
                   and src.transform.almost_equals(grid['transform'],
                                                   precision=1e-3))
        if aligned:
            arr = src.read(band, window=Window(c0, r0, w, h)).astype(np.float32)
            nd = src.nodata
            if nd is not None:
                arr[arr == nd] = np.nan
            return arr

        print(f"[阶段4][提示] {tag or os.path.basename(path)} 未对齐，子区重投影")
        db = array_bounds(h, w, sub_tr)
        sb = transform_bounds(grid['crs'], src.crs, *db, densify_pts=21)
        try:
            win = from_bounds(*sb, transform=src.transform)
            win = win.round_offsets(op='floor').round_lengths(op='ceil')
            win = win.intersection(Window(0, 0, src.width, src.height))
        except Exception:
            win = Window(0, 0, src.width, src.height)

        data = src.read(band, window=win).astype(np.float32)
        nd = src.nodata
        if nd is not None:
            data[data == nd] = np.nan
        src_tr = src.window_transform(win)
        src_crs = src.crs

    dst = np.full((h, w), fill, np.float32)
    reproject(source=data, destination=dst,
              src_transform=src_tr, src_crs=src_crs,
              dst_transform=sub_tr, dst_crs=grid['crs'],
              resampling=resampling, src_nodata=np.nan, dst_nodata=fill)
    del data
    gc.collect()
    dst[~np.isfinite(dst)] = fill
    return dst


# ============================================================
# 2. 边界
# ============================================================
def _iter_coords(geom):
    t = geom.get('type')
    c = geom.get('coordinates')
    if t == 'Point':
        yield c
    elif t in ('LineString', 'MultiPoint'):
        for p in c:
            yield p
    elif t in ('Polygon', 'MultiLineString'):
        for ring in c:
            for p in ring:
                yield p
    elif t == 'MultiPolygon':
        for poly in c:
            for ring in poly:
                for p in ring:
                    yield p
    elif t == 'GeometryCollection':
        for g in geom.get('geometries', []):
            for p in _iter_coords(g):
                yield p


def _iter_polygon_rings(geom):
    t = geom.get('type')
    c = geom.get('coordinates')
    if t == 'Polygon':
        yield c[0]
    elif t == 'MultiPolygon':
        for poly in c:
            yield poly[0]
    elif t == 'GeometryCollection':
        for g in geom.get('geometries', []):
            for r in _iter_polygon_rings(g):
                yield r


def load_geojson_polygons(path):
    if not os.path.exists(path):
        die(f"边界文件不存在: {path}")
    with open(path, 'r', encoding='utf-8') as f:
        gj = json.load(f)

    raw = []
    if gj.get('type') == 'FeatureCollection':
        for feat in gj.get('features', []):
            g = feat.get('geometry')
            if g:
                raw.append(g)
    elif gj.get('type') == 'Feature':
        raw.append(gj['geometry'])
    elif 'coordinates' in gj:
        raw.append(gj)
    if not raw:
        die(f"geojson 无有效几何，type={gj.get('type')}")

    polys = []
    for g in raw:
        t = g.get('type')
        if t in ('Polygon', 'MultiPolygon'):
            polys.append(g)
        elif t == 'GeometryCollection':
            for sub in g.get('geometries', []):
                if sub.get('type') in ('Polygon', 'MultiPolygon'):
                    polys.append(sub)
    if not polys:
        die("geojson 中找不到面要素")

    xs, ys = [], []
    for g in polys:
        for lon, lat in _iter_coords(g):
            xs.append(lon)
            ys.append(lat)
    print(f"[阶段4] 边界: {len(polys)} 个面 | WGS84 bbox "
          f"lon {min(xs):.4f}~{max(xs):.4f}, lat {min(ys):.4f}~{max(ys):.4f}")
    return polys


def build_roi(polys_wgs84, grid):
    proj = []
    for g in polys_wgs84:
        try:
            proj.append(transform_geom('EPSG:4326', grid['crs'], g))
        except Exception as e:
            print(f"[阶段4][警告] 边界投影失败: {e}")
    if not proj:
        die("边界几何全部投影失败")

    roi = geometry_mask(proj,
                        out_shape=(grid['height'], grid['width']),
                        transform=grid['transform'],
                        invert=True, all_touched=False)
    n = int(roi.sum())
    print(f"[阶段4] 边界内像素 {n:,} / {roi.size:,} ({n/roi.size*100:.2f}%)")
    if n == 0:
        die("边界掩码全 False")
    return roi


# ============================================================
# 3. 河网 -> 永久水体
# ============================================================
def infer_shp_crs(shp_path, bbox):
    if RIVER_SRC_CRS:
        print(f"[阶段4] 河网源CRS（配置）: {RIVER_SRC_CRS}")
        return RIVER_SRC_CRS
    prj = os.path.splitext(shp_path)[0] + '.prj'
    if os.path.exists(prj):
        try:
            from pyproj import CRS
            with open(prj, 'r', encoding='utf-8', errors='ignore') as f:
                wkt = f.read().strip()
            c = CRS.from_wkt(wkt)
            print(f"[阶段4] 河网源CRS（.prj）: {c.to_string()}")
            return c
        except Exception as e:
            print(f"[阶段4][警告] .prj 解析失败({e})，用 bbox 启发")
    minx, miny, maxx, maxy = bbox
    if (-180 <= minx <= 180 and -90 <= miny <= 90
            and -180 <= maxx <= 180 and -90 <= maxy <= 90):
        print("[阶段4] 河网源CRS（bbox启发）: EPSG:4326")
        return 'EPSG:4326'
    print(f"[阶段4][警告] 河网源CRS未知 bbox={bbox}，暂按 {EXPECT_CRS}")
    return EXPECT_CRS


def shp_to_lines(shp_path):
    try:
        import shapefile
    except ImportError:
        die("缺少 pyshp，请执行: pip install pyshp")
    if not os.path.exists(shp_path):
        print(f"[阶段4][警告] 河网文件不存在: {shp_path}")
        return [], None

    r = shapefile.Reader(shp_path)
    bbox = tuple(r.bbox) if r.bbox else None
    lines = []
    for shp in r.shapes():
        pts = list(shp.points)
        if not pts:
            continue
        parts = list(shp.parts) + [len(pts)]
        for i in range(len(parts) - 1):
            seg = pts[parts[i]:parts[i + 1]]
            if len(seg) >= 2:
                lines.append(seg)
    print(f"[阶段4] 河网: {len(r.shapes())} 要素 -> {len(lines)} 段 | bbox={bbox}")
    return lines, bbox


def build_perm_water(grid):
    empty = np.zeros((grid['height'], grid['width']), dtype=bool)
    lines, bbox = shp_to_lines(RIVER_SHP)
    if not lines:
        print("[阶段4][警告] 河网为空，永久水体全 False")
        return empty

    src_crs = infer_shp_crs(RIVER_SHP, bbox if bbox else (0, 0, 0, 0))

    try:
        from pyproj import CRS
        need_proj = (CRS.from_user_input(src_crs)
                     != CRS.from_user_input(grid['crs']))
    except Exception:
        need_proj = True

    geoms = []
    if need_proj:
        all_x, all_y, lengths = [], [], []
        for seg in lines:
            all_x.extend([p[0] for p in seg])
            all_y.extend([p[1] for p in seg])
            lengths.append(len(seg))
        px, py = rio_transform(src_crs, grid['crs'], all_x, all_y)
        px, py = np.asarray(px, float), np.asarray(py, float)
        pos = 0
        for n in lengths:
            sx, sy = px[pos:pos + n], py[pos:pos + n]
            pos += n
            geoms.append({'type': 'LineString',
                          'coordinates': [[float(a), float(b)]
                                          for a, b in zip(sx, sy)]})
        print(f"[阶段4] 河网已投影: {src_crs} -> {grid['crs']}")
    else:
        geoms = [{'type': 'LineString',
                  'coordinates': [[float(p[0]), float(p[1])] for p in seg]}
                 for seg in lines]
        print("[阶段4] 河网与栅格同CRS")

    allc = [c for g in geoms for c in g['coordinates']]
    if allc:
        cx = float(np.mean([c[0] for c in allc]))
        cy = float(np.mean([c[1] for c in allc]))
        col, row = ~grid['transform'] * (cx, cy)
        inside = (0 <= col < grid['width']) and (0 <= row < grid['height'])
        print(f"[阶段4] 河网中心 -> 像素(col={col:.0f}, row={row:.0f}) | "
              f"{'在栅格内' if inside else '在栅格外'}")
        if not inside:
            print("[阶段4][严重警告] 河网中心在栅格外，永久水体扣除会失效！")

    try:
        line_mask = rasterize([(g, 1) for g in geoms],
                              out_shape=(grid['height'], grid['width']),
                              transform=grid['transform'],
                              fill=0, dtype='uint8',
                              all_touched=True).astype(bool)
    except Exception as e:
        print(f"[阶段4][警告] 河网栅格化失败({e})")
        return empty

    print(f"[阶段4] 河网线像素: {int(line_mask.sum()):,}")
    if line_mask.sum() == 0:
        print("[阶段4][严重警告] 河网栅格化为 0 像素")
        return empty

    if RIVER_BUFFER_PX > 0:
        structure = np.ones((3, 3), bool) if RIVER_BUFFER_SQUARE else None
        perm = binary_dilation(line_mask, structure=structure,
                               iterations=RIVER_BUFFER_PX)
        print(f"[阶段4] 河网膨胀 {RIVER_BUFFER_PX}px"
              f"({'方形' if RIVER_BUFFER_SQUARE else '菱形'}) "
              f"≈ {RIVER_BUFFER_PX*grid['res'][0]:.0f}m")
    else:
        perm = line_mask

    print(f"[阶段4] 永久水体像素: {int(perm.sum()):,}")
    return perm


# ============================================================
# 4. 阶段1 参数
# ============================================================
def load_stage1_stats():
    if not os.path.exists(STATS_PATH):
        die(f"缺少阶段1统计参数: {STATS_PATH}")
    raw = np.load(STATS_PATH, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        raw = raw.item()
    if not isinstance(raw, dict):
        die(f"阶段1参数格式异常: {type(raw)}")
    stats = {}
    for k, v in raw.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            idx = k
        stats[idx] = {kk: float(vv) for kk, vv in dict(v).items()}
    print(f"[阶段4] 阶段1统计参数: {len(stats)} 通道")
    return stats


def derive_db_stats(st, fallback=(SAR_TRAIN_FALLBACK_MEAN, SAR_TRAIN_FALLBACK_STD)):
    """把阶段1统计量解释为 dB 域的 (mean, std)，仅用于 SAR 纹理通道"""
    mn = float(st.get('min', 0.0))
    mx = float(st.get('max', 1.0))
    m = float(st.get('mean', 0.0))
    s = float(st.get('std', 1.0))
    span = mx - mn
    if (0.0 <= mn <= 1.5) and (0.0 <= mx <= 1.5) and span <= 1.5:
        return fallback[0], fallback[1], 'fallback(no_db_range)'
    if (-45.0 <= m <= 45.0) and (0.5 <= s <= 30.0) and span > 5.0:
        return m, s, 'dB'
    if span > 1e-6:
        return mn + m * span, s * span, 'normalized->dB'
    return fallback[0], fallback[1], 'fallback'


def load_training_sar_quantiles(stats):
    """强制 C 波段经验值，避免阶段1统计量反推失真"""
    mean = SAR_TRAIN_FALLBACK_MEAN
    std = SAR_TRAIN_FALLBACK_STD
    domain = 'forced_fallback_C_band'

    probs = [p for _, p in SAR_QUANTILE_Z]
    qs = np.array([mean + z * std for z, _ in SAR_QUANTILE_Z], dtype=np.float64)

    print(f"[阶段4] SAR 训练集分位点（强制经验值 mean={mean} std={std}）:")
    print(f"  p1={qs[0]:.2f} p5={qs[1]:.2f} p25={qs[2]:.2f} p50={qs[3]:.2f} "
          f"p75={qs[4]:.2f} p95={qs[5]:.2f} p99={qs[6]:.2f}")

    return dict(mean=float(mean), std=float(std), domain=domain,
                probs=probs, quantiles=qs,
                source_stage1=stats.get(3, None))


def load_train_rgb_quantiles():
    if not os.path.exists(RGB_DIST_PATH):
        print(f"[阶段4][警告] 未找到 {os.path.basename(RGB_DIST_PATH)}，"
              f"退回 scale_only")
        return None
    raw = np.load(RGB_DIST_PATH, allow_pickle=True)
    if isinstance(raw, np.ndarray) and raw.dtype == object:
        raw = raw.item()
    if not isinstance(raw, dict):
        return None
    out = {}
    for k, v in raw.items():
        try:
            idx = int(k)
        except (TypeError, ValueError):
            continue
        arr = np.asarray(v, dtype=np.float64).ravel()
        if arr.size >= 2:
            out[idx] = arr
    print(f"[阶段4] 训练集RGB分位数通道 {sorted(out.keys())}")
    return out if out else None


# ============================================================
# 5. z-score 与对齐
# ============================================================
def zscore_from_stats(x, st, clip_z=8.0):
    """阶段1口径：min-max 到[0,1] 后 (x-mean)/std"""
    mn = float(st.get('min', 0.0))
    mx = float(st.get('max', 1.0))
    mean = float(st.get('mean', 0.0))
    std = float(st.get('std', 1.0))
    if abs(mean) > 1.5:
        mean /= 255.0
        std /= 255.0
    if std <= 1e-8:
        std = 1.0
    span = mx - mn if (mx - mn) > 1e-8 else 1.0
    x01 = np.clip((x - mn) / span, 0.0, 1.0)
    return np.clip((x01 - mean) / std, -clip_z, clip_z).astype(np.float32)


def zscore_train_db(x, tq, clip_z=8.0):
    """SAR 匹配后直接用训练 dB 的 mean/std 做 z-score"""
    z = (x - tq['mean']) / max(tq['std'], 1e-6)
    return np.clip(z, -clip_z, clip_z).astype(np.float32)


def align_channel(x01, idx, train_q, roi, mode=OPTICAL_ALIGN_MODE):
    if mode == 'none':
        return np.clip(x01, 0.0, 1.0).astype(np.float32)
    if mode == 'scale_only' or train_q is None or idx not in train_q:
        if mode == 'percentile' and (train_q is None or idx not in train_q):
            print(f"[阶段4][警告] 通道{idx} 无训练分位数，退回 scale_only")
        return np.clip(x01, 0.0, 1.0).astype(np.float32)

    sel = roi if roi is not None else np.isfinite(x01)
    vals = x01[sel]
    vals = vals[np.isfinite(vals)]
    if vals.size < 1000:
        return np.clip(x01, 0.0, 1.0).astype(np.float32)

    hz1, hz99 = np.percentile(vals, [1, 99])
    tr = train_q[idx]
    t1, t99 = float(tr[0]), float(tr[-1])
    if (hz99 - hz1) < 1e-6 or (t99 - t1) < 1e-6:
        return np.clip(x01, 0.0, 1.0).astype(np.float32)

    out = (x01 - hz1) / (hz99 - hz1) * (t99 - t1) + t1
    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    print(f"[阶段4] ch{idx} 分位对齐: 横州 {hz1:.4f}/{hz99:.4f} "
          f"-> 训练 {t1:.4f}/{t99:.4f}")
    return out


# ============================================================
# 6. SAR 处理
# ============================================================
def dn_to_db_generic(dn, valid, tag=''):
    """幅度/功率自动判别，返回 (db, db_mode)"""
    raw = dn[valid]
    if raw.size == 0:
        die(f"{tag} 无有效像素")

    if float(np.percentile(raw, 99)) < 50 and float(np.min(raw)) < -3:
        print(f"[阶段4] {tag} 疑似已是 dB，跳过对数")
        return np.where(valid, dn, np.nan).astype(np.float32), 'already_db'

    vmax = float(np.percentile(raw, 99))
    if vmax > SAR_AMPLITUDE_P99_THRESHOLD:
        print(f"[阶段4] {tag} 为幅度量纲(p99={vmax:.1f})，执行 20*log10")
        db = np.where(valid, 20.0 * np.log10(np.clip(dn, 1e-5, None)),
                      np.nan).astype(np.float32)
        return db, '20log10_amplitude'

    print(f"[阶段4] {tag} 为功率量纲(p99={vmax:.4f})，执行 10*log10")
    db = np.where(valid, 10.0 * np.log10(np.clip(dn, 1e-5, None)),
                  np.nan).astype(np.float32)
    return db, '10log10_power'


def match_quantiles(db, valid, roi, tq, tag=''):
    """7 分位点线性映射到训练分布，返回 (matched, info)"""
    sel = valid & roi
    vals = db[sel]
    vals = vals[np.isfinite(vals)]
    if vals.size < 1000:
        print(f"[阶段4][警告] {tag} ROI内有效像素过少({vals.size})，跳过分位对齐")
        return db, dict(enabled=False, reason='too_few_valid_pixels')

    probs = np.array(tq['probs'], dtype=np.float64)
    hz_q = np.percentile(vals, probs * 100.0).astype(np.float64)
    for i in range(1, len(hz_q)):
        if hz_q[i] <= hz_q[i - 1] + 1e-6:
            hz_q[i] = hz_q[i - 1] + 1e-6

    tr_q = np.asarray(tq['quantiles'], dtype=np.float64)
    f = interp1d(hz_q, tr_q, kind='linear', bounds_error=False,
                 fill_value=(float(tr_q[0]), float(tr_q[-1])))
    matched = f(db).astype(np.float32)
    matched = np.clip(matched, float(tr_q[0]), float(tr_q[-1]))

    ms = sel & np.isfinite(matched)
    m1, m50, m99 = np.percentile(matched[ms], [1, 50, 99])
    r1, r50, r99 = np.percentile(vals, [1, 50, 99])
    print(f"[阶段4] {tag} 分位对齐: 原始 p1/p50/p99="
          f"{r1:.2f}/{r50:.2f}/{r99:.2f} -> 匹配后 {m1:.2f}/{m50:.2f}/{m99:.2f}")

    info = dict(
        enabled=True,
        method='interp1d 分段线性, 7个分位点, 超出范围clip到两端',
        probs=[float(p) for p in probs],
        training_quantiles=[float(v) for v in tr_q],
        raw_quantiles=[float(v) for v in hz_q],
        raw_p1_p50_p99=[float(r1), float(r50), float(r99)],
        matched_p1_p50_p99=[float(m1), float(m50), float(m99)],
        training_mean_std=[float(tq['mean']), float(tq['std'])],
        training_stat_domain=tq['domain'],
    )
    return matched, info


def denoise_sar(db, n_px, force_mode=None):
    mode = force_mode or SAR_DENOISE_MODE
    if mode == 'auto':
        mode = 'gauss' if n_px > AUTO_BIG_IMAGE_PX else 'bm3d'
    if mode == 'bm3d':
        try:
            import bm3d
            print(f"[阶段4] SAR 去噪: BM3D (sigma={BM3D_SIGMA}, {n_px:,}px)")
            return bm3d.bm3d(db.astype(np.float32),
                             BM3D_SIGMA).astype(np.float32), 'bm3d'
        except ImportError:
            print("[阶段4][警告] 未安装 bm3d，降级为高斯")
        except Exception as e:
            print(f"[阶段4][警告] BM3D 失败({e})，降级为高斯")
    print(f"[阶段4] SAR 去噪: 高斯 (sigma={GAUSS_FALLBACK_SIGMA}, {n_px:,}px)")
    return gaussian_filter(db, sigma=GAUSS_FALLBACK_SIGMA).astype(np.float32), 'gauss'


def process_sar(grid, roi, tq):
    dn = read_aligned(SAR_PATH, grid, tag=os.path.basename(SAR_PATH))
    with rasterio.open(SAR_PATH) as src:
        nd_val = src.nodata
    if nd_val is not None:
        dn[dn == nd_val] = np.nan

    valid = np.isfinite(dn)
    if SAR_ZERO_AS_NODATA:
        valid &= (dn > 0)

    n_valid = int(valid.sum())
    n_all = dn.size
    n_roi = int(roi.sum())
    n_roi_valid = int((valid & roi).sum())
    cover_all = n_valid / max(n_all, 1)
    cover_roi = n_roi_valid / max(n_roi, 1)

    print(f"[阶段4] SAR 有效覆盖: {cover_all*100:.2f}% (全图) / "
          f"{cover_roi*100:.2f}% (ROI内)")
    if cover_roi < SAR_VALID_COVER_WARN:
        print(f"[阶段4][严重警告] SAR 在 ROI 内覆盖率仅 {cover_roi*100:.2f}%，"
              f"边界区域可能被中值填充")

    if n_roi_valid == 0:
        die("SAR 在 ROI 内无任何有效像素")

    db, db_mode = dn_to_db_generic(dn, valid, tag='SAR')
    del dn
    gc.collect()

    db = np.clip(db, SAR_DB_MIN, None)
    p1, p50, p99 = np.nanpercentile(db[valid], [1, 50, 99])
    print(f"[阶段4] SAR dB 横州原始: p1={p1:.2f} p50={p50:.2f} p99={p99:.2f}")
    if db_mode == '20log10_amplitude' and p50 > 30:
        print("[阶段4][提示] 匹配前 dB 落在 30~80 属正常：GRD 未施加 "
              "calibration LUT，绝对偏移由分位对齐补偿")

    fill_raw = float(np.nanmedian(db[valid]))
    db_den, sar_mode = denoise_sar(
        np.where(valid, db, fill_raw).astype(np.float32), db.size)

    if SAR_QUANTILE_MATCH:
        db_matched, qm_info = match_quantiles(db_den, valid, roi, tq, tag='SAR')
    else:
        db_matched, qm_info = db_den, dict(enabled=False, reason='config_off')

    del db, db_den
    gc.collect()

    vv = db_matched[valid]
    vv = vv[np.isfinite(vv)]
    fill_val = float(np.median(vv)) if vv.size else float(tq['mean'])
    final = np.where(valid, db_matched, fill_val).astype(np.float32)
    print(f"[阶段4] SAR 无效像素填充值(匹配后中位数): {fill_val:.3f} dB")

    info = dict(
        db_mode=db_mode,
        denoise_mode=sar_mode,
        valid_coverage=dict(
            full_image=float(cover_all), roi=float(cover_roi),
            n_valid=int(n_valid), n_pixels=int(n_all),
            n_roi_valid=int(n_roi_valid), n_roi=int(n_roi),
            warn_threshold=float(SAR_VALID_COVER_WARN),
            warned=bool(cover_roi < SAR_VALID_COVER_WARN),
        ),
        quantile_match=qm_info,
        fill_value_db=fill_val,
        raw_p1_p50_p99=[float(p1), float(p50), float(p99)],
        known_bias=('S1 与训练集 SAR 传感器不同（跨传感器泛化），'
                    '且未施加 calibration LUT，所得 dB 为相对量；'
                    '通过分位对齐近似训练分布，属工程近似，论文需申报'),
    )
    return final, info
# ============================================================
# 7. 8 通道构建（全图）
# ============================================================
def build_8ch(grid, stats, train_q, sar_tq, roi):
    H, W = grid['height'], grid['width']
    cube = np.zeros((8, H, W), dtype=np.float32)

    mode = OPTICAL_ALIGN_MODE
    if mode == 'percentile' and train_q is None:
        mode = 'scale_only'
    print(f"[阶段4] 光学对齐模式: {mode}")

    print("[阶段4] 读取 S2 三个波段...")
    r_raw = read_aligned(S2_B04, grid, tag='S2_B04/Red')
    g_raw = read_aligned(S2_B03, grid, tag='S2_B03/Green')
    b_raw = read_aligned(S2_B02, grid, tag='S2_B02/Blue')

    scale = S2_REFLECTANCE_SCALE
    if S2_AUTO_DETECT_REFLECTANCE:
        finite = r_raw[np.isfinite(r_raw)]
        p99 = float(np.percentile(finite, 99)) if finite.size else 0.0
        if p99 <= 1.5:
            scale = 1.0
            print(f"[阶段4] S2 已是反射率(p99={p99:.3f})，跳过 /10000")
        else:
            print(f"[阶段4] S2 为 DN(p99={p99:.1f})，执行 /{scale:.0f}")

    r = np.clip(r_raw / scale, 0.0, 1.0)
    g = np.clip(g_raw / scale, 0.0, 1.0)
    b = np.clip(b_raw / scale, 0.0, 1.0)
    del r_raw, g_raw, b_raw
    gc.collect()

    for nm, arr in (('R', r), ('G', g), ('B', b)):
        print(f"[阶段4]   反射率{nm}: p1={np.percentile(arr,1):.4f} "
              f"p50={np.percentile(arr,50):.4f} p99={np.percentile(arr,99):.4f}")

    r01 = align_channel(r, 0, train_q, roi, mode)
    g01 = align_channel(g, 1, train_q, roi, mode)
    b01 = align_channel(b, 2, train_q, roi, mode)
    del r, g, b
    gc.collect()

    cube[0] = zscore_from_stats(r01 * 255.0, stats[0])
    cube[1] = zscore_from_stats(g01 * 255.0, stats[1])
    cube[2] = zscore_from_stats(b01 * 255.0, stats[2])

    eps = 1e-6
    ndwi = (g01 - r01) / (g01 + r01 + eps)
    gli = (2.0 * g01 - r01 - b01) / (2.0 * g01 + r01 + b01 + eps)
    mndwi = (g01 - b01) / (g01 + b01 + eps)
    cube[4] = zscore_from_stats(ndwi, stats.get(4, stats[3]))
    cube[5] = zscore_from_stats(gli, stats.get(5, stats[3]))
    cube[6] = zscore_from_stats(mndwi, stats.get(6, stats[3]))
    del ndwi, gli, mndwi, r01, g01, b01
    gc.collect()
    print("[阶段4] 光学通道与指数完成")

    print("[阶段4] 处理 SAR（dB -> 去噪 -> 分位对齐）...")
    db_matched, sar_info = process_sar(grid, roi, sar_tq)
    cube[3] = zscore_train_db(db_matched, sar_tq)
    print(f"[阶段4] SAR 通道 z-score 后: "
          f"min={cube[3].min():.2f} p50={np.median(cube[3]):.2f} "
          f"max={cube[3].max():.2f}")

    tex = uniform_filter(db_matched, size=SAR_TEXTURE_WIN, mode='nearest')
    st7 = stats.get(7, None)
    if st7 is not None:
        _, _, dom7 = derive_db_stats(st7)
        if dom7.startswith('fallback'):
            cube[7] = zscore_train_db(tex, sar_tq)
        else:
            shift = 255.0 if abs(float(st7.get('mean', 0.0))) > 1.5 else 1.0
            cube[7] = zscore_from_stats(tex * shift, st7)
    else:
        cube[7] = zscore_train_db(tex, sar_tq)
    del db_matched, tex
    gc.collect()

    print("[阶段4] 8 通道构建完成")
    return cube, sar_info, mode


# ============================================================
# 8. 8 通道构建（子区，供三策略对比）
# ============================================================
def build_cube_region(grid, r0, c0, h, w, roi_sub, stats, train_q, sar_tq,
                      do_adapt):
    """
    do_adapt=False -> 策略1 直接迁移（不做任何分位对齐）
    do_adapt=True  -> 策略2/3 分位对齐
    对比实验统一用高斯去噪，唯一变量是「是否域适配」
    """
    cube = np.zeros((8, h, w), np.float32)
    tag = '对齐' if do_adapt else '直接'

    r_raw = read_region(S2_B04, grid, r0, c0, h, w, tag='S2_B04')
    g_raw = read_region(S2_B03, grid, r0, c0, h, w, tag='S2_B03')
    b_raw = read_region(S2_B02, grid, r0, c0, h, w, tag='S2_B02')

    finite = r_raw[np.isfinite(r_raw)]
    p99 = float(np.percentile(finite, 99)) if finite.size else 0.0
    scale = 1.0 if p99 <= 1.5 else S2_REFLECTANCE_SCALE

    r = np.clip(r_raw / scale, 0.0, 1.0)
    g = np.clip(g_raw / scale, 0.0, 1.0)
    b = np.clip(b_raw / scale, 0.0, 1.0)
    del r_raw, g_raw, b_raw
    gc.collect()

    if do_adapt and train_q is not None:
        r01 = _align_pct_region(r, 0, train_q, roi_sub)
        g01 = _align_pct_region(g, 1, train_q, roi_sub)
        b01 = _align_pct_region(b, 2, train_q, roi_sub)
    else:
        r01, g01, b01 = r, g, b
        if not do_adapt:
            print(f"[阶段4][对比] {tag}：光学仅线性量纲，未做分位对齐")

    cube[0] = zscore_from_stats(r01 * 255.0, stats[0])
    cube[1] = zscore_from_stats(g01 * 255.0, stats[1])
    cube[2] = zscore_from_stats(b01 * 255.0, stats[2])

    eps = 1e-6
    ndwi = (g01 - r01) / (g01 + r01 + eps)
    gli = (2.0 * g01 - r01 - b01) / (2.0 * g01 + r01 + b01 + eps)
    mndwi = (g01 - b01) / (g01 + b01 + eps)
    cube[4] = zscore_from_stats(ndwi, stats.get(4, stats[3]))
    cube[5] = zscore_from_stats(gli, stats.get(5, stats[3]))
    cube[6] = zscore_from_stats(mndwi, stats.get(6, stats[3]))
    del ndwi, gli, mndwi, r01, g01, b01, r, g, b
    gc.collect()

    dn = read_region(SAR_PATH, grid, r0, c0, h, w, fill=np.nan,
                     tag=os.path.basename(SAR_PATH))
    valid = np.isfinite(dn) & (dn > 0)
    if int(valid.sum()) == 0:
        die("对比子区内 SAR 无有效像素")

    db, db_mode = dn_to_db_generic(dn, valid, tag=f'对比子区({tag})')
    del dn
    gc.collect()
    db = np.clip(db, SAR_DB_MIN, None)

    fill_raw = float(np.nanmedian(db[valid]))
    db_den, _ = denoise_sar(np.where(valid, db, fill_raw).astype(np.float32),
                            db.size, force_mode=COMPARE_DENOISE)

    if do_adapt:
        db_matched, _ = match_quantiles(db_den, valid, roi_sub, sar_tq,
                                        tag=f'对比子区({tag})')
    else:
        db_matched = db_den
        print(f"[阶段4][对比] {tag}：SAR 不做分位对齐")

    cube[3] = zscore_train_db(db_matched, sar_tq)
    tex = uniform_filter(db_matched, size=SAR_TEXTURE_WIN, mode='nearest')
    st7 = stats.get(7)
    if st7 is not None and abs(float(st7.get('mean', 0.0))) < 1.5:
        cube[7] = zscore_from_stats(tex, st7)
    else:
        cube[7] = zscore_train_db(tex, sar_tq)

    ch4 = cube[3][roi_sub]
    diag = dict(
        sar_db_mode=db_mode,
        sar_raw_p50=float(np.nanpercentile(db[valid], 50)),
        sar_ch_mean=float(ch4.mean()),
        sar_ch_std=float(ch4.std()),
        sar_ch_saturated_ratio=float((np.abs(ch4) >= 7.99).mean()),
    )
    del db, db_den, db_matched, tex
    gc.collect()

    cube[:, ~roi_sub] = 0.0
    return cube, diag


def _align_pct_region(x, idx, rgb_q, roi_sub):
    if idx not in rgb_q:
        return x
    sel = roi_sub & np.isfinite(x)
    vals = x[sel]
    if vals.size < 1000:
        return x
    hz1, hz99 = np.percentile(vals, [1, 99])
    tr = rgb_q[idx]
    t1, t99 = float(tr[0]), float(tr[-1])
    if (hz99 - hz1) < 1e-6 or (t99 - t1) < 1e-6:
        return x
    out = (x - hz1) / (hz99 - hz1) * (t99 - t1) + t1
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ============================================================
# 9. 光学通道顺序自检
# ============================================================
def check_optical_channel_order():
    try:
        import glob
        opts = sorted(glob.glob(os.path.join(TRAIN_OPT_DIR, '*.TIF')) +
                      glob.glob(os.path.join(TRAIN_OPT_DIR, '*.tif')))
        lbls = sorted(glob.glob(os.path.join(TRAIN_LBL_DIR, '*.TIF')) +
                      glob.glob(os.path.join(TRAIN_LBL_DIR, '*.tif')))
        if not opts or not lbls:
            print("[阶段4][自检] 训练集路径为空，跳过")
            return None

        om, lm = {}, {}
        for p in opts:
            i = _extract_id(p)
            if i:
                om[i] = p
        for p in lbls:
            i = _extract_id(p)
            if i:
                lm[i] = p
        common = sorted(set(om) & set(lm))
        pairs = ([(om[i], lm[i]) for i in common[:5]] if common
                 else [(opts[0], lbls[0])])

        for op, lp in pairs:
            with rasterio.open(op) as s:
                arr = s.read()
            with rasterio.open(lp) as s:
                lbl = s.read(1)
            if arr.shape[1:] != lbl.shape:
                continue
            ch1, ch2 = arr[0].astype(np.float32), arr[1].astype(np.float32)
            water, land = (lbl == 1), (lbl == 0)
            if water.sum() < 100 or land.sum() < 100:
                continue

            def ndwi(a, b):
                return (b - a) / (b + a + 1e-6)

            pw = float(ndwi(ch1, ch2)[water].mean())
            pl = float(ndwi(ch1, ch2)[land].mean())
            sw = float(ndwi(ch2, ch1)[water].mean())
            sl = float(ndwi(ch2, ch1)[land].mean())

            print("=" * 70)
            print("[阶段4][自检] 光学通道顺序验证")
            print(f"  ch1=R,ch2=G -> 水体={pw:+.4f} 背景={pl:+.4f} "
                  f"分离度={pw-pl:+.4f}")
            print(f"  ch1=G,ch2=R -> 水体={sw:+.4f} 背景={sl:+.4f} "
                  f"分离度={sw-sl:+.4f}")
            if (pw - pl) > (sw - sl):
                print("  结论: ch1=红, ch2=绿 正确")
                verdict = 'RGB_confirmed'
            else:
                print("  结论: [严重警告] 通道顺序可能为 BGR")
                verdict = 'order_suspect'
            print("=" * 70)
            return dict(verdict=verdict, sample=os.path.basename(op),
                        assumed=dict(water=pw, land=pl, sep=pw - pl),
                        swapped=dict(water=sw, land=sl, sep=sw - sl))
        print("[阶段4][自检] 无合适样本")
        return None
    except Exception as e:
        print(f"[阶段4][自检] 失败: {e}")
        return None


# ============================================================
# 10. 模型与推理
# ============================================================
def _build_model(in_ch=8):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DoubleConv(nn.Module):
        def __init__(self, ci, co):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                nn.Conv2d(co, co, 3, padding=1, bias=False),
                nn.BatchNorm2d(co), nn.ReLU(inplace=True))

        def forward(self, x):
            return self.block(x)

    class CBAM(nn.Module):
        def __init__(self, ch, reduction=8, kernel=7):
            super().__init__()
            hid = max(ch // reduction, 4)
            self.mlp = nn.Sequential(nn.Conv2d(ch, hid, 1, bias=False),
                                     nn.ReLU(inplace=True),
                                     nn.Conv2d(hid, ch, 1, bias=False))
            self.spatial = nn.Conv2d(2, 1, kernel, padding=kernel // 2,
                                     bias=False)

        def forward(self, x):
            s = torch.sigmoid
            x = x * s(self.mlp(F.adaptive_avg_pool2d(x, 1))
                      + self.mlp(F.adaptive_max_pool2d(x, 1)))
            a = torch.mean(x, dim=1, keepdim=True)
            m = torch.max(x, dim=1, keepdim=True)[0]
            return x * s(self.spatial(torch.cat([a, m], dim=1)))

    class UNetCBAM(nn.Module):
        def __init__(self, in_ch_, base=32):
            super().__init__()
            c = [base, base * 2, base * 4, base * 8, base * 16]
            self.pool = nn.MaxPool2d(2)
            self.e1 = DoubleConv(in_ch_, c[0])
            self.e2 = DoubleConv(c[0], c[1])
            self.e3 = DoubleConv(c[1], c[2])
            self.e4 = DoubleConv(c[2], c[3])
            self.bott = DoubleConv(c[3], c[4])
            self.a1, self.a2 = CBAM(c[0]), CBAM(c[1])
            self.a3, self.a4 = CBAM(c[2]), CBAM(c[3])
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
            import torch as _t
            s1 = self.a1(self.e1(x))
            s2 = self.a2(self.e2(self.pool(s1)))
            s3 = self.a3(self.e3(self.pool(s2)))
            s4 = self.a4(self.e4(self.pool(s3)))
            b = self.bott(self.pool(s4))
            d = self.d4(_t.cat([self.u4(b), s4], 1))
            d = self.d3(_t.cat([self.u3(d), s3], 1))
            d = self.d2(_t.cat([self.u2(d), s2], 1))
            d = self.d1(_t.cat([self.u1(d), s1], 1))
            return self.out(d)

    return UNetCBAM(in_ch, base=ENCODER_BASE), torch


def load_model(in_ch=8):
    import torch
    if not os.path.exists(CKPT_PATH):
        die(f"模型权重不存在: {CKPT_PATH}")
    model, torch = _build_model(in_ch)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(CKPT_PATH, map_location=device)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[阶段4] 模型已加载: {os.path.basename(CKPT_PATH)} | "
          f"device={device} | in_ch={in_ch}")
    return model, device, torch


def make_gauss_weight(size, ratio=BLEND_SIGMA_RATIO):
    sigma = max(size * ratio, 1e-3)
    ax = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    w = np.outer(g, g).astype(np.float32)
    w /= w.max()
    return np.maximum(w, 1e-3)


def sliding_windows(H, W, patch, stride, roi=None):
    coords = []
    rows = list(range(0, max(H - patch, 0) + 1, stride)) or [0]
    cols = list(range(0, max(W - patch, 0) + 1, stride)) or [0]
    if rows[-1] + patch < H:
        rows.append(max(H - patch, 0))
    if cols[-1] + patch < W:
        cols.append(max(W - patch, 0))
    for r in sorted(set(min(v, max(H - patch, 0)) for v in rows)):
        for c in sorted(set(min(v, max(W - patch, 0)) for v in cols)):
            if roi is not None and not roi[r:r + patch, c:c + patch].any():
                continue
            coords.append((r, c))
    return coords


def infer_probability(cube, roi, model, device, torch, tag=''):
    _, H, W = cube.shape
    patch = PATCH_SIZE
    if H < patch or W < patch:
        die(f"网格 {H}x{W} 小于 patch {patch}")

    prob_sum = np.zeros((H, W), np.float32)
    w_sum = np.zeros((H, W), np.float32)
    weight = make_gauss_weight(patch)

    coords = sliding_windows(H, W, patch, PATCH_STRIDE, roi)
    print(f"[阶段4] {tag} 滑窗数 {len(coords)}")

    bx, bc = [], []

    def flush():
        if not bx:
            return
        batch = np.stack(bx, 0)
        with torch.no_grad():
            logits = model(torch.from_numpy(batch).to(device))
            probs = torch.sigmoid(logits)[:, 0].float().cpu().numpy()
        for (r, c), p in zip(bc, probs):
            prob_sum[r:r + patch, c:c + patch] += p * weight
            w_sum[r:r + patch, c:c + patch] += weight
        bx.clear()
        bc.clear()

    for r, c in tqdm(coords, desc=f"[阶段4] {tag} 推理"):
        bx.append(cube[:, r:r + patch, c:c + patch])
        bc.append((r, c))
        if len(bx) >= INFER_BATCH:
            flush()
    flush()

    covered = w_sum > 0
    prob = np.full((H, W), np.nan, np.float32)
    prob[covered] = prob_sum[covered] / w_sum[covered]
    prob = np.where(roi, prob, np.nan).astype(np.float32)
    print(f"[阶段4] {tag} 推理完成，覆盖 {int(covered.sum()):,} 像素")
    return prob


# ============================================================
# 11. 概率分布诊断
# ============================================================
def report_probability_distribution(prob, roi, thr=THR, tag=''):
    sel = np.isfinite(prob) & roi
    if not sel.any():
        print(f"[阶段4][严重警告] {tag} ROI 内无有效概率")
        return dict(n=0, quantiles={}, counts={}, n_ge_thr=0,
                    n_ge_0_3=0, n_ge_0_45=0)

    v = prob[sel]
    qs = np.percentile(v, [0, 1, 25, 50, 75, 99, 100])

    print("-" * 70)
    print(f"[阶段4] {tag} 概率分布（ROI内 {v.size:,} 像素）:")
    print(f"  min={qs[0]:.4f} p1={qs[1]:.4f} p25={qs[2]:.4f} "
          f"p50={qs[3]:.4f} p75={qs[4]:.4f} p99={qs[5]:.4f} max={qs[6]:.4f}")

    counts = {}
    for t in (0.3, 0.4, 0.45, 0.5, 0.55, 0.7, 0.8, 0.9):
        n = int((v >= t).sum())
        counts[f'{t:.2f}'] = n
        print(f"  概率>={t:.2f}: {n:,} ({n/v.size*100:.3f}%)")

    n_thr = int((v >= thr).sum())
    n_low = int((v >= 0.3).sum())

    if n_thr == 0:
        if n_low > 0:
            print(f"[阶段4][严重警告] 阈值 {thr} 下切不出水体，"
                  f"但概率>=0.3 有 {n_low:,} 像素，阈值偏严")
        else:
            print(f"[阶段4][严重警告] 阈值 {thr} 下为0，且概率>=0.3 也为0，"
                  f"模型输出整体贴地")
    print("-" * 70)

    return dict(
        n=int(v.size),
        quantiles=dict(min=float(qs[0]), p1=float(qs[1]), p25=float(qs[2]),
                       p50=float(qs[3]), p75=float(qs[4]), p99=float(qs[5]),
                       max=float(qs[6])),
        counts=counts,
        n_ge_thr=n_thr,
        n_ge_0_3=n_low,
        n_ge_0_45=int((v >= 0.45).sum()),
    )


# ============================================================
# 12. 后处理与基础面积统计
# ============================================================
def finalize_mask(prob, roi, perm_water, thr=THR, tag=''):
    filled = np.where(np.isfinite(prob), prob, 0.0)
    water = (filled >= thr) & roi
    n0 = int(water.sum())

    if MORPH_OPEN:
        water = binary_opening(water, structure=np.ones((3, 3), bool))

    if MIN_CC_PX > 1:
        lab, n = cc_label(water)
        if n > 0:
            sizes = np.bincount(lab.ravel())
            small = np.where(sizes < MIN_CC_PX)[0]
            small = small[small != 0]
            if small.size:
                water &= ~np.isin(lab, small)

    new_in = water & (~perm_water)
    print(f"[阶段4] {tag} 阈值 {thr}: 原始水体 {n0:,} -> "
          f"后处理 {int(water.sum()):,} -> 新增淹没 {int(new_in.sum()):,} 像素")
    return new_in, water


def compute_area_stats(new_in, water, perm, roi, grid):
    tr = grid['transform']
    px_m2 = abs(float(tr.a) * float(tr.e) - float(tr.b) * float(tr.d))
    px_km2 = px_m2 / 1e6

    n_new, n_w, n_p, n_roi = (int(new_in.sum()), int(water.sum()),
                              int(perm.sum()), int(roi.sum()))
    new_km2 = n_new * px_km2
    roi_km2 = n_roi * px_km2

    st = dict(
        pixel_area_m2=px_m2, pixel_area_km2=px_km2,
        resolution_m=[float(grid['res'][0]), float(grid['res'][1])],
        roi_pixels=n_roi, roi_area_km2=roi_km2,
        predicted_water_pixels=n_w, predicted_water_km2=n_w * px_km2,
        permanent_water_pixels=n_p, permanent_water_km2=n_p * px_km2,
        new_inundation_pixels=n_new, new_inundation_km2=new_km2,
        new_inundation_ratio_of_hengzhou=(new_km2 / roi_km2
                                          if roi_km2 > 0 else None),
        predicted_water_ratio_of_hengzhou=((n_w * px_km2) / roi_km2
                                           if roi_km2 > 0 else None),
    )

    print("=" * 70)
    print("横州市新增淹没面积统计（扣除永久水体口径）")
    print("=" * 70)
    print(f"分辨率          : {grid['res'][0]} m | 单像素 {px_m2:.2f} m2")
    print(f"研究区总面积    : {roi_km2:.4f} km2")
    print(f"预测水体总面积  : {n_w*px_km2:.4f} km2")
    print(f"永久水体面积    : {n_p*px_km2:.4f} km2")
    print(f"新增淹没面积    : {new_km2:.4f} km2")
    if roi_km2 > 0:
        print(f"新增占比        : {new_km2/roi_km2*100:.4f}%")
    print("=" * 70)
    return st


# ============================================================
# 13. 面积分解：新增 / 消退 / 净增
# ============================================================
def compute_area_decomposition(grid, roi, post_water, new_in, tag=''):
    """
    灾前水体：S2 反射率 NDWI = (G-R)/(G+R) > PRE_NDWI_THR（默认 0）
    灾后水体：DECOMP_POST_SOURCE 指定
         'water'  = 全预测水体（含永久水体，方法学推荐）
         'new_in' = 已扣永久水体的新增淹没（严格照原指令）
    新增淹没 = 灾后 & ~灾前
    消退水体 = 灾前 & ~灾后
    净增面积 = 新增 - 消退
    """
    tr = grid['transform']
    px_km2 = abs(float(tr.a) * float(tr.e)) / 1e6
    eps = 1e-6

    print("=" * 70)
    print("面积分解（新增 / 消退 / 净增）")
    print("=" * 70)

    print(f"[阶段4] {tag} 读取灾前光学（仅 B03/B04 计算 NDWI）...")
    r_raw = read_aligned(S2_B04, grid, tag='pre-B04/Red')
    g_raw = read_aligned(S2_B03, grid, tag='pre-B03/Green')

    scale = S2_REFLECTANCE_SCALE
    if S2_AUTO_DETECT_REFLECTANCE:
        finite = r_raw[np.isfinite(r_raw)]
        p99 = float(np.percentile(finite, 99)) if finite.size else 0.0
        if p99 <= 1.5:
            scale = 1.0
            print(f"[阶段4] 灾前光学已是反射率(p99={p99:.3f})，跳过 /10000")

    r = np.clip(r_raw / scale, 0.0, 1.0)
    g = np.clip(g_raw / scale, 0.0, 1.0)
    del r_raw, g_raw
    gc.collect()

    ndwi = (g - r) / (g + r + eps)
    pre_water = (ndwi > PRE_NDWI_THR) & roi

    if PRE_WATER_MAX_REFL is not None:
        pre_water &= (0.5 * (r + g) < PRE_WATER_MAX_REFL)
        print(f"[阶段4] 灾前水体附加亮度约束: 0.5*(R+G) < {PRE_WATER_MAX_REFL}")
    del r, g, ndwi
    gc.collect()

    post = post_water if DECOMP_POST_SOURCE == 'water' else new_in

    new_mask = post & (~pre_water) & roi
    receded_mask = pre_water & (~post) & roi

    n_pre = int(pre_water.sum())
    n_post = int(post.sum())
    n_new = int(new_mask.sum())
    n_rec = int(receded_mask.sum())
    n_roi = int(roi.sum())

    pre_km2 = n_pre * px_km2
    post_km2 = n_post * px_km2
    new_km2 = n_new * px_km2
    rec_km2 = n_rec * px_km2
    net_km2 = new_km2 - rec_km2
    roi_km2 = n_roi * px_km2
    pre_frac = pre_km2 / roi_km2 if roi_km2 > 0 else 0.0

    print("--- 面积分解结果 ---")
    print(f"新增淹没面积： {new_km2:.2f} km²")
    print(f"消退水体面积： {rec_km2:.2f} km²")
    print(f"净增淹没面积： {net_km2:.2f} km²")
    print("--------------------")
    print(f"  [参考] 灾前水体面积 {pre_km2:.2f} km² "
          f"(占研究区 {pre_frac*100:.2f}%)")
    print(f"  [参考] 灾后水体面积 {post_km2:.2f} km² "
          f"(来源 {DECOMP_POST_SOURCE})")

    warning = None
    if pre_frac > PRE_WATER_FRAC_WARN:
        warning = (
            f"灾前水体占研究区 {pre_frac*100:.1f}%，超过 "
            f"{PRE_WATER_FRAC_WARN*100:.0f}% 合理上限。"
            f"可见光 NDWI=(G-R)/(G+R) 对植被同样为正，"
            f"很可能把植被误判为水体，导致新增面积被低估。"
            f"建议把 PRE_NDWI_THR 提到 0.1~0.2，"
            f"或设 PRE_WATER_MAX_REFL=0.25")
        print(f"[阶段4][严重警告] {warning}")

    if net_km2 < 0:
        print(f"[阶段4][警告] 净增面积为负（{net_km2:.2f} km²），"
              f"识别到的消退多于新增，请核对时相是否颠倒")

    return dict(
        method='灾前: S2反射率 NDWI=(G-R)/(G+R) 阈值法; '
               f'灾后: {DECOMP_POST_SOURCE}; '
               '新增=灾后&~灾前, 消退=灾前&~灾后, 净增=新增-消退',
        pre_ndwi_threshold=float(PRE_NDWI_THR),
        pre_water_max_refl=(float(PRE_WATER_MAX_REFL)
                            if PRE_WATER_MAX_REFL is not None else None),
        post_water_source=DECOMP_POST_SOURCE,
        pixel_area_km2=float(px_km2),
        roi_area_km2=float(roi_km2),
        pre_water_pixels=n_pre, pre_water_km2=float(pre_km2),
        pre_water_fraction_of_roi=float(pre_frac),
        post_water_pixels=n_post, post_water_km2=float(post_km2),
        new_inundation_pixels=n_new, new_inundation_km2=float(new_km2),
        receded_water_pixels=n_rec, receded_water_km2=float(rec_km2),
        net_increase_km2=float(net_km2),
        warning=warning,
        note=('新增淹没(分解口径)与 area_stats.new_inundation_km2'
              '(扣永久水体口径)回答不同问题，数值不等属正常'),
    )


# ============================================================
# 14. 灾情强度分级栅格（解锁阶段5）
# ============================================================
def write_disaster_level_tif(new_in, roi, grid):
    """
    按原方案：100x100 单元，新增淹没占比四级阈值
        <10% 一般(1) / 10~25% 较强(2) / 25~50% 强(3) / >=50% 极强(4)
    输出与 10m 网格同尺寸的等级栅格，nodata=0
    """
    step = int(round(LEVEL_GRID_M / grid['res'][0]))
    if step < 1:
        step = 1
    H, W = grid['height'], grid['width']

    rs = np.arange(0, H, step)
    cs = np.arange(0, W, step)
    w_int = np.add.reduceat(
        np.add.reduceat(new_in.astype(np.int32), rs, axis=0), cs, axis=1)
    r_int = np.add.reduceat(
        np.add.reduceat(roi.astype(np.int32), rs, axis=0), cs, axis=1)

    frac = np.divide(w_int, r_int,
                     out=np.zeros_like(w_int, dtype=np.float64),
                     where=(r_int > 0))

    t1, t2, t3 = LEVEL_THRESHOLDS
    lvl = np.zeros(frac.shape, np.int8)
    lvl[frac > 0] = 1
    lvl[frac >= t1] = 2
    lvl[frac >= t2] = 3
    lvl[frac >= t3] = 4
    lvl[r_int == 0] = 0

    full = np.repeat(np.repeat(lvl, step, axis=0), step, axis=1)[:H, :W]

    path = os.path.join(OUT_DIR, 'stage4_disaster_level.tif')
    prof = dict(driver='GTiff', height=H, width=W,
                crs=grid['crs'], transform=grid['transform'],
                count=1, dtype='uint8', nodata=0,
                compress='lzw', tiled=True,
                blockxsize=256, blockysize=256)
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(full.astype(np.uint8), 1)

    counts = {int(k): int((lvl == k).sum()) for k in (1, 2, 3, 4)}
    print(f"[阶段4] 强度分级栅格: {path}")
    print(f"        单元边长 {LEVEL_GRID_M:.0f}m | 阈值 {LEVEL_THRESHOLDS}")
    print(f"        单元数分布 1级={counts[1]:,} 2级={counts[2]:,} "
          f"3级={counts[3]:,} 4级={counts[4]:,}")

    return dict(
        path=path, grid_m=float(LEVEL_GRID_M), step_px=int(step),
        thresholds=[float(t) for t in LEVEL_THRESHOLDS],
        legend='0=无数据/边界外, 1=一般(<10%), 2=较强(10-25%), '
               '3=强(25-50%), 4=极强(>=50%)',
        cell_counts=counts,
        note='供阶段5 灾害评估直接读取；等级由新增淹没占比面积加权得到',
    )


# ============================================================
# 15. 三策略对比（子区）
# ============================================================
def _find_densest_window(water, win, block=200):
    H, W = water.shape
    rs = np.arange(0, H, block)
    cs = np.arange(0, W, block)
    small = np.add.reduceat(
        np.add.reduceat(water.astype(np.int32), rs, axis=0), cs, axis=1)
    bi, bj = np.unravel_index(int(np.argmax(small)), small.shape)
    cy = rs[bi] + block // 2
    cx = cs[bj] + block // 2
    r0 = int(np.clip(cy - win // 2, 0, max(H - win, 0)))
    c0 = int(np.clip(cx - win // 2, 0, max(W - win, 0)))
    return r0, c0


def _pick_compare_window(grid, new_in):
    H, W = grid['height'], grid['width']
    win = min(COMPARE_SUBSET_PX, H, W)
    if win < PATCH_SIZE:
        return None, None, 0

    if COMPARE_SUBSET_MODE == 'manual' and COMPARE_SUBSET_MANUAL is not None:
        r0, c0 = COMPARE_SUBSET_MANUAL
        r0 = int(np.clip(r0, 0, H - win))
        c0 = int(np.clip(c0, 0, W - win))
        return r0, c0, win

    if COMPARE_SUBSET_MODE == 'top_left':
        return 0, 0, win

    n_total = int(new_in.sum())
    if n_total < COMPARE_MIN_FLOOD_PX:
        print(f"[阶段4][对比][警告] 全图新增淹没仅 {n_total:,} 像素，"
              f"退回左上角子区，对比结果可能全为 0")
        return 0, 0, win

    r0, c0 = _find_densest_window(new_in, win, block=200)
    n_sub = int(new_in[r0:r0 + win, c0:c0 + win].sum())
    print(f"[阶段4][对比] 淹没最密集子区: row {r0}, col {c0}, "
          f"子区内淹没 {n_sub:,} / 全图 {n_total:,} 像素")
    return r0, c0, win


def finetune_pseudo(model, device, torch, cube, prob, roi_sub, seed=GLOBAL_SEED):
    """用策略2概率图作伪标签，冻结除 d1/out 外的层，微调 1 epoch"""
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    pos = np.isfinite(prob) & roi_sub & (prob >= PSEUDO_POS_THR)
    neg = np.isfinite(prob) & roi_sub & (prob <= PSEUDO_NEG_THR)
    valid = pos | neg
    n_valid = int(valid.sum())
    print(f"[阶段4][对比] 伪标签: 正 {int(pos.sum()):,} / 负 {int(neg.sum()):,} "
          f"/ 合计 {n_valid:,}")

    if n_valid < FINETUNE_MIN_VALID_PX:
        print(f"[阶段4][对比][警告] 高置信像素 {n_valid:,} < "
              f"{FINETUNE_MIN_VALID_PX}，跳过微调，策略3 = 策略2")
        return model, dict(skipped=True, reason='too_few_pseudo_pixels',
                           n_valid=n_valid, n_pos=int(pos.sum()),
                           n_neg=int(neg.sum()))

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith('d1.') or name.startswith('out.')
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[阶段4][对比] 微调参数 {n_train:,}/{n_total:,} "
          f"({n_train/n_total*100:.2f}%)")

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=FINETUNE_LR)

    H, W = cube.shape[1], cube.shape[2]
    cands = sliding_windows(H, W, PATCH_SIZE, PATCH_STRIDE, valid)
    if not cands:
        cands = [(0, 0)]
    rng = np.random.RandomState(seed)
    print(f"[阶段4][对比] 可用 patch {len(cands)} 个")

    model.train()
    losses = []
    for it in range(FINETUNE_ITERS):
        idxs = rng.choice(len(cands), size=min(FINETUNE_BATCH, len(cands)),
                          replace=len(cands) < FINETUNE_BATCH)
        xs, ys, ms = [], [], []
        for k in idxs:
            r, c = cands[k]
            xs.append(cube[:, r:r + PATCH_SIZE, c:c + PATCH_SIZE])
            tgt = np.zeros((PATCH_SIZE, PATCH_SIZE), np.float32)
            msk = np.zeros((PATCH_SIZE, PATCH_SIZE), bool)
            psub = pos[r:r + PATCH_SIZE, c:c + PATCH_SIZE]
            nsub = neg[r:r + PATCH_SIZE, c:c + PATCH_SIZE]
            tgt[psub] = 1.0
            msk |= psub
            msk |= nsub
            ys.append(tgt)
            ms.append(msk)

        xb = torch.from_numpy(np.stack(xs, 0)).to(device)
        yb = torch.from_numpy(np.stack(ys, 0)).to(device)
        mb = torch.from_numpy(np.stack(ms, 0)).to(device)
        if not mb.any():
            continue

        opt.zero_grad(set_to_none=True)
        logits = model(xb)[:, 0]
        loss = F.binary_cross_entropy_with_logits(logits[mb], yb[mb])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(float(loss.item()))

        if (it + 1) % 10 == 0:
            print(f"[阶段4][对比]   微调 iter {it+1}/{FINETUNE_ITERS}, "
                  f"loss={np.mean(losses[-10:]):.5f}")

    model.eval()
    for p in model.parameters():
        p.requires_grad = True

    return model, dict(skipped=False, n_valid=n_valid,
                       n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                       n_trainable=int(n_train), n_total=int(n_total),
                       iters=len(losses),
                       loss_start=float(losses[0]) if losses else None,
                       loss_end=float(losses[-1]) if losses else None,
                       lr=FINETUNE_LR)


def _postprocess_region(prob, roi_sub, perm_sub, grid, thr, tag):
    px_km2 = abs(float(grid['transform'].a) * float(grid['transform'].e)) / 1e6

    filled = np.where(np.isfinite(prob), prob, 0.0)
    water = (filled >= thr) & roi_sub
    n_raw = int(water.sum())

    if MORPH_OPEN:
        water = binary_opening(water, structure=np.ones((3, 3), bool))
    if MIN_CC_PX > 1:
        lab, n = cc_label(water)
        if n > 0:
            sizes = np.bincount(lab.ravel())
            small = np.where(sizes < MIN_CC_PX)[0]
            small = small[small != 0]
            if small.size:
                water &= ~np.isin(lab, small)

    new_in = water & (~perm_sub)
    n_new = int(new_in.sum())

    hi = np.isfinite(prob) & roi_sub & (prob >= PSEUDO_POS_THR)
    n_hi = int(hi.sum())

    pv = prob[np.isfinite(prob) & roi_sub]
    st = dict(
        new_inundation_km2=float(n_new * px_km2),
        high_conf_km2=float(n_hi * px_km2),
        high_conf_ratio=float(n_hi / n_new if n_new > 0 else 0.0),
        n_pred_pixels=n_new,
        n_water_raw=n_raw,
        prob_mean=float(pv.mean()) if pv.size else 0.0,
        prob_p50=float(np.median(pv)) if pv.size else 0.0,
        prob_p95=float(np.percentile(pv, 95)) if pv.size else 0.0,
        prob_max=float(pv.max()) if pv.size else 0.0,
    )
    print(f"[阶段4][对比] {tag}: 原始{n_raw:,} -> 新增{n_new:,} 像素 "
          f"= {st['new_inundation_km2']:.4f} km2 | 高置信 {n_hi:,} 像素")
    return st


def run_strategy_comparison(grid, roi, perm, stats, train_q, sar_tq,
                            new_in_full, thr_used):
    """三种跨域迁移策略对比（子区），返回 (list[dict], meta dict)"""
    print("\n" + "=" * 78)
    print("三策略对比实验（跨域迁移）")
    print("=" * 78)
    print("控制变量：模型权重、子区窗口、阈值、后处理、永久水体掩码全部一致")
    print("唯一变量：是否做域适配 / 是否伪标签微调")

    r0, c0, win = _pick_compare_window(grid, new_in_full)
    if r0 is None:
        print("[阶段4][对比][警告] 子区尺寸不足，跳过对比实验")
        return None, dict(skipped=True, reason='subset_too_small')

    roi_sub = roi[r0:r0 + win, c0:c0 + win]
    perm_sub = perm[r0:r0 + win, c0:c0 + win]
    px_km2 = abs(float(grid['transform'].a) * float(grid['transform'].e)) / 1e6

    meta = dict(
        subset=dict(row_off=int(r0), col_off=int(c0),
                    height=int(win), width=int(win),
                    area_km2=float(win * win * px_km2),
                    mode=COMPARE_SUBSET_MODE,
                    roi_pixels=int(roi_sub.sum()),
                    perm_pixels=int(perm_sub.sum()),
                    flood_pixels=float(new_in_full[r0:r0 + win,
                                                    c0:c0 + win].sum())),
        threshold_used=float(thr_used),
        denoise=COMPARE_DENOISE,
        control_variables='模型权重/窗口/阈值/后处理/永久水体掩码 完全一致',
        seed=int(GLOBAL_SEED),
    )

    if int(roi_sub.sum()) == 0:
        print("[阶段4][对比][警告] 子区内无边界内像素，跳过对比")
        return None, dict(skipped=True, reason='empty_roi')

    results = []

    # ---------- 策略1：直接迁移 ----------
    print("\n" + "-" * 78)
    print("策略 1 / 3：直接迁移（Direct Transfer，不做任何分位对齐）")
    print("-" * 78)
    cube1, diag1 = build_cube_region(grid, r0, c0, win, win, roi_sub,
                                     stats, train_q, sar_tq, do_adapt=False)
    m1, dev1, tch1 = load_model(in_ch=8)
    prob1 = infer_probability(cube1, roi_sub, m1, dev1, tch1, tag='[策略1]')
    s1 = _postprocess_region(prob1, roi_sub, perm_sub, grid, thr_used, '[策略1]')
    s1.update(diag1)
    s1.update(method='direct_transfer', method_cn='直接迁移',
              note='未做域适配，SAR 通道被 clip 饱和')
    results.append(s1)
    del cube1, prob1, m1
    gc.collect()
    if tch1.cuda.is_available():
        tch1.cuda.empty_cache()

    # ---------- 策略2：分位对齐 ----------
    print("\n" + "-" * 78)
    print("策略 2 / 3：分位对齐（Percentile Matching）")
    print("-" * 78)
    cube2, diag2 = build_cube_region(grid, r0, c0, win, win, roi_sub,
                                     stats, train_q, sar_tq, do_adapt=True)
    m2, dev2, tch2 = load_model(in_ch=8)
    prob2 = infer_probability(cube2, roi_sub, m2, dev2, tch2, tag='[策略2]')
    s2 = _postprocess_region(prob2, roi_sub, perm_sub, grid, thr_used, '[策略2]')
    s2.update(diag2)
    s2.update(method='percentile_matching', method_cn='分位对齐',
              note='消除 ~30dB 域偏移，恢复跨域泛化能力')
    results.append(s2)

    # ---------- 策略3：伪标签微调 ----------
    print("\n" + "-" * 78)
    print("策略 3 / 3：伪标签微调（Pseudo-label Fine-tuning）")
    print("-" * 78)
    m3, ft_info = finetune_pseudo(m2, dev2, tch2, cube2, prob2, roi_sub)
    prob3 = infer_probability(cube2, roi_sub, m3, dev2, tch2, tag='[策略3]')
    s3 = _postprocess_region(prob3, roi_sub, perm_sub, grid, thr_used, '[策略3]')
    s3.update(diag2)

    if abs(s3['new_inundation_km2'] - s2['new_inundation_km2']) < 1e-9:
        s3_note = '未改变结果（伪标签不足或梯度无效）'
    else:
        delta = ((s3['new_inundation_km2'] - s2['new_inundation_km2'])
                 / max(s2['new_inundation_km2'], 1e-9) * 100)
        s3_note = f'相对分位对齐变化 {delta:+.1f}%'
    s3.update(method='pseudo_label_finetune', method_cn='伪标签微调',
              note=s3_note)
    results.append(s3)

    meta['finetune'] = ft_info

    del cube2, prob2, prob3, m2
    gc.collect()
    if tch2.cuda.is_available():
        tch2.cuda.empty_cache()

    # ---------- 代理排序（无真值，无法套用原优先级） ----------
    def proxy_score(s):
        std_score = min(float(s.get('sar_ch_std', 0.0)) / 1.0, 1.0)
        sat_score = 1.0 - float(s.get('sar_ch_saturated_ratio', 1.0))
        hi_score = float(s.get('high_conf_ratio', 0.0))
        alive = 1.0 if s.get('new_inundation_km2', 0.0) > 0 else 0.0
        return round(alive * (0.40 * std_score + 0.20 * sat_score
                              + 0.40 * hi_score), 6)

    for s in results:
        s['proxy_score'] = proxy_score(s)
    best = max(results, key=lambda x: x['proxy_score'])
    meta['selection_rule'] = (
        '代理排序（无真值）：0.4*SAR通道std归一 + 0.2*(1-饱和率) '
        '+ 0.4*高置信占比，乘以前述输出非空开关')
    meta['selection_caveat'] = (
        '原方案优先级"新增面积相对误差 > IoU/Dice > 假阴性率"全部依赖真值，'
        '横州无标注，无法计算；此处为代理评估，论文需说明')
    meta['recommended'] = best['method_cn']

    # ---------- 控制台对比表 ----------
    print("\n" + "=" * 92)
    print("三种跨域迁移策略对比结果")
    print("=" * 92)
    print(f"| {'策略':<10} | {'新增淹没面积(km²)':>18} | {'高置信占比':>11} | "
          f"{'SAR通道标准差':>13} | 备注")
    print("|" + "-" * 12 + "|" + "-" * 20 + "|" + "-" * 13 + "|"
          + "-" * 15 + "|" + "-" * 34)
    for s in results:
        print(f"| {s['method_cn']:<10} | {s['new_inundation_km2']:>18.4f} | "
              f"{s['high_conf_ratio']*100:>10.2f}% | "
              f"{s['sar_ch_std']:>13.4f} | {s['note']}")
    print("=" * 92)
    print(f"最终推荐方案（代理排序）: {best['method_cn']}")

    print("\n详细指标：")
    names = [s['method_cn'] for s in results]
    print(f"{'指标':<26}" + ''.join(f"{n:>16}" for n in names))
    print("-" * (26 + 16 * len(names)))
    for key, label, fmt in [
        ('new_inundation_km2', '新增淹没面积(km2)', '{:.4f}'),
        ('high_conf_km2', '高置信面积(km2)', '{:.4f}'),
        ('high_conf_ratio', '高置信占预测比', '{:.2%}'),
        ('n_pred_pixels', '预测水图像素', '{:,}'),
        ('prob_mean', '概率均值', '{:.4f}'),
        ('prob_p50', '概率中位数', '{:.4f}'),
        ('prob_p95', '概率p95', '{:.4f}'),
        ('prob_max', '概率最大值', '{:.4f}'),
        ('sar_raw_p50', 'SAR原始dB中位数', '{:.2f}'),
        ('sar_ch_mean', 'SAR通道zscore均值', '{:.3f}'),
        ('sar_ch_std', 'SAR通道zscore标准差', '{:.4f}'),
        ('sar_ch_saturated_ratio', 'SAR通道饱和比例', '{:.2%}'),
        ('proxy_score', '代理得分', '{:.4f}'),
    ]:
        cells = []
        for s in results:
            v = s.get(key)
            cells.append(fmt.format(v) if v is not None else 'N/A')
        print(f"{label:<26}" + ''.join(f"{c:>16}" for c in cells))
    print("-" * (26 + 16 * len(names)))

    # ---------- CSV ----------
    cols = ['method', 'method_cn', 'new_inundation_km2', 'high_conf_km2',
            'high_conf_ratio', 'n_pred_pixels', 'prob_mean', 'prob_p50',
            'prob_p95', 'prob_max', 'sar_db_mode', 'sar_raw_p50',
            'sar_ch_mean', 'sar_ch_std', 'sar_ch_saturated_ratio',
            'proxy_score', 'note']
    rows = [dict((c, s.get(c)) for c in cols) for s in results]
    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, 'stage4_method_comparison.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[阶段4] 对比表已保存: {csv_path}")

    return results, meta


# ============================================================
# 16. 栅格保存
# ============================================================
def save_geotiffs(prob, mask_new, mask_perm, roi, grid):
    prof = dict(driver='GTiff', height=grid['height'], width=grid['width'],
                crs=grid['crs'], transform=grid['transform'],
                compress='lzw', tiled=True, blockxsize=256, blockysize=256)

    prob_path = os.path.join(OUT_DIR, 'stage4_hengzhou_prob.tif')
    out = np.where(np.isfinite(prob), prob, -9999.0).astype(np.float32)
    with rasterio.open(prob_path, 'w', count=1, dtype='float32',
                       nodata=-9999.0, **prof) as dst:
        dst.write(out, 1)
    print(f"[阶段4] 概率图: {prob_path}")

    mask_path = os.path.join(OUT_DIR, 'stage4_hengzhou_mask.tif')
    code = np.full((grid['height'], grid['width']), 255, np.uint8)
    code[roi] = 0
    code[mask_perm & roi] = 2
    code[mask_new] = 1
    with rasterio.open(mask_path, 'w', count=1, dtype='uint8',
                       nodata=255, **prof) as dst:
        dst.write(code, 1)
    print(f"[阶段4] 掩码图: {mask_path}  (0背景/1新增淹没/2永久水体/255边界外)")
    return prob_path, mask_path


# ============================================================
# 17. Pillow 出图
# ============================================================
def render_png(mask_new, mask_perm, roi, polys_wgs84, grid, stats,
               decomp, thr=THR):
    H, W = grid['height'], grid['width']
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[:, :] = COLOR_BG
    rgb[roi] = COLOR_ROI
    rgb[mask_perm & roi] = COLOR_PERM
    rgb[mask_new] = COLOR_NEW

    img = Image.fromarray(rgb, 'RGB')
    scale = 1.0
    if max(H, W) > PNG_MAX_SIDE:
        scale = PNG_MAX_SIDE / float(max(H, W))
        img = img.resize((max(int(W * scale), 1), max(int(H * scale), 1)),
                         Image.NEAREST)
        print(f"[阶段4] PNG 缩放 {W}x{H} -> {img.size}")

    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    tr = grid['transform']
    n_lines = 0
    for gm in polys_wgs84:
        for ring in _iter_polygon_rings(gm):
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            if len(xs) < 2:
                continue
            try:
                px, py = rio_transform('EPSG:4326', grid['crs'], xs, ys)
            except Exception:
                continue
            pts = []
            for x, y in zip(px, py):
                col, row = ~tr * (x, y)
                pts.append((col * scale, row * scale))
            if len(pts) >= 2:
                draw.line(pts, fill=COLOR_BOUNDARY, width=2)
                n_lines += 1
    print(f"[阶段4] 边界线 {n_lines} 条")

    ratio = stats.get('new_inundation_ratio_of_hengzhou')
    ratio_s = f"{ratio*100:.2f}%" if ratio is not None else "N/A"
    title = (f"Hengzhou City - Newly Inundated Area (Problem 3)\n"
             f"New: {stats['new_inundation_km2']:.2f} km2 | "
             f"{ratio_s} of study area | thr={thr} | "
             f"res={stats['resolution_m'][0]:.0f}m")
    if decomp:
        title += (f"\nNet: {decomp['net_increase_km2']:.2f} km2 | "
                  f"Receded: {decomp['receded_water_km2']:.2f} km2")
        box_h = 82
    else:
        box_h = 58
    draw.rectangle([6, 6, min(img.width - 6, 980), box_h], fill=(0, 0, 0))
    draw.multiline_text((12, 12), title, fill=(255, 255, 255), font=font)

    lx, ly = 12, img.height - 78
    for i, (label, col) in enumerate([("Newly inundated", COLOR_NEW),
                                      ("Permanent water", COLOR_PERM),
                                      ("Outside boundary", COLOR_ROI)]):
        y = ly + i * 22
        draw.rectangle([lx, y, lx + 16, y + 14], fill=col,
                       outline=(200, 200, 200))
        draw.text((lx + 24, y + 1), label, fill=(255, 255, 255), font=font)

    out = os.path.join(OUT_DIR, 'stage4_hengzhou_inundation_map.png')
    img.save(out, format='PNG', optimize=True)
    print(f"[阶段4] 淹没图: {out} ({img.width}x{img.height})")
    return out, scale
# ============================================================
# 18. 硬校验
# ============================================================
def validate_result(grid, area, prob, roi, thr_used, decomp):
    checks = {}

    res = float(area['resolution_m'][0])
    checks['resolution_10m'] = dict(
        value=res, expected='10.0 +/- 0.01', passed=abs(res - 10.0) < 0.01,
        message='分辨率非10m' if abs(res - 10.0) >= 0.01 else 'OK')

    crs_s = str(grid['crs'])
    crs_ok = ('32649' in crs_s) or ('UTM zone 49N' in crs_s) or ('UTM_49N' in crs_s)
    checks['crs_utm49n'] = dict(
        value=crs_s, expected=EXPECT_CRS, passed=bool(crs_ok),
        message='坐标系非 EPSG:32649' if not crs_ok else 'OK')

    roi_km2 = float(area['roi_area_km2'])
    rel = abs(roi_km2 - EXPECT_ROI_KM2) / EXPECT_ROI_KM2
    checks['roi_area_vs_official'] = dict(
        value=roi_km2, expected=f'{EXPECT_ROI_KM2:.0f} km2 +/- 10%',
        rel_dev=rel, passed=rel <= 0.10,
        message=(f'研究区 {roi_km2:.1f} km2 与官方 {EXPECT_ROI_KM2:.0f} '
                 f'偏差 {rel*100:.1f}%' if rel > 0.10 else 'OK'))

    perm_km2 = float(area['permanent_water_km2'])
    checks['permanent_water_sane'] = dict(
        value=perm_km2, expected='> 0', passed=perm_km2 > 0,
        message='永久水体为0，新增面积会显著高估' if perm_km2 <= 0 else 'OK')

    new_km2 = float(area['new_inundation_km2'])
    checks['new_area_positive'] = dict(
        value=new_km2, expected='> 0', passed=new_km2 > 0,
        message=('新增淹没面积为0：模型未识别到任何水体，'
                 '检查 SAR 量纲/阈值/通道输入' if new_km2 <= 0 else 'OK'))

    n_roi = int(roi.sum())
    n_valid = int(np.isfinite(prob).sum())
    cover = (n_valid / n_roi) if n_roi > 0 else 0.0
    pv = prob[np.isfinite(prob)]
    checks['prob_coverage'] = dict(
        value=round(cover, 4), expected='> 0.95', passed=cover > 0.95,
        prob_min=float(np.min(pv)) if pv.size else None,
        prob_max=float(np.max(pv)) if pv.size else None,
        prob_p50=float(np.median(pv)) if pv.size else None,
        message='ROI 内存在未覆盖空洞' if cover <= 0.95 else 'OK')

    ratio = area.get('new_inundation_ratio_of_hengzhou')
    if ratio is not None:
        checks['inundation_ratio_plausible'] = dict(
            value=float(ratio), expected='0.001 ~ 0.30',
            passed=(0.001 <= float(ratio) <= 0.30),
            message=('新增占比超出常见带宽，检查阈值与SAR量纲'
                     if not (0.001 <= float(ratio) <= 0.30) else 'OK'))

    checks['threshold_unchanged'] = dict(
        value=float(thr_used), expected=f'{THR}',
        passed=abs(thr_used - THR) < 1e-9,
        message=(f'阈值已从 {THR} 自动降为 {thr_used}，'
                 f'论文中必须申报该调整及依据'
                 if abs(thr_used - THR) > 1e-9 else 'OK'))

    if decomp is not None:
        checks['decomp_net_consistent'] = dict(
            value=float(decomp['net_increase_km2']),
            expected='= 新增 - 消退',
            passed=abs(float(decomp['net_increase_km2'])
                       - (float(decomp['new_inundation_km2'])
                          - float(decomp['receded_water_km2']))) < 1e-6,
            message='净增面积与新增-消退还差不为0')
        checks['decomp_pre_water_sane'] = dict(
            value=float(decomp['pre_water_fraction_of_roi']),
            expected=f'< {PRE_WATER_FRAC_WARN}',
            passed=float(decomp['pre_water_fraction_of_roi'])
            <= PRE_WATER_FRAC_WARN,
            message=(decomp.get('warning') or 'OK'))

    hard_keys = ['resolution_10m', 'crs_utm49n', 'roi_area_vs_official',
                 'permanent_water_sane', 'new_area_positive']
    all_passed = all(checks[k]['passed'] for k in hard_keys)

    print("=" * 70)
    print("阶段4 结果校验")
    print("=" * 70)
    for k, v in checks.items():
        print(f"  [{'PASS' if v['passed'] else 'FAIL'}] "
              f"{'(硬)' if k in hard_keys else '(软)'} {k}: {v['value']}")
        if not v['passed']:
            print(f"         -> {v['message']}")
    print(f"  硬校验结论: {'全部通过' if all_passed else '未通过'}")
    print("=" * 70)

    return dict(all_passed=bool(all_passed), hard_keys=hard_keys,
                checks=checks)


# ============================================================
# 19. 主流程
# ============================================================
def read_stage2_postproc():
    if not os.path.exists(STAGE2_JSON):
        return None, None
    try:
        with open(STAGE2_JSON, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return d.get('best_postproc'), d.get('best_group')
    except Exception:
        return None, None


def main():
    global SAR_PATH

    print("=" * 78)
    print("阶段4：横州市大图推理 + 三策略对比 + 面积分解 + 强度分级")
    print("=" * 78)
    print(f"阈值={THR}（兜底{THR_FALLBACK}/{THR_LAST_RESORT}）| "
          f"patch={PATCH_SIZE} stride={PATCH_STRIDE}")
    print(f"光学对齐={OPTICAL_ALIGN_MODE} | SAR分位对齐={SAR_QUANTILE_MATCH} | "
          f"河网膨胀={RIVER_BUFFER_PX}px | 像素上限={MAX_WORK_PIXELS:,}")
    print(f"面积分解: POST={DECOMP_POST_SOURCE} | NDWI阈值={PRE_NDWI_THR} | "
          f"强度分级={WRITE_DISASTER_LEVEL_TIF}")
    t0 = datetime.now()

    # ---- 全局固定种子（规则4） ----
    set_global_seed(GLOBAL_SEED)

    # ---- 输入解析 ----
    SAR_PATH = resolve_path(SAR_CANDIDATES, "SAR 输入")

    best_pp, best_group = read_stage2_postproc()
    if best_pp and best_pp.get('THR') is not None:
        print(f"[阶段4] 阶段2最优组({best_group}): THR={best_pp['THR']}")
        if abs(float(best_pp['THR']) - THR) > 1e-6:
            print(f"[阶段4][警告] 本阶段阈值 {THR} != 阶段2优选 "
                  f"{best_pp['THR']}，跨域分布会偏移")

    order_check = check_optical_channel_order() if RUN_CHANNEL_ORDER_CHECK else None

    # ---- 网格 / 边界 / 永久水体 ----
    grid = setup_ref_grid(S2_B02, READ_WINDOW)
    polys = load_geojson_polygons(GEOJSON_PATH)
    roi = build_roi(polys, grid)

    perm_all = build_perm_water(grid)
    perm = perm_all & roi
    print(f"[阶段4] 永久水体(限制在边界内): {int(perm.sum()):,} 像素")

    # ---- 阶段1 参数 ----
    stats = load_stage1_stats()
    train_q = load_train_rgb_quantiles()
    sar_tq = load_training_sar_quantiles(stats)

    # ---- 8 通道 ----
    cube, sar_info, align_mode = build_8ch(grid, stats, train_q, sar_tq, roi)
    cube[:, ~roi] = 0.0
    print("[阶段4] 边界外通道置0")

    npz = os.path.join(OUT_DIR, 'hengzhou_8ch_input.npz')
    np.savez_compressed(
        npz,
        cube=cube.astype(np.float32),
        roi=roi,
        transform=np.array(grid['transform'])[:6].astype(np.float64),
        crs=np.array(grid['crs_str']),
        channel_names=np.array(CHANNEL_NAMES, dtype='U16'),
    )
    print(f"[阶段4] 8通道输入: {npz} ({os.path.getsize(npz)/1e6:.1f} MB) "
          f"形状{cube.shape}")
    print(f"        各通道均值 {np.round(cube.mean(axis=(1, 2)), 3).tolist()}")

    # ---- 推理 ----
    model, device, torch = load_model(in_ch=cube.shape[0])
    prob = infer_probability(cube, roi, model, device, torch, tag='[全图]')
    del model, cube
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---- 概率诊断 ----
    pdiag = report_probability_distribution(prob, roi, THR, tag='[全图]')

    # ---- 阈值决策 ----
    candidates = [THR]
    if AUTO_RELAX_THR:
        for tt in (THR_FALLBACK, THR_LAST_RESORT):
            if tt < THR - 1e-9:
                candidates.append(tt)

    attempts = []
    new_in, water, thr_used = None, None, THR
    for tt in candidates:
        ni, wa = finalize_mask(prob, roi, perm, tt, tag='[全图]')
        attempts.append(dict(threshold=float(tt), new_pixels=int(ni.sum())))
        new_in, water, thr_used = ni, wa, tt
        if ni.sum() > 0:
            break

    if thr_used != THR:
        print(f"[阶段4][严重警告] 阈值由 {THR} 自动降为 {thr_used} "
              f"以保证输出非空。论文必须申报该调整及其依据。")
    if int(new_in.sum()) == 0:
        print("[阶段4][严重警告] 所有候选阈值下新增淹没面积均为 0，"
              "请检查 SAR 量纲、通道顺序、模型权重")

    # ---- 基础面积 ----
    area = compute_area_stats(new_in, water, perm, roi, grid)

    # ---- 面积分解（新增 / 消退 / 净增） ----
    decomp = compute_area_decomposition(grid, roi, water, new_in, tag='[全图]')

    try:
        df_dec = pd.DataFrame([
            {'item': k, 'value': v}
            for k, v in decomp.items()
            if not isinstance(v, (dict, list))
        ])
        dec_csv = os.path.join(OUT_DIR, 'stage4_area_decomposition.csv')
        df_dec.to_csv(dec_csv, index=False, encoding='utf-8-sig')
        print(f"[阶段4] 面积分解表: {dec_csv}")
    except Exception as e:
        print(f"[阶段4][警告] 面积分解 CSV 写入失败: {e}")

    # ---- 强度分级栅格（解锁阶段5） ----
    level_info = None
    if WRITE_DISASTER_LEVEL_TIF:
        try:
            level_info = write_disaster_level_tif(new_in, roi, grid)
        except Exception as e:
            print(f"[阶段4][警告] 强度分级栅格生成失败: {e}")

    # ---- 保存栅格 ----
    prob_tif, mask_tif = save_geotiffs(prob, new_in, perm, roi, grid)

    # ---- 出图 ----
    png, png_scale = render_png(new_in, perm, roi, polys, grid, area,
                                decomp, thr_used)

    # ---- 硬校验 ----
    validation = validate_result(grid, area, prob, roi, thr_used, decomp)

    # ---- 释放 prob，为对比实验腾内存 ----
    del prob
    gc.collect()

    # ---- 三策略对比（用 new_in 定位淹没最密集子区） ----
    strat_rows, strat_meta = None, dict(skipped=True, reason='disabled')
    if RUN_STRATEGY_COMPARISON:
        try:
            strat_rows, strat_meta = run_strategy_comparison(
                grid, roi, perm, stats, train_q, sar_tq, new_in, thr_used)
        except Exception as e:
            print(f"[阶段4][严重警告] 三策略对比失败: {e}")
            strat_meta = dict(skipped=True, reason=f'exception: {e}')

    # ---- 组装 JSON ----
    s1 = strat_rows[0] if strat_rows else None
    s2 = strat_rows[1] if strat_rows else None
    s3 = strat_rows[2] if strat_rows else None

    result = dict(
        stage=4,
        task='Problem 3 - Hengzhou City newly inundated area identification',
        timestamp=t0.strftime('%Y-%m-%d %H:%M:%S'),
        elapsed_min=round((datetime.now() - t0).total_seconds() / 60.0, 2),
        global_seed=int(GLOBAL_SEED),

        dependency_policy=dict(
            forbidden=['fiona', 'shapely', 'geopandas', 'matplotlib'],
            boundary_mask='json + rasterio.warp.transform_geom + '
                          'rasterio.features.geometry_mask',
            permanent_water='pyshp(shapefile) + rasterio.warp.transform + '
                            'rasterio.features.rasterize + '
                            'scipy.ndimage.binary_dilation',
            plotting='Pillow (ImageDraw)',
            buffer_impl=f'binary_dilation {RIVER_BUFFER_PX}px '
                        f'({"square" if RIVER_BUFFER_SQUARE else "diamond"}) '
                        f'≈ {RIVER_BUFFER_PX*grid["res"][0]:.0f}m，'
                        f'替代 shapely.buffer',
        ),

        grid_info=dict(
            source='S2_B02.tif (preprocessed)',
            crs=grid['crs_str'],
            height=int(grid['height']), width=int(grid['width']),
            total_pixels=int(grid['height'] * grid['width']),
            transform=[float(v) for v in list(grid['transform'])[:6]],
            resolution_m=[float(grid['res'][0]), float(grid['res'][1])],
            pixel_area_m2=float(area['pixel_area_m2']),
            read_window=READ_WINDOW,
            max_work_pixels=int(MAX_WORK_PIXELS),
            cube_memory_gb=float(grid['height'] * grid['width'] * 8 * 4 / 1e9),
            multi_image_note='本阶段为单幅大图推理，不存在'
                             'image_id 多图分目录需求（规则5 不适用）',
        ),

        inputs=dict(
            s2_b02=os.path.basename(S2_B02),
            s2_b03=os.path.basename(S2_B03),
            s2_b04=os.path.basename(S2_B04),
            sar=os.path.basename(SAR_PATH),
            boundary=os.path.basename(GEOJSON_PATH),
            river=os.path.basename(RIVER_SHP),
            model=os.path.basename(CKPT_PATH),
            stage1_stats=os.path.basename(STATS_PATH),
            stage1_quantiles=(os.path.basename(RGB_DIST_PATH)
                              if os.path.exists(RGB_DIST_PATH) else None),
        ),

        stage1_reuse=dict(
            mode='artifact_reuse',
            note='本阶段未 import stage1_dataset.py：整图推理不需要 patch '
                 'Dataset 类，仅复用其落盘的标准化统计量与分位数目录，'
                 '口径一致性由这两个 npy 文件保证（规则6 的等价实现）',
            stats_file=os.path.basename(STATS_PATH),
            quantiles_file=os.path.basename(RGB_DIST_PATH),
        ),

        optical=dict(
            training_encoding='8-bit stretched (uint8, 4 bands, p50≈49-73)',
            hengzhou_encoding='Sentinel-2 DN/10000',
            auto_reflectance_detect=bool(S2_AUTO_DETECT_REFLECTANCE),
            align_mode=align_mode,
            align_note=('percentile: p1/p99 映射到阶段1训练分位数'
                        if align_mode == 'percentile'
                        else 'scale_only: 仅线性量纲映射，未对齐分布'),
            band_order_assumption='B04=Red, B03=Green, B02=Blue',
            channel_order_check=order_check,
            ndwi_formula='(Green - Red) / (Green + Red)',
            gli_formula='(2*Green - Red - Blue) / (2*Green + Red + Blue)',
            mndwi_formula='(Green - Blue) / (Green + Blue)',
            indices_scale='[0,1] 对齐尺度（阶段1同口径）',
            known_bias=('训练集为 8-bit 拉伸产品，横州为线性反射率；'
                        'p1/p99 分位对齐只能对齐首尾，中间段形状差异'
                        '无法完全消除，存在残余系统性偏差'),
        ),

        sar=dict(
            source='Sentinel-1 IW GRD VV 单极化（10m/EPSG:32649），'
                   '用于跨传感器泛化验证',
            dn_to_db='auto: p99>100 走20log10(幅度), 否则10log10(功率)',
            db_mode=sar_info['db_mode'],
            db_clip_min=float(SAR_DB_MIN),
            zero_as_nodata=bool(SAR_ZERO_AS_NODATA),
            denoise_mode=sar_info['denoise_mode'],
            denoise_note='去噪在原始dB上执行（BM3D_SIGMA按raw dB标定），'
                         '之后再做分位对齐',
            bm3d_sigma=float(BM3D_SIGMA),
            gauss_sigma=float(GAUSS_FALLBACK_SIGMA),
            texture_window=int(SAR_TEXTURE_WIN),
            raw_p1_p50_p99=sar_info['raw_p1_p50_p99'],
            valid_coverage=sar_info['valid_coverage'],
            quantile_match=sar_info['quantile_match'],
            fill_value_db=sar_info['fill_value_db'],
            amplitude_note=('S1 GRD 未施加 calibration LUT，所得 dB 为相对量；'
                            '绝对定标由后续分位对齐补偿'),
            known_bias=sar_info['known_bias'],
        ),

        permanent_water=dict(
            source=os.path.basename(RIVER_SHP),
            reader='pyshp',
            src_crs=(RIVER_SRC_CRS if RIVER_SRC_CRS
                     else 'auto(.prj 优先，否则 bbox 启发式)'),
            buffer_px=int(RIVER_BUFFER_PX),
            buffer_m=float(RIVER_BUFFER_PX * grid['res'][0]),
            buffer_impl='scipy.ndimage.binary_dilation',
            line_pixels=int(perm_all.sum()),
            roi_pixels=int(perm.sum()),
            caveat='河网为线状要素，缓冲成面为工程假设，'
                   '非真实水体面数据，需在论文标注',
        ),

        inference=dict(
            patch=int(PATCH_SIZE), stride=int(PATCH_STRIDE),
            blend='gaussian weighted average, sigma_ratio=%.2f'
                  % BLEND_SIGMA_RATIO,
            batch=int(INFER_BATCH),
            threshold_requested=float(THR),
            threshold_used=float(thr_used),
            threshold_candidates=[float(t) for t in candidates],
            threshold_attempts=attempts,
            auto_relax=bool(AUTO_RELAX_THR),
            probability_distribution=pdiag,
            stage2_best_threshold=(float(best_pp['THR'])
                                   if best_pp and best_pp.get('THR') is not None
                                   else None),
            stage2_best_group=best_group,
        ),

        postprocess=dict(
            morph_open=bool(MORPH_OPEN), min_cc_px=int(MIN_CC_PX),
            deduct_permanent_water=True,
        ),

        area_stats=area,
        area_decomposition=decomp,
        disaster_level=level_info,
        strategy_comparison=(strat_rows if strat_rows else []),
        strategy_comparison_meta=strat_meta,
        validation=validation,

        outputs=dict(npz_8ch=npz, prob_tif=prob_tif, mask_tif=mask_tif,
                     level_tif=(level_info['path'] if level_info else None),
                     png=png, png_scale=float(png_scale),
                     method_comparison_csv=os.path.join(
                         OUT_DIR, 'stage4_method_comparison.csv'),
                     area_decomposition_csv=os.path.join(
                         OUT_DIR, 'stage4_area_decomposition.csv'),
                     mask_legend='0=background, 1=newly inundated, '
                                 '2=permanent water, 255=outside boundary',
                     channel_names=CHANNEL_NAMES),

        disagreements_with_plan=[
            '三策略对比置于主推理之后：需用主推理结果定位淹没最密集子区，'
            '否则左上角可能无淹没，三策略全为 0，对比表失效',
            '面积分解的"灾后水体"默认用 water（含永久水体）而非 new_in，'
            '避免未被判为洪水的河道被误算成"消退"；可由 '
            'DECOMP_POST_SOURCE 切回 new_in',
            '灾前水体用可见光 NDWI=(G-R)/(G+R) 且阈值 0：该指数对植被'
            '同样为正，可能把植被误判为水体；已加占比诊断与告警',
            '三策略对比无真值，无法套用"新增面积相对误差>IoU/Dice>假阴性率"'
            '优先级，改用代理指标排序，已在 strategy_comparison_meta 申报',
            '伪标签微调用策略2自身输出作标签，存在自确认风险，无独立验证集',
            '本阶段未 import stage1_dataset.py，改为复用其落盘统计量',
            'SAR 源为 Sentinel-1（跨传感器），与训练集 SAR 非同源',
            '训练集 SAR 分位点强制使用 C 波段经验值 mean=-12/std=5',
            '河网缓冲用 binary_dilation 近似 shapely.buffer，'
            '方形膨胀对角距离约 70m，属近似',
        ],

        notes=[
            '面积基于格网 transform 计算，已为 EPSG:32649',
            '永久水体由河道中心线膨胀近似，缓冲参数为假设值',
            '所有图表文字为英文，绘图未使用 matplotlib',
            'S1 GRD 未标定，db_mode 记录的转换方式仅决定dB域形状，'
            '绝对偏移由分位对齐消除',
            'area_decomposition.new_inundation_km2（灾前水体口径）与 '
            'area_stats.new_inundation_km2（永久水体口径）回答不同问题',
            'stage4_disaster_level.tif 由新增淹没占比面积加权生成，'
            '供阶段5 直接读取',
            '本次运行包含随机种子固定、三策略对比、面积分解、强度分级，'
            '可一键复现全部结果',
        ],
    )

    result_json = _sanitize(result)

    p_assume = os.path.join(OUT_DIR, 'stage4_assumptions.json')
    with open(p_assume, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"[阶段4] 阶段假设(规则8): {p_assume}")

    p_area = os.path.join(OUT_DIR, 'stage4_area_stats.json')
    with open(p_area, 'w', encoding='utf-8') as f:
        json.dump(result_json, f, ensure_ascii=False, indent=2)
    print(f"[阶段4] 面积统计(兼容别名): {p_area}")

    del new_in, water, perm, perm_all, roi
    gc.collect()

    # ---- 终端汇总 ----
    print("\n" + "=" * 78)
    print("阶段4完成")
    print("=" * 78)
    print(f"新增淹没面积 : {area['new_inundation_km2']:.4f} km2")
    print(f"研究区总面积 : {area['roi_area_km2']:.4f} km2 "
          f"(横州官方约 {EXPECT_ROI_KM2:.0f} km2)")
    if area['new_inundation_ratio_of_hengzhou'] is not None:
        print(f"新增占比     : "
              f"{area['new_inundation_ratio_of_hengzhou']*100:.4f}%")
    print(f"永久水体面积 : {area['permanent_water_km2']:.4f} km2")

    print("\n--- 面积分解结果 ---")
    print(f"灾前水体面积： {decomp['pre_water_km2']:.2f} km²")
    print(f"灾后水体面积： {decomp['post_water_km2']:.2f} km²")
    print(f"新增淹没面积： {decomp['new_inundation_km2']:.2f} km²")
    print(f"消退水体面积： {decomp['receded_water_km2']:.2f} km²")
    print(f"净增淹没面积： {decomp['net_increase_km2']:.2f} km²")
    print("--------------------")

    if level_info:
        cc = level_info['cell_counts']
        print(f"强度分级     : 1级={cc[1]:,} 2级={cc[2]:,} "
              f"3级={cc[3]:,} 4级={cc[4]:,} 单元")

    if strat_rows:
        print("\n--- 三策略对比 ---")
        print(f"{'策略':<12}{'新增淹没(km2)':>16}{'高置信占比':>14}"
              f"{'SAR通道std':>14}")
        for s in strat_rows:
            print(f"{s['method_cn']:<12}{s['new_inundation_km2']:>16.4f}"
                  f"{s['high_conf_ratio']*100:>13.2f}%"
                  f"{s['sar_ch_std']:>14.4f}")
        print(f"推荐方案     : {strat_meta.get('recommended', 'N/A')}")
        print("--------------------")

    print(f"\nSAR 转换方式 : {sar_info['db_mode']}")
    print(f"SAR 有效率   : ROI内 "
          f"{sar_info['valid_coverage']['roi']*100:.2f}%")
    print(f"实际阈值     : {thr_used}"
          + (f"  (原设定 {THR}，已降级)" if abs(thr_used - THR) > 1e-9 else ""))
    print(f"分辨率/CRS   : {area['resolution_m'][0]:.1f} m / {grid['crs_str']}")
    print(f"全局种子     : {GLOBAL_SEED}")
    print(f"耗时         : {result['elapsed_min']:.1f} min")
    print("=" * 78)

    if not validation['all_passed']:
        print("[阶段4][严重警告] 硬校验未全部通过，面积结果不可直接引用！")
        for k in validation['hard_keys']:
            v = validation['checks'][k]
            if not v['passed']:
                print(f"   x {k}: {v['value']} -> {v['message']}")
    else:
        print("[阶段4] 硬校验全部通过，结果可用于阶段5")
    print("=" * 78)


if __name__ == '__main__':
    main()
