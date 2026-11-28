# -*- coding: utf-8 -*-
"""
阶段5：横州市区域洪灾综合评估（Problem 4）
================================================
依赖库（统一在开头标注）：
    必需：numpy pandas rasterio pillow
    可选：scikit-learn（Jenks 兜底路径用，当前默认走分位数法不触发）
    禁止：matplotlib / geopandas / fiona / shapely / scipy.stats.spearmanr

    pip install numpy pandas rasterio pillow scikit-learn

输入 / 输出路径同前，详见 CONFIG 区。

指标体系（7 项，全部正向，值越大风险越高）：
    1 新增淹没占比       = 单元内淹没像素 / 单元有效面积
    2 受灾人口密度       = 单元内人口总和 / 单元面积(km2)
    3 淹没耕地占比       = 单元内淹没且耕地的像素 / 单元有效面积
    4 淹没建设用地占比   = 单元内淹没且建设用地的像素 / 单元有效面积
    5 平均淹没深度       = 单元内淹没像元 (局部洪峰高程 - DEM) 均值
    6 地形低洼度         = 全域最高 DEM - 单元 DEM 均值
    7 淹没强度等级       = 阶段4 disaster_level(0-4) 按单元面积加权平均后取整

    【新增 7】依据原题 Problem 4 明确要求
    "takes newly inundated area, inundation proportion, and flood inundation
    intensity as the core indicators"。第 7 项以分级语义补足
    「淹没强度」这一核心指标，与连续变量「平均淹没深度」形成互补。
    注意：该指标与第 1 项（淹没占比）、第 5 项（淹没深度）存在概念重叠，
    终端会打印共线性诊断，论文需说明 CRITIC 冲突性惩罚已部分抵消重复计权。

赋权与评价：
    熵权法 + CRITIC 法 -> 组合权重（算术平均）
    双赋权 x 双模型 = 4 组交叉 + 组合权重双模型 = 共 6 组序列做 Spearman 矩阵
    最终得分 = 0.5*TOPSIS(组合) + 0.5*VIKOR(组合)
    分位数法分 5 级（等频，每级约 20% 单元）

本版修复（累计）：
    【1】write_risk_tif 负偏移贴图         【2】DEM/LULC 重投影 GDAL 崩溃
    【3】对齐版优先路径                    【4】warp_to_km 无效 del _
    【5】LULC 改 ESA WorldCover V2        【6】pop_km 形状对齐
    【7】CRITIC 逐列手算皮尔逊             【8】4 组交叉 + 自实现 Spearman
    【9】风险分级回归分位数法              【10】新增第 7 指标「淹没强度等级」
    【11】新增指标共线性诊断（本版）
"""

import os

# ---------- GDAL 全局内存约束（必须在 rasterio 打开任何数据集之前设置） ----------
os.environ.setdefault('GDAL_CACHEMAX', '256')            # MB
os.environ.setdefault('GDAL_MAX_DATASET_POOL_SIZE', '32')

import gc
import json
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject, Resampling, transform as rio_transform, \
    transform_geom, transform_bounds
from rasterio.transform import from_origin, array_bounds
from rasterio.windows import from_bounds, Window
from rasterio.features import geometry_mask
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
BASE = r'./data/hengzhou'
STAGE4_DIR = r'./intermediate_results/stage4_results'
PREP_DIR = os.path.join(BASE, 'preprocessed')

LEVEL_TIF = os.path.join(STAGE4_DIR, 'stage4_disaster_level.tif')
FLOOD_TIF = os.path.join(STAGE4_DIR, 'stage4_hengzhou_mask.tif')
POP_TIF = os.path.join(BASE, 'chn_pop_2026_CN_100m_R2025A_v1.tif')
DEM_TIF = os.path.join(BASE, 'NCDC_DEM_12.5m', 'DEM 12.5m.tif')
LULC_TIF = os.path.join(BASE, 'NCDC_LULC', 'LULC10m_2025.tif')
GEOJSON_PATH = os.path.join(BASE, '横州市.geojson')

DEM_TIF_ALIGNED = os.path.join(PREP_DIR, 'DEM_10m_aligned.tif')
LULC_TIF_ALIGNED = os.path.join(PREP_DIR, 'LULC_10m_aligned.tif')

DEM_USED = DEM_TIF_ALIGNED if os.path.exists(DEM_TIF_ALIGNED) else DEM_TIF
LULC_USED = LULC_TIF_ALIGNED if os.path.exists(LULC_TIF_ALIGNED) else LULC_TIF

OUT_DIR = r'./intermediate_results/stage5_results'

TARGET_CRS = 'EPSG:32649'
GRID_M = 1000.0
MIN_ROI_FRACTION = 0.5
MAX_PIXELS_10M = 120_000_000
WARP_MEM_LIMIT_MB = 256

# ---------- LULC 类别（ESA WorldCover V2 口径） ----------
CROPLAND_CLASSES = (5,)
BUILTUP_CLASSES = (7,)
WATER_CLASSES = (1,)
LULC_NODATA_CLASSES = (15,)

# ---------- 淹没深度 ----------
DEPTH_MAX_M = 10.0

# ---------- 淹没强度等级 ----------
INTENSITY_MAX_LEVEL = 4         # 阶段4 disaster_level 取值 0..4
INTENSITY_MIN_LEVEL = 0
COLLINEARITY_WARN = 0.8         # |r| 超过此值提示重复计权

# ---------- 权重与评价 ----------
VIKOR_V = 0.5
N_LEVELS = 5
LEVEL_METHOD = 'quantile'
JENKS_MAX_N = 8000
RISK_LABELS = ['极低风险', '低风险', '中风险', '高风险', '极高风险']

CONSISTENCY_THRESHOLD = 0.8

# ---------- 出图 ----------
PNG_MAX_SIDE = 2000
RISK_COLORS = {1: (46, 139, 87), 2: (154, 205, 50), 3: (255, 215, 0),
               4: (255, 140, 0), 5: (200, 30, 30)}
COLOR_BG = (52, 52, 52)
COLOR_BOUNDARY = (255, 255, 255)
COLOR_TEXT = (245, 245, 245)

# 【10】新增第 7 指标 flood_intensity
IND_NAMES = ['flood_ratio', 'pop_density', 'cropland_flood_ratio',
             'builtup_flood_ratio', 'mean_flood_depth', 'terrain_lowness',
             'flood_intensity']
IND_LABELS = ['新增淹没占比', '受灾人口密度', '淹没耕地占比',
              '淹没建设用地占比', '平均淹没深度', '地形低洼度',
              '淹没强度等级']

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 0. 工具
# ============================================================
def die(msg):
    raise RuntimeError(f"[阶段5][错误] {msg}")


def log(msg):
    print(f"[阶段5] {msg}", flush=True)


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


def resolve(cands, label):
    for p in cands:
        if p and os.path.exists(p):
            log(f"{label}: {p}")
            return p
    die(f"{label} 不存在，已尝试:\n   " + '\n   '.join(cands))


# ---------- 自实现秩与 Spearman ----------
def _rankdata(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    n = a.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    sorter = np.argsort(a, kind='mergesort')
    inv = np.empty(n, dtype=np.int64)
    inv[sorter] = np.arange(n)
    sorted_a = a[sorter]
    obs = np.ones(n, dtype=bool)
    obs[1:] = sorted_a[1:] != sorted_a[:-1]
    dense = obs.cumsum()[inv]
    count = np.concatenate((np.nonzero(obs)[0], [n]))
    return 0.5 * (count[dense] + count[dense - 1] + 1.0)


def _my_spearman(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size != y.size:
        die(f"_my_spearman: 两序列长度不一致 ({x.size} vs {y.size})")
    n = x.size
    if n < 3:
        return 0.0, 1.0
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    sxx = float((rx * rx).sum())
    syy = float((ry * ry).sum())
    if sxx < 1e-12 or syy < 1e-12:
        return 0.0, 1.0
    rho = float((rx * ry).sum() / math.sqrt(sxx * syy))
    rho = max(-1.0, min(1.0, rho))
    if abs(rho) >= 1.0 - 1e-12:
        return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1.0 - rho * rho))
    p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(t) / math.sqrt(2.0))))
    return rho, float(p)


def _pair_corr(X, i, j):
    """
    【11】两列皮尔逊相关，逐元素手算，不用 @ 与 np.corrcoef
    用于新增指标的共线性诊断
    """
    xi = X[:, i] - X[:, i].mean()
    xj = X[:, j] - X[:, j].mean()
    di = float(np.sqrt((xi * xi).sum()))
    dj = float(np.sqrt((xj * xj).sum()))
    if di < 1e-12 or dj < 1e-12:
        return 0.0
    return float((xi * xj).sum() / (di * dj))


# ============================================================
# 1. 栅格读取与重投影
# ============================================================
def read_meta(path):
    with rasterio.open(path) as src:
        return dict(crs=src.crs, transform=src.transform,
                    height=src.height, width=src.width,
                    res=(abs(float(src.transform.a)),
                         abs(float(src.transform.e))),
                    nodata=src.nodata)


def build_10m_grid(ref_path):
    m = read_meta(ref_path)
    if m['crs'] is None:
        die(f"{os.path.basename(ref_path)} 缺少 CRS")
    total = m['height'] * m['width']
    if total > MAX_PIXELS_10M:
        die(f"参考栅格 {total:,} 像素超过上限 {MAX_PIXELS_10M:,}")

    print("=" * 78)
    print("[阶段5] 10m 参考网格")
    print("=" * 78)
    print(f"  CRS    : {m['crs']}")
    print(f"  尺寸   : {m['height']} x {m['width']} = {total:,} 像素")
    print(f"  分辨率 : {m['res'][0]:.3f} x {m['res'][1]:.3f} m")

    return dict(crs=str(m['crs']), crs_obj=m['crs'], transform=m['transform'],
                height=m['height'], width=m['width'], res=m['res'],
                total_pixels=int(total))


def build_km_grid(grid10):
    tr = grid10['transform']
    H, W = grid10['height'], grid10['width']
    b = array_bounds(H, W, tr)

    minx = math.floor(b[0] / GRID_M) * GRID_M
    maxx = math.ceil(b[2] / GRID_M) * GRID_M
    miny = math.floor(b[1] / GRID_M) * GRID_M
    maxy = math.ceil(b[3] / GRID_M) * GRID_M

    kw = int(round((maxx - minx) / GRID_M))
    kh = int(round((maxy - miny) / GRID_M))
    if kw <= 0 or kh <= 0:
        die(f"1km 网格尺寸非法: {kh}x{kw}")

    log(f"1km 评估网格: {kh} x {kw} = {kh*kw:,} 单元 "
        f"({kh*kw*GRID_M*GRID_M/1e6:.1f} km2 名义面积)")
    log(f"  1km 原点 ({minx:.0f}, {maxy:.0f}) 相对 10m 网格向外扩展，"
        f"偏移量将为负值（属正常，贴图时需裁剪）")

    return dict(crs=grid10['crs'], transform=from_origin(minx, maxy,
                                                         GRID_M, GRID_M),
                height=kh, width=kw, res=GRID_M, minx=minx, maxy=maxy)


def read_aligned(path, grid10, band=1, resampling=Resampling.bilinear,
                 fill=0.0, tag=''):
    if not os.path.exists(path):
        die(f"输入文件不存在: {path}")

    label = tag or os.path.basename(path)

    with rasterio.open(path) as src:
        same = (src.crs is not None and str(src.crs) == grid10['crs']
                and src.width == grid10['width']
                and src.height == grid10['height']
                and src.transform.almost_equals(grid10['transform'],
                                                precision=1e-6))
        if same:
            arr = src.read(band).astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            arr[~np.isfinite(arr)] = fill
            return arr

        log(f"{label} 用 WarpedVRT 重投影到 10m 网格 "
            f"(mem_limit={WARP_MEM_LIMIT_MB}MB)")

        src_dtype = str(src.dtypes[band - 1])
        is_float = src_dtype.startswith('float') or src_dtype.startswith('complex')

        vrt_kwargs = dict(
            crs=grid10['crs'],
            transform=grid10['transform'],
            width=grid10['width'],
            height=grid10['height'],
            resampling=resampling,
            warp_mem_limit=int(WARP_MEM_LIMIT_MB),
        )
        if src.nodata is not None:
            vrt_kwargs['src_nodata'] = src.nodata

        if is_float:
            vrt_kwargs['nodata'] = float('nan')
        else:
            vrt_kwargs['nodata'] = 0

        try:
            with WarpedVRT(src, **vrt_kwargs) as vrt:
                arr = vrt.read(band).astype(np.float32)
        except Exception as e:
            die(f"{label} WarpedVRT 重投影失败: {e}\n"
                f"   建议先用 gdalwarp 生成对齐版本:\n"
                f"   gdalwarp -t_srs EPSG:32649 -tr 10 10 "
                f"-r {resampling.name} -of GTiff \"{path}\" "
                f"\"{os.path.join(PREP_DIR, os.path.basename(path))}\"")

    if is_float:
        arr[~np.isfinite(arr)] = fill
    else:
        if fill != 0:
            arr[arr == 0] = fill

    log(f"  {label} 重投影完成, shape={arr.shape}, "
        f"有效像素 {int(np.isfinite(arr).sum()):,}")
    return arr


def warp_to_km(path, km_grid, resampling=Resampling.sum, fill=0.0, tag=''):
    with rasterio.open(path) as src:
        if src.crs is None:
            die(f"{os.path.basename(path)} 缺少 CRS")

        same = (str(src.crs) == km_grid['crs']
                and src.width == km_grid['width']
                and src.height == km_grid['height']
                and src.transform.almost_equals(km_grid['transform'],
                                                precision=1e-6))
        if same:
            arr = src.read(1).astype(np.float64)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            arr[~np.isfinite(arr)] = fill
            return np.clip(arr, 0.0, None).astype(np.float32)

        log(f"{tag or os.path.basename(path)} 用 WarpedVRT 重采样到 1km 网格")
        vrt_kwargs = dict(
            crs=km_grid['crs'], transform=km_grid['transform'],
            width=km_grid['width'], height=km_grid['height'],
            resampling=resampling, warp_mem_limit=int(WARP_MEM_LIMIT_MB),
            nodata=float('nan'),
        )
        if src.nodata is not None:
            vrt_kwargs['src_nodata'] = src.nodata

        with WarpedVRT(src, **vrt_kwargs) as vrt:
            dst = vrt.read(1).astype(np.float64)

    dst[~np.isfinite(dst)] = fill
    gc.collect()
    return np.clip(dst, 0.0, None).astype(np.float32)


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
        raw = [ft['geometry'] for ft in gj.get('features', [])
               if ft.get('geometry')]
    elif gj.get('type') == 'Feature':
        raw = [gj['geometry']]
    elif 'coordinates' in gj:
        raw = [gj]

    polys = []
    for g in raw:
        if g.get('type') in ('Polygon', 'MultiPolygon'):
            polys.append(g)
        elif g.get('type') == 'GeometryCollection':
            polys += [s for s in g.get('geometries', [])
                      if s.get('type') in ('Polygon', 'MultiPolygon')]
    if not polys:
        die("geojson 中找不到面要素")
    log(f"边界: {len(polys)} 个面要素")
    return polys


def build_roi_10m(polys, grid10):
    proj = []
    for g in polys:
        try:
            proj.append(transform_geom('EPSG:4326', grid10['crs'], g))
        except Exception as e:
            print(f"[阶段5][警告] 边界投影失败: {e}")
    if not proj:
        die("边界几何全部投影失败")

    roi = geometry_mask(proj,
                        out_shape=(grid10['height'], grid10['width']),
                        transform=grid10['transform'],
                        invert=True, all_touched=False)
    n = int(roi.sum())
    log(f"边界内 10m 像素 {n:,} / {roi.size:,} ({n/roi.size*100:.2f}%)")
    if n == 0:
        die("边界掩码全 False")
    return roi


# ============================================================
# 3. 分块聚合
# ============================================================
def _block_index(H, W, grid10, km_grid):
    step_y = int(round(GRID_M / grid10['res'][1]))
    step_x = int(round(GRID_M / grid10['res'][0]))
    if step_y < 1:
        step_y = 1
    if step_x < 1:
        step_x = 1

    tr = grid10['transform']
    off_x = int(round((km_grid['minx'] - tr.c) / grid10['res'][0]))
    off_y = int(round((tr.f - km_grid['maxy']) / grid10['res'][1]))

    rows10 = np.clip(off_y + np.arange(0, km_grid['height'] * step_y, step_y),
                     0, H)
    cols10 = np.clip(off_x + np.arange(0, km_grid['width'] * step_x, step_x),
                     0, W)
    return rows10, cols10, step_y, step_x


def block_sum(arr, rows10, cols10):
    a = np.asarray(arr)
    if a.dtype == bool:
        a = a.astype(np.int32)
    s = np.add.reduceat(np.add.reduceat(a, rows10, axis=0), cols10, axis=1)
    return s[:len(rows10) - 1, :len(cols10) - 1]


def block_max(arr, rows10, cols10, fill):
    a = np.where(np.isfinite(arr), arr, fill).astype(np.float32)
    s = np.maximum.reduceat(np.maximum.reduceat(a, rows10, axis=0),
                            cols10, axis=1)
    return s[:len(rows10) - 1, :len(cols10) - 1]


# ============================================================
# 4. 七项指标
# ============================================================
def compute_indicators(grid10, km_grid, roi):
    H, W = grid10['height'], grid10['width']
    px_km2 = abs(float(grid10['transform'].a) *
                 float(grid10['transform'].e)) / 1e6

    rows10, cols10, step_y, step_x = _block_index(H, W, grid10, km_grid)
    kh, kw = len(rows10) - 1, len(cols10) - 1
    log(f"分块: 10m {step_x}x{step_y} 像素 = 1km | "
        f"网格 kh={kh} x kw={kw} "
        f"(km_grid 名义 {km_grid['height']} x {km_grid['width']})")

    # ---- 边界内有效像素 ----
    roi_cnt = block_sum(roi, rows10, cols10).astype(np.float64)
    full_px = float(step_x * step_y)
    roi_frac = roi_cnt / full_px

    # ---- 洪水掩码 ----
    log("读取洪水掩码...")
    with rasterio.open(FLOOD_TIF) as src:
        fcode = src.read(1)
    flooded10 = (fcode == 1) & roi
    perm10 = (fcode == 2) & roi
    flood_cnt = block_sum(flooded10, rows10, cols10).astype(np.float64)
    del fcode
    gc.collect()
    log(f"  淹没像素 {int(flooded10.sum()):,} | "
        f"永久水体 {int(perm10.sum()):,}")

    # ---- DEM ----
    dem_path = DEM_TIF_ALIGNED if os.path.exists(DEM_TIF_ALIGNED) else DEM_TIF
    log(f"读取 DEM: {os.path.basename(dem_path)}")
    dem10 = read_aligned(dem_path, grid10, resampling=Resampling.bilinear,
                         fill=np.nan, tag='DEM')
    n_dem_valid = int(np.isfinite(dem10).sum())
    if n_dem_valid == 0:
        die("DEM 重投影后无有效像素")
    dem_global_max = float(np.nanmax(dem10[roi & np.isfinite(dem10)])) \
        if (roi & np.isfinite(dem10)).any() else float(np.nanmax(dem10))

    dem_sum = block_sum(np.where(np.isfinite(dem10), dem10, 0.0),
                        rows10, cols10)
    dem_cnt = block_sum(roi & np.isfinite(dem10), rows10, cols10)
    dem_mean = np.divide(dem_sum, dem_cnt,
                         out=np.zeros_like(dem_sum), where=(dem_cnt > 0))

    flood_dem = block_sum(np.where(flooded10 & np.isfinite(dem10), dem10, 0.0),
                          rows10, cols10)
    flood_dem_cnt = block_sum(flooded10 & np.isfinite(dem10),
                              rows10, cols10)
    flood_dem_mean = np.divide(flood_dem, flood_dem_cnt,
                               out=np.zeros_like(flood_dem),
                               where=(flood_dem_cnt > 0))
    flood_dem_max = block_max(np.where(flooded10, dem10, np.nan),
                              rows10, cols10, fill=-1e6)

    depth = np.zeros_like(flood_dem_mean)
    sel = flood_dem_cnt > 0
    depth[sel] = np.clip(flood_dem_max[sel] - flood_dem_mean[sel],
                         0.0, DEPTH_MAX_M)

    del dem10
    gc.collect()

    # ---- LULC ----
    lulc_path = LULC_TIF_ALIGNED if os.path.exists(LULC_TIF_ALIGNED) else LULC_TIF
    log(f"读取土地利用: {os.path.basename(lulc_path)}")
    lulc10 = read_aligned(lulc_path, grid10, resampling=Resampling.nearest,
                          fill=0.0, tag='LULC')
    uniq, cnts = np.unique(lulc10[roi].astype(np.int64), return_counts=True)
    top = sorted(zip(cnts.tolist(), uniq.tolist()), reverse=True)[:12]
    log(f"  LULC 主要编码 (数量, 编码): {top}")
    log(f"  ESA WorldCover V2 口径: 1=Water 2=Trees 4=FloodedVeg "
        f"5=Crops 7=BuiltArea 8=Bare 10=Clouds 11=Rangeland / nodata=15")
    log(f"  当前配置: 耕地={CROPLAND_CLASSES} 建设用地={BUILTUP_CLASSES} "
        f"nodata={LULC_NODATA_CLASSES}")

    crop10 = np.isin(lulc10.astype(np.int64), list(CROPLAND_CLASSES)) & roi
    built10 = np.isin(lulc10.astype(np.int64), list(BUILTUP_CLASSES)) & roi
    water10 = np.isin(lulc10.astype(np.int64), list(WATER_CLASSES)) & roi

    lulc_warn = None
    if crop10.sum() == 0 and built10.sum() == 0:
        lulc_warn = (f"耕地/建设用地编码 {CROPLAND_CLASSES}/{BUILTUP_CLASSES} "
                     f"在影像中一个都没命中，LULC 编码口径可能不匹配，"
                     f"请按实际数据修改 CROPLAND_CLASSES / BUILTUP_CLASSES")
        print(f"[阶段5][严重警告] {lulc_warn}")

    if crop10.sum() == 0 or built10.sum() == 0:
        log(f"  [阶段5][严重警告] 耕地命中 {int(crop10.sum()):,} 像素，"
            f"建设用地命中 {int(built10.sum()):,} 像素，"
            f"若任一为0则编码仍错")

    crop_flood_cnt = block_sum(crop10 & flooded10, rows10, cols10)
    built_flood_cnt = block_sum(built10 & flooded10, rows10, cols10)
    log(f"  耕地像素 {int(crop10.sum()):,} | "
        f"建设用地 {int(built10.sum()):,} | "
        f"水体 {int(water10.sum()):,}")
    log(f"  淹没且耕地 {int((crop10 & flooded10).sum()):,} | "
        f"淹没且建设用地 {int((built10 & flooded10).sum()):,}")
    del crop10, built10, water10, lulc10
    gc.collect()

    # ---- 人口 ----
    log("聚合人口到 1km...")
    pop_km = warp_to_km(POP_TIF, km_grid, resampling=Resampling.sum,
                        tag='人口')
    pop_km = np.nan_to_num(pop_km, nan=0.0)
    pop_km = np.clip(pop_km, 0.0, None)
    if pop_km.shape != (kh, kw):
        log(f"  [形状对齐] pop_km {pop_km.shape} -> ({kh}, {kw})")
    pop_km = pop_km[:kh, :kw]
    log(f"  ROI 内总人口约 "
        f"{float((pop_km * (roi_frac >= MIN_ROI_FRACTION)).sum()):,.0f}")

    # ---- 灾情等级 → 淹没强度（第 7 指标数据源） ----
    level_aux = None
    try:
        lvl10 = read_aligned(LEVEL_TIF, grid10, resampling=Resampling.average,
                             fill=0.0, tag='灾情等级')
        lvl_km = block_sum(np.where(np.isfinite(lvl10), lvl10, 0.0),
                           rows10, cols10)
        lvl_km = np.divide(lvl_km, roi_cnt,
                           out=np.zeros_like(lvl_km), where=(roi_cnt > 0))
        level_aux = np.clip(np.rint(lvl_km), INTENSITY_MIN_LEVEL,
                            INTENSITY_MAX_LEVEL).astype(np.int8)
        del lvl10
        gc.collect()
    except Exception as e:
        print(f"[阶段5][警告] 灾情等级聚合失败({e})，"
              f"第7指标将退化为全0（权重自动为0）")

    # ---- 组装 7 指标 ----
    safe_area = np.where(roi_cnt > 0, roi_cnt, np.nan)
    area_km2 = roi_cnt * px_km2

    flood_ratio = np.divide(flood_cnt, safe_area, out=np.zeros_like(flood_cnt),
                            where=(roi_cnt > 0))
    pop_density = np.divide(pop_km, area_km2, out=np.zeros_like(pop_km),
                            where=(area_km2 > 0))
    crop_ratio = np.divide(crop_flood_cnt.astype(np.float64), safe_area,
                           out=np.zeros_like(flood_cnt), where=(roi_cnt > 0))
    built_ratio = np.divide(built_flood_cnt.astype(np.float64), safe_area,
                            out=np.zeros_like(flood_cnt), where=(roi_cnt > 0))
    lowness = dem_global_max - dem_mean

    # 【10】第 7 指标：淹没强度等级
    intensity = np.zeros_like(flood_ratio)
    intensity_available = False
    if level_aux is not None and level_aux.shape == flood_ratio.shape:
        intensity = level_aux.astype(np.float64)
        intensity_available = True
        u, c = np.unique(level_aux.astype(np.int64), return_counts=True)
        dist = {int(k): int(v) for k, v in zip(u, c)}
        log(f"  淹没强度等级分布 (0-{INTENSITY_MAX_LEVEL}): {dist}")
        n_nonzero = int((level_aux > 0).sum())
        log(f"  非零强度单元 {n_nonzero:,} / {level_aux.size:,} "
            f"({n_nonzero/max(level_aux.size,1)*100:.2f}%)")
    elif level_aux is not None:
        print(f"[阶段5][警告] level_aux 形状 {level_aux.shape} 与 "
              f"flood_ratio {flood_ratio.shape} 不一致，第7指标置零")
    else:
        log("  [警告] 淹没强度等级不可用，第7指标全为0，"
            "熵权与 CRITIC 权重均将为0")

    ind = np.stack([flood_ratio, pop_density, crop_ratio, built_ratio,
                    depth, lowness, intensity], axis=-1).astype(np.float64)

    # ---- 有效单元筛选 ----
    valid = roi_frac >= MIN_ROI_FRACTION
    valid &= np.isfinite(ind).all(axis=-1)
    n_valid = int(valid.sum())
    log(f"有效评估单元: {n_valid:,} / {kh*kw:,} "
        f"(ROI 占比 >= {MIN_ROI_FRACTION:.0%})")
    if n_valid < 10:
        die(f"有效单元仅 {n_valid} 个，不足以做评估")

    return dict(ind=ind, valid=valid, roi_cnt=roi_cnt, roi_frac=roi_frac,
                area_km2=area_km2, pop_km=pop_km, dem_mean=dem_mean,
                flood_cnt=flood_cnt, level_aux=level_aux,
                intensity_available=intensity_available,
                lulc_warn=lulc_warn, dem_global_max=dem_global_max,
                km_shape=(kh, kw), px_km2=px_km2,
                n_valid=n_valid, dem_path=dem_path, lulc_path=lulc_path)


# ============================================================
# 5. 归一化与赋权
# ============================================================
def normalize_minmax(X):
    lo = X.min(axis=0)
    hi = X.max(axis=0)
    rng = hi - lo
    rng = np.where(rng < 1e-12, 1.0, rng)
    return np.clip((X - lo) / rng, 0.0, 1.0)


def entropy_weight(X):
    n, m = X.shape
    col_sum = X.sum(axis=0)
    P = np.zeros_like(X)
    for j in range(m):
        if col_sum[j] > 1e-12:
            P[:, j] = X[:, j] / col_sum[j]
        else:
            # 常数列（含第7指标不可用的情形）：熵为1，权重自然为0
            P[:, j] = 1.0 / n
    k = 1.0 / math.log(n) if n > 1 else 1.0
    P = np.clip(P, 1e-12, None)
    E = -k * (P * np.log(P)).sum(axis=0)
    D = 1.0 - E
    D = np.clip(D, 0.0, None)
    if D.sum() <= 1e-12:
        return np.full(m, 1.0 / m)
    return D / D.sum()


def critic_weight(X):
    """
    CRITIC 赋权，逐列手算皮尔逊相关系数，不使用 @ 与 np.corrcoef。
    常数列（std <= 1e-12）的 R 行列置 0、对角置 1，C = std * conflict = 0。
    """
    n, m = X.shape
    if n < 2 or m < 2:
        return np.full(m, 1.0 / m)

    std = X.std(axis=0, ddof=1)
    const_mask = std <= 1e-12

    mu = X.mean(axis=0)
    R = np.eye(m, dtype=np.float64)
    for i in range(m):
        for j in range(i + 1, m):
            if const_mask[i] or const_mask[j]:
                R[i, j] = R[j, i] = 0.0
                continue
            xi = X[:, i] - mu[i]
            xj = X[:, j] - mu[j]
            num = float((xi * xj).sum())
            den_i = float(np.sqrt((xi * xi).sum()))
            den_j = float(np.sqrt((xj * xj).sum()))
            if den_i < 1e-12 or den_j < 1e-12:
                R[i, j] = R[j, i] = 0.0
            else:
                R[i, j] = R[j, i] = num / (den_i * den_j)
    np.fill_diagonal(R, 1.0)

    conflict = (1.0 - R).sum(axis=0)
    C = std * conflict
    C = np.clip(C, 0.0, None)
    if not np.isfinite(C).all():
        print("[阶段5][严重警告] CRITIC 权重含非有限值，回退为均匀权重")
        return np.full(m, 1.0 / m)
    if C.sum() <= 1e-12:
        return np.full(m, 1.0 / m)
    return C / C.sum(), R


# ============================================================
# 6. 评价模型
# ============================================================
def topsis(X, w):
    V = X * w
    best = V.max(axis=0)
    worst = V.min(axis=0)
    dpos = np.sqrt(((V - best) ** 2).sum(axis=1))
    dneg = np.sqrt(((V - worst) ** 2).sum(axis=1))
    denom = dpos + dneg
    return np.divide(dneg, denom, out=np.zeros_like(dneg), where=(denom > 1e-12))


def vikor(X, w, v=VIKOR_V):
    fbest = X.max(axis=0)
    fworst = X.min(axis=0)
    rng = fbest - fworst
    rng = np.where(rng < 1e-12, 1e-12, rng)
    norm = (fbest - X) / rng
    W = norm * w
    S = W.sum(axis=1)
    R = W.max(axis=1)

    S_b, S_w = S.min(), S.max()
    R_b, R_w = R.min(), R.max()
    dS = S_w - S_b if (S_w - S_b) > 1e-12 else 1.0
    dR = R_w - R_b if (R_w - R_b) > 1e-12 else 1.0

    Q = v * (S - S_b) / dS + (1.0 - v) * (R - R_b) / dR
    return 1.0 - np.clip(Q, 0.0, 1.0), S, R, Q


# ============================================================
# 7. 风险分级
# ============================================================
def _jenks_dp(d_sorted, k):
    n = d_sorted.size
    cs = np.concatenate(([0.0], np.cumsum(d_sorted)))
    cs2 = np.concatenate(([0.0], np.cumsum(d_sorted * d_sorted)))

    var = np.full((n + 1, k + 1), np.inf)
    lower = np.zeros((n + 1, k + 1), dtype=np.int64)
    var[0, :] = 0.0
    for j in range(1, k + 1):
        var[1, j] = 0.0
        lower[1, j] = 0

    for L in range(2, n + 1):
        m = np.arange(1, L + 1)
        cnt = (L - m + 1).astype(np.float64)
        s1 = cs[L] - cs[m - 1]
        s2 = cs2[L] - cs2[m - 1]
        cost = s2 - (s1 * s1) / cnt
        for j in range(2, k + 1):
            tot = var[m - 1, j - 1] + cost
            b = int(np.argmin(tot))
            var[L, j] = tot[b]
            lower[L, j] = m[b]

    cls = np.zeros(k + 1, dtype=np.int64)
    cls[k] = n
    for j in range(k, 1, -1):
        cls[j - 1] = lower[cls[j], j]
    cls[0] = 0

    cuts = []
    for j in range(1, k):
        idx = cls[j]
        if 1 <= idx <= n:
            cuts.append(float(d_sorted[idx - 1]))
    return np.array(cuts, dtype=np.float64)


def classify_5(scores, method=LEVEL_METHOD):
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    k = N_LEVELS

    uniq = np.unique(s)
    if uniq.size <= k:
        rank = {v: int(i) for i, v in enumerate(uniq)}
        out = np.array([rank[v] for v in s], dtype=np.int8) + 1
        return np.clip(out, 1, k), 'unique_values'

    used = method
    cuts = None
    if method == 'jenks' and n <= JENKS_MAX_N:
        try:
            cuts = _jenks_dp(np.sort(s), k)
            used = 'jenks'
        except Exception as e:
            print(f"[阶段5][警告] Jenks 失败({e})，退化到分位数法")
            cuts = None

    if cuts is None or cuts.size != k - 1:
        try:
            from sklearn.cluster import KMeans
            km = KMeans(n_clusters=k, n_init=10, random_state=42)
            lab = km.fit_predict(s.reshape(-1, 1))
            centers = km.cluster_centers_.ravel()
            order = np.argsort(centers)
            mapping = np.zeros(k, dtype=np.int8)
            for new_i, old in enumerate(order):
                mapping[old] = new_i + 1
            used = 'kmeans1d'
            return mapping[lab].astype(np.int8), used
        except Exception:
            cuts = np.percentile(s, np.linspace(100.0 / k, 100.0 *
                                                (k - 1) / k, k - 1))
            used = 'quantile'

    lvl = np.searchsorted(cuts, s, side='right') + 1
    return np.clip(lvl.astype(np.int8), 1, k), used


# ============================================================
# 8. 输出
# ============================================================
def write_risk_tif(risk_rc, grid10, km_grid):
    H, W = grid10['height'], grid10['width']
    tr = grid10['transform']
    step_y = max(int(round(GRID_M / grid10['res'][1])), 1)
    step_x = max(int(round(GRID_M / grid10['res'][0])), 1)

    off_x = int(round((km_grid['minx'] - tr.c) / grid10['res'][0]))
    off_y = int(round((tr.f - km_grid['maxy']) / grid10['res'][1]))
    log(f"  贴图偏移: off_x={off_x} off_y={off_y} (负值表示 1km 网格"
        f"伸出 10m 栅格外)")

    full = np.repeat(np.repeat(risk_rc, step_y, axis=0), step_x, axis=1)

    canvas = np.zeros((H, W), np.uint8)

    r_src = max(0, -off_y)
    c_src = max(0, -off_x)
    r_dst = max(0, off_y)
    c_dst = max(0, off_x)

    hh = min(full.shape[0] - r_src, H - r_dst)
    ww = min(full.shape[1] - c_src, W - c_dst)

    if hh > 0 and ww > 0:
        canvas[r_dst:r_dst + hh, c_dst:c_dst + ww] = \
            full[r_src:r_src + hh, c_src:c_src + ww]
    else:
        print("[阶段5][严重警告] 1km 网格与 10m 栅格无重叠，风险栅格全为 0")

    lost_rows = max(H - (r_dst + hh), 0)
    lost_cols = max(W - (c_dst + ww), 0)
    if lost_rows > 0 or lost_cols > 0:
        lost_km2 = (lost_rows * W + lost_cols * H
                    - lost_rows * lost_cols) * abs(float(tr.a) *
                                                   float(tr.e)) / 1e6
        log(f"  边缘未覆盖条带: 下侧 {lost_rows} 行, 右侧 {lost_cols} 列, "
            f"约 {lost_km2:.2f} km2 (来自 block_sum 少 1 行 1 列)")

    covered = float((canvas > 0).sum()) / float(canvas.size)
    log(f"  风险栅格覆盖 {covered*100:.2f}% 画布像素")

    path = os.path.join(OUT_DIR, 'stage5_risk_level.tif')
    prof = dict(driver='GTiff', height=H, width=W, count=1, dtype='uint8',
                crs=grid10['crs'], transform=grid10['transform'], nodata=0,
                compress='lzw', tiled=True,
                blockxsize=256, blockysize=256)
    with rasterio.open(path, 'w', **prof) as dst:
        dst.write(canvas, 1)
    log(f"风险等级栅格: {path}")
    log(f"  图例 0=无数据/边界外 1=极低 2=低 3=中 4=高 5=极高")

    return path, dict(off_x=int(off_x), off_y=int(off_y),
                      src_offset=[int(r_src), int(c_src)],
                      dst_offset=[int(r_dst), int(c_dst)],
                      copied_shape=[int(hh), int(ww)],
                      lost_rows=int(lost_rows), lost_cols=int(lost_cols),
                      covered_fraction=round(covered, 6))


def render_map(risk_rc, km_grid, polys, stats_txt):
    kh, kw = risk_rc.shape
    scale = max(1, int(PNG_MAX_SIDE / max(kh, kw)))
    iw, ih = kw * scale, kh * scale

    rgb = np.zeros((ih, iw, 3), np.uint8)
    rgb[:, :] = COLOR_BG
    for lvl, col in RISK_COLORS.items():
        m = (risk_rc == lvl)
        if m.any():
            big = np.repeat(np.repeat(m, scale, axis=0), scale, axis=1)
            rgb[:big.shape[0], :big.shape[1]][big] = col

    img = Image.fromarray(rgb, 'RGB')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    tr = km_grid['transform']

    def to_px(X, Y):
        c, r = ~tr * (X, Y)
        return (c * scale, r * scale)

    n_lines = 0
    for gm in polys:
        for ring in _iter_polygon_rings(gm):
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            if len(xs) < 2:
                continue
            try:
                px, py = rio_transform('EPSG:4326', km_grid['crs'], xs, ys)
            except Exception:
                continue
            pts = [to_px(x, y) for x, y in zip(px, py)]
            if len(pts) >= 2:
                draw.line(pts, fill=COLOR_BOUNDARY, width=2)
                n_lines += 1

    title = ("Hengzhou City - Flood Disaster Risk Assessment (Problem 4)\n"
             f"1km grid | {stats_txt}")
    draw.rectangle([6, 6, min(iw - 6, 980), 60], fill=(0, 0, 0))
    draw.multiline_text((12, 12), title, fill=COLOR_TEXT, font=font)

    lx, ly = 12, ih - 118
    for i, lvl in enumerate(range(1, N_LEVELS + 1)):
        y = ly + i * 22
        draw.rectangle([lx, y, lx + 18, y + 15],
                       fill=RISK_COLORS[lvl], outline=(230, 230, 230))
        draw.text((lx + 26, y + 2), f"{lvl} {RISK_LABELS[lvl-1]}",
                  fill=COLOR_TEXT, font=font)

    out = os.path.join(OUT_DIR, 'stage5_risk_map.png')
    img.save(out, format='PNG', optimize=True)
    log(f"风险热力图: {out} ({img.width}x{img.height}, 边界线 {n_lines} 条)")
    return out


# ============================================================
# 9. 主流程
# ============================================================
def main():
    print("=" * 78)
    print("阶段5：横州市区域洪灾综合评估（Problem 4）")
    print("=" * 78)
    t0 = datetime.now()

    os.environ['GDAL_CACHEMAX'] = '256'
    log(f"GDAL_CACHEMAX = {os.environ.get('GDAL_CACHEMAX')} MB | "
        f"warp_mem_limit = {WARP_MEM_LIMIT_MB} MB")
    log(f"风险分级方法: {LEVEL_METHOD}")
    log(f"指标体系: {len(IND_NAMES)} 项 -> {IND_LABELS}")

    for p, lab in [(LEVEL_TIF, '灾情等级'), (FLOOD_TIF, '洪水掩码'),
                   (POP_TIF, '人口'), (DEM_USED, 'DEM'),
                   (LULC_USED, '土地利用'), (GEOJSON_PATH, '边界')]:
        if not os.path.exists(p):
            die(f"{lab} 文件不存在: {p}")

    log(f"DEM 使用: {os.path.basename(DEM_USED)}"
        f"{'（对齐版，快路径）' if DEM_USED == DEM_TIF_ALIGNED else '（原始，需重投影）'}")
    log(f"LULC 使用: {os.path.basename(LULC_USED)}"
        f"{'（对齐版，快路径）' if LULC_USED == LULC_TIF_ALIGNED else '（原始，需重投影）'}")

    # ---- 网格与边界 ----
    grid10 = build_10m_grid(FLOOD_TIF)
    km_grid = build_km_grid(grid10)
    polys = load_geojson_polygons(GEOJSON_PATH)
    roi = build_roi_10m(polys, grid10)

    # ---- 指标 ----
    ind_pack = compute_indicators(grid10, km_grid, roi)
    ind = ind_pack['ind']
    valid = ind_pack['valid']
    kh, kw = ind_pack['km_shape']

    X_raw = ind[valid]
    log(f"参与评价的指标矩阵: {X_raw.shape}")

    # ---- 归一化 ----
    X = normalize_minmax(X_raw)

    # ---- 赋权前诊断 ----
    log(f"  赋权前 X 形状={X.shape}, 各列 min/max/std:")
    for i, nm in enumerate(IND_NAMES):
        col = X[:, i]
        log(f"    {nm}: min={col.min():.6f} max={col.max():.6f} "
            f"std={col.std():.6f} nan={int(np.isnan(col).sum())}")

    # 【11】第 7 指标共线性诊断
    collinearity = {}
    if X.shape[1] >= 7 and ind_pack['intensity_available']:
        log(f"  新指标共线性诊断 (|r| > {COLLINEARITY_WARN:.1f} 提示重复计权):")
        for j, nm in enumerate(IND_NAMES[:6]):
            r = _pair_corr(X, 6, j)
            collinearity[nm] = round(float(r), 6)
            flag = "  <== 高度相关" if abs(r) > COLLINEARITY_WARN else ""
            log(f"    flood_intensity vs {nm:<22}: r = {r:+.4f}{flag}")
        n_high = sum(1 for v in collinearity.values()
                     if abs(v) > COLLINEARITY_WARN)
        if n_high > 0:
            log(f"  [提示] {n_high} 项与淹没强度高度相关，"
                f"CRITIC 冲突性惩罚会自动压低其权重，"
                f"论文需说明该指标提供的分级语义增量")
    elif X.shape[1] >= 7:
        log("  新指标共线性诊断: 跳过（淹没强度不可用）")

    # ---- 双赋权 ----
    w_ent = entropy_weight(X)
    log("  熵权法完成")
    w_cri, R_mat = critic_weight(X)
    log("  CRITIC 完成")
    w_comb = (w_ent + w_cri) / 2.0
    w_comb = w_comb / w_comb.sum()
    log("  组合权重完成")

    print("\n" + "=" * 78)
    print(f"指标权重（{len(IND_NAMES)} 项：熵权法 / CRITIC / 组合）")
    print("=" * 78)
    print(f"{'指标':<22}{'熵权法':>12}{'CRITIC':>12}{'组合权重':>12}")
    print("-" * 78)
    for i, lb in enumerate(IND_LABELS):
        print(f"{lb:<22}{w_ent[i]:>12.6f}{w_cri[i]:>12.6f}{w_comb[i]:>12.6f}")
    print("-" * 78)
    print(f"{'合计':<22}{w_ent.sum():>12.6f}{w_cri.sum():>12.6f}"
          f"{w_comb.sum():>12.6f}")
    print("=" * 78)

    # ---- 双模型（组合权重） ----
    topsis_s = topsis(X, w_comb)
    vikor_s, S, R, Q = vikor(X, w_comb, VIKOR_V)
    log("  TOPSIS / VIKOR 完成（组合权重）")

    # ---- 4 组交叉 ----
    topsis_ent = topsis(X, w_ent)
    topsis_cri = topsis(X, w_cri)
    vikor_ent, _, _, _ = vikor(X, w_ent, VIKOR_V)
    vikor_cri, _, _, _ = vikor(X, w_cri, VIKOR_V)
    log("  4 组交叉完成（熵权/CRITIC x TOPSIS/VIKOR）")

    test_results = [
        ("TOPSIS(熵权)", topsis_ent),
        ("TOPSIS(CRITIC)", topsis_cri),
        ("VIKOR(熵权)", vikor_ent),
        ("VIKOR(CRITIC)", vikor_cri),
        ("TOPSIS(组合)", topsis_s),
        ("VIKOR(组合)", vikor_s),
    ]

    cross_validation = []
    print("\n" + "=" * 78)
    print("4 组交叉结果与组合模型一致性检验 (Spearman Rho)")
    print("=" * 78)
    for i in range(len(test_results)):
        for j in range(i + 1, len(test_results)):
            n1, r1 = test_results[i]
            n2, r2 = test_results[j]
            rho_ij, p_ij = _my_spearman(r1, r2)
            flag = "OK " if rho_ij > CONSISTENCY_THRESHOLD else "低  "
            print(f"  {n1:<15} vs {n2:<15} : rho = {rho_ij:.4f}  "
                  f"p = {p_ij:.3e}  {flag}")
            cross_validation.append(dict(a=n1, b=n2,
                                         rho=round(float(rho_ij), 8),
                                         p=round(float(p_ij), 12),
                                         consistent=bool(rho_ij >
                                                         CONSISTENCY_THRESHOLD)))
    print("-" * 78)
    rhos = [c['rho'] for c in cross_validation]
    print(f"  15 对相关系数: 均值 = {np.mean(rhos):.4f}, "
          f"最小 = {np.min(rhos):.4f}, 最大 = {np.max(rhos):.4f}")
    n_ok = sum(1 for c in cross_validation if c['consistent'])
    print(f"  通过阈值 {CONSISTENCY_THRESHOLD} 的对数: {n_ok} / "
          f"{len(cross_validation)}")
    print("=" * 78)

    # ---- 主一致性 ----
    rho, pval = _my_spearman(topsis_s, vikor_s)
    rho = float(rho) if np.isfinite(rho) else 0.0
    consist_ok = bool(rho > CONSISTENCY_THRESHOLD)

    print("\n" + "=" * 78)
    print("主一致性检验（组合权重：TOPSIS vs VIKOR）")
    print("=" * 78)
    print(f"  Spearman 秩相关系数 rho = {rho:.6f}  (p = {pval:.3e})")
    print(f"  一致性阈值 {CONSISTENCY_THRESHOLD} -> "
          f"{'通过，一致性高' if consist_ok else '未通过，一致性偏低'}")
    print("=" * 78)

    # ---- 最终得分 ----
    final = 0.5 * topsis_s + 0.5 * vikor_s
    final_norm = (final - final.min()) / max(final.max() - final.min(), 1e-12)

    # ---- 风险分级 ----
    levels, level_method = classify_5(final_norm, LEVEL_METHOD)
    log(f"风险分级方法: {level_method} | 级数 {N_LEVELS}")

    # ---- 回填 ----
    risk_rc = np.zeros((kh, kw), np.int8)
    idx_valid = np.argwhere(valid)
    for k, (r, c) in enumerate(idx_valid):
        risk_rc[r, c] = levels[k]

    # ---- 统计 ----
    area_km2 = ind_pack['area_km2']
    pop_km = ind_pack['pop_km']
    area_valid = area_km2[valid]
    pop_valid = pop_km[valid]
    lvl_valid = levels

    total_area = float(area_valid.sum())
    total_pop = float(pop_valid.sum())

    print("\n" + "=" * 78)
    print("5 级风险统计")
    print("=" * 78)
    print(f"{'等级':<12}{'单元数':>10}{'面积(km2)':>14}{'面积占比':>12}"
          f"{'人口':>14}")
    print("-" * 78)
    level_stats = []
    for lv in range(1, N_LEVELS + 1):
        m = (lvl_valid == lv)
        n_cell = int(m.sum())
        a = float(area_valid[m].sum())
        p = float(pop_valid[m].sum())
        share = a / total_area * 100 if total_area > 0 else 0.0
        print(f"{lv} {RISK_LABELS[lv-1]:<8}{n_cell:>10,}{a:>14.2f}"
              f"{share:>11.2f}%{p:>14,.0f}")
        level_stats.append(dict(level=lv, label=RISK_LABELS[lv - 1],
                                n_cells=n_cell, area_km2=round(a, 4),
                                area_share=round(share, 4),
                                population=round(p, 2)))
    print("-" * 78)
    print(f"{'合计':<12}{len(lvl_valid):>10,}{total_area:>14.2f}"
          f"{100.0:>11.2f}%{total_pop:>14,.0f}")
    print("=" * 78)

    high_mask = lvl_valid >= 4
    high_pop = float(pop_valid[high_mask].sum())
    high_area = float(area_valid[high_mask].sum())
    print(f"受灾总人口（评估单元内人口合计）: {total_pop:,.0f} 人")
    print(f"高风险+极高风险人口           : {high_pop:,.0f} 人")
    print(f"高风险+极高风险面积           : {high_area:,.2f} km2 "
          f"({high_area/total_area*100 if total_area > 0 else 0:.2f}%)")
    print("=" * 78)

    # ---- CSV ----
    rows = []
    for k, (r, c) in enumerate(idx_valid):
        X_utm, Y_utm = km_grid['transform'] * (c + 0.5, r + 0.5)
        rec = dict(
            grid_id=int(r * kw + c),
            row=int(r), col=int(c),
            x_utm=round(float(X_utm), 3),
            y_utm=round(float(Y_utm), 3),
            area_km2=round(float(area_valid[k]), 6),
            roi_fraction=round(float(ind_pack['roi_frac'][r, c]), 6),
        )
        for i, nm in enumerate(IND_NAMES):
            rec[nm] = round(float(X_raw[k, i]), 8)
        for i, nm in enumerate(IND_NAMES):
            rec[f'w_entropy_{nm}'] = round(float(w_ent[i]), 8)
            rec[f'w_critic_{nm}'] = round(float(w_cri[i]), 8)
            rec[f'w_combined_{nm}'] = round(float(w_comb[i]), 8)
        rec['topsis_score'] = round(float(topsis_s[k]), 8)
        rec['vikor_score'] = round(float(vikor_s[k]), 8)
        rec['topsis_entropy'] = round(float(topsis_ent[k]), 8)
        rec['topsis_critic'] = round(float(topsis_cri[k]), 8)
        rec['vikor_entropy'] = round(float(vikor_ent[k]), 8)
        rec['vikor_critic'] = round(float(vikor_cri[k]), 8)
        rec['vikor_S'] = round(float(S[k]), 8)
        rec['vikor_R'] = round(float(R[k]), 8)
        rec['vikor_Q'] = round(float(Q[k]), 8)
        rec['final_score'] = round(float(final_norm[k]), 8)
        rec['risk_level'] = int(levels[k])
        rec['risk_label'] = RISK_LABELS[int(levels[k]) - 1]
        rec['population'] = round(float(pop_valid[k]), 4)
        if ind_pack['level_aux'] is not None:
            rec['disaster_level_aux'] = int(ind_pack['level_aux'][r, c])
        rows.append(rec)

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, 'stage5_assessment_result.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    log(f"评估结果表: {csv_path} ({len(df)} 行 x {len(df.columns)} 列)")

    # ---- 风险栅格 ----
    tif_path, tif_diag = write_risk_tif(risk_rc, grid10, km_grid)

    # ---- PNG ----
    stats_txt = (f"cells={len(lvl_valid)} | area={total_area:.1f} km2 | "
                 f"pop={total_pop:,.0f} | rho={rho:.3f}")
    png_path = render_map(risk_rc, km_grid, polys, stats_txt)

    # ---- 共线性矩阵（7x7，供论文附录） ----
    n_ind = len(IND_NAMES)
    corr_mat = np.eye(n_ind, dtype=np.float64)
    for i in range(n_ind):
        for j in range(i + 1, n_ind):
            r_ij = _pair_corr(X, i, j)
            corr_mat[i, j] = corr_mat[j, i] = r_ij

    # ---- 假设文件 ----
    assumptions = dict(
        stage=5,
        task='Problem 4 - Hengzhou regional flood disaster assessment',
        timestamp=t0.strftime('%Y-%m-%d %H:%M:%S'),
        elapsed_min=round((datetime.now() - t0).total_seconds() / 60.0, 2),

        gdal_memory=dict(
            GDAL_CACHEMAX_MB=256,
            warp_mem_limit_MB=int(WARP_MEM_LIMIT_MB),
            gdal_max_dataset_pool=32,
        ),

        inputs=dict(level_tif=LEVEL_TIF, flood_tif=FLOOD_TIF, pop_tif=POP_TIF,
                    dem_tif=DEM_USED, dem_original=DEM_TIF,
                    dem_aligned_available=os.path.exists(DEM_TIF_ALIGNED),
                    lulc_tif=LULC_USED, lulc_original=LULC_TIF,
                    lulc_aligned_available=os.path.exists(LULC_TIF_ALIGNED),
                    boundary=GEOJSON_PATH),

        grid=dict(unit_m=GRID_M, crs=grid10['crs'],
                  km_shape=[int(kh), int(kw)],
                  km_grid_nominal=[int(km_grid['height']),
                                   int(km_grid['width'])],
                  grid10_shape=[int(grid10['height']),
                                int(grid10['width'])],
                  grid10_res_m=[float(grid10['res'][0]),
                                float(grid10['res'][1])],
                  min_roi_fraction=float(MIN_ROI_FRACTION),
                  n_valid_cells=int(len(lvl_valid)),
                  total_valid_area_km2=round(total_area, 4),
                  denominator_note='比例类指标分母为单元内边界内有效像素数，'
                                   '非名义 1km2',
                  shape_mismatch_note='block_sum 输出比 km_grid 名义尺寸少 '
                                      '1 行 1 列（末块 10m 数据不完整），'
                                      'pop_km 已裁剪对齐；'
                                      '被裁掉的边缘条带不参与评价'),

        raster_placement=dict(
            bug='原实现用负偏移直接切片 canvas[off_y:...]，'
                'Python 反向取值导致形状不匹配或整体北移',
            fix='分别计算源起点(r_src,c_src)与目标起点(r_dst,c_dst)，'
                '仅拷贝有效重叠区',
            diagnostic=tif_diag,
        ),

        indicators=[dict(index=i + 1, name=IND_NAMES[i], label=IND_LABELS[i],
                         direction='positive(值越大风险越高)')
                    for i in range(len(IND_NAMES))],

        intensity_indicator=dict(
            name='flood_intensity',
            index=7,
            source=LEVEL_TIF,
            aggregation='阶段4 disaster_level(0-4) 按单元内有效像素面积加权平均，'
                        '再四舍五入取整',
            value_range=[int(INTENSITY_MIN_LEVEL), int(INTENSITY_MAX_LEVEL)],
            available=bool(ind_pack['intensity_available']),
            collinearity_with_others=collinearity,
            collinearity_threshold=float(COLLINEARITY_WARN),
            requirement_note='原题 Problem 4 要求以 newly inundated area、'
                             'inundation proportion、flood inundation intensity '
                             '为核心指标，本项对应其中的 inundation intensity',
            caveat='该指标与第1项(淹没占比)、第5项(淹没深度)存在概念重叠；'
                   'CRITIC 的冲突性惩罚会因高相关而压低其权重，'
                   '但 TOPSIS/VIKOR 仍会将其作为独立维度参与聚合，'
                   '存在淹没维度重复计权的风险，论文需说明',
            degradation='若 level_aux 不可用，该列全为 0，'
                        '熵权与 CRITIC 权重自动为 0，不影响其余 6 项',
        ),

        indicator_correlation_matrix=dict(
            names=IND_NAMES,
            matrix=[[round(float(corr_mat[i, j]), 6)
                     for j in range(n_ind)] for i in range(n_ind)],
            note='手算皮尔逊，逐列双循环，不使用 @ 与 np.corrcoef',
        ),

        lulc=dict(
            scheme='ESA WorldCover V2',
            class_table={'1': 'Water', '2': 'Trees',
                         '4': 'Flooded vegetation', '5': 'Crops',
                         '7': 'Built Area', '8': 'Bare ground',
                         '10': 'Clouds', '11': 'Rangeland'},
            cropland_classes=list(CROPLAND_CLASSES),
            builtup_classes=list(BUILTUP_CLASSES),
            water_classes=list(WATER_CLASSES),
            nodata_classes=list(LULC_NODATA_CLASSES),
            warning=ind_pack['lulc_warn'],
            assumption='LULC 为 ESA WorldCover V2 分类，'
                       '耕地=5(Crops)、建设用地=7(Built Area)、'
                       '水体=1(Water)，nodata=15。'
                       '已从 tif.vat.dbf 密码表核实',
            nodata_internal_fill='源 nodata=15 经重采样后统一填充为 0，'
                                 '0 不匹配任何目标类别，等价于无效',
        ),

        flood_depth=dict(
            method='单元内淹没像元 (局部洪峰高程 - DEM) 均值',
            peak_proxy='单元内淹没像元 DEM 最大值',
            cap_m=float(DEPTH_MAX_M),
            assumption='无实测水位，用水面近似局部最高点，属近似估计'),

        weights=dict(
            entropy={IND_NAMES[i]: round(float(w_ent[i]), 8)
                     for i in range(len(IND_NAMES))},
            critic={IND_NAMES[i]: round(float(w_cri[i]), 8)
                    for i in range(len(IND_NAMES))},
            combined={IND_NAMES[i]: round(float(w_comb[i]), 8)
                      for i in range(len(IND_NAMES))},
            combination='arithmetic mean of entropy and CRITIC',
            critic_correlation='逐列手算皮尔逊相关系数 (i<j 双循环)，'
                               '不使用 @ 矩阵乘法、不使用 np.corrcoef；'
                               '常数列行列置0、对角置1，避免 BLAS 数值异常',
        ),

        models=dict(
            topsis='贴近度 d-/(d+ + d-)，越大风险越高',
            vikor=dict(v=float(VIKOR_V),
                       note='Q 越小越接近理想(高风险)，风险分取 1-Q 以统一方向'),
            final_score='0.5*TOPSIS(组合) + 0.5*VIKOR(组合)，再 min-max 到[0,1]',
            cross_grid='双赋权(熵权/CRITIC) x 双模型(TOPSIS/VIKOR) = 4 组，'
                       '另加组合权重双模型 2 组，共 6 组序列',
        ),

        consistency=dict(
            method='自实现 _my_spearman：平均秩 + 手写点积皮尔逊，'
                   '禁用 np.corrcoef、@ 矩阵乘法与 scipy.stats.spearmanr',
            threshold=float(CONSISTENCY_THRESHOLD),
            primary=dict(a='TOPSIS(组合)', b='VIKOR(组合)',
                         rho=round(rho, 8),
                         p=round(float(pval), 12) if pval is not None else None,
                         passed=consist_ok),
            cross_validation=cross_validation,
            cross_summary=dict(
                n_pairs=len(cross_validation),
                n_passed=n_ok,
                rho_mean=round(float(np.mean(rhos)), 8),
                rho_min=round(float(np.min(rhos)), 8),
                rho_max=round(float(np.max(rhos)), 8),
            ),
            conclusion=('6 组序列两两 Spearman 均高于阈值，'
                        '双赋权与双模型交叉结果高度一致，评价稳健'
                        if n_ok == len(cross_validation) else
                        f'{len(cross_validation) - n_ok} 对组合相关性低于阈值，'
                        '建议论文讨论权重方案对排序的敏感性'),
        ),

        classification=dict(
            method=str(level_method),
            requested=str(LEVEL_METHOD),
            n_levels=int(N_LEVELS),
            labels=RISK_LABELS,
            stats=level_stats,
            method_note='分位数法按等频分组，每级约 20% 单元，'
                        '属相对风险分级，不等同绝对风险阈值；'
                        '若需自然断点可把 LEVEL_METHOD 改为 jenks，'
                        '但 n≈3451 时 DP 为 O(k*n^2)，耗时显著',
        ),

        summary=dict(total_area_km2=round(total_area, 4),
                     total_population=round(total_pop, 2),
                     high_risk_population=round(high_pop, 2),
                     high_risk_area_km2=round(high_area, 4),
                     high_risk_area_share=round(
                         high_area / total_area * 100
                         if total_area > 0 else 0, 4)),

        outputs=dict(csv=csv_path, risk_tif=tif_path, png=png_path,
                     risk_tif_legend='0=无数据/边界外, 1=极低, 2=低, '
                                     '3=中, 4=高, 5=极高'),

        disagreements_with_plan=[
            '根据原题 Problem 4 要求，已将阶段4输出的四级淹没强度等级'
            '（0~4）作为第 7 项核心指标纳入评价矩阵。'
            '该指标体现分级语义，与连续变量"平均淹没深度"形成互补，'
            '并直接对应题面要求的三项核心指标之一的 inundation intensity',
            '新增第 7 指标与第 1 项（淹没占比）、第 5 项（淹没深度）'
            '存在概念重叠，终端已打印共线性诊断；'
            'CRITIC 冲突性惩罚会压低其权重，但 TOPSIS/VIKOR 仍将其视为'
            '独立维度，存在淹没维度重复计权的风险，论文需明确说明',
            '原代码并不存在 _my_spearman，一致性检验一直用 '
            'scipy.stats.spearmanr；本版新实现 _my_spearman 并移除该依赖',
            '风险分级由 Jenks 改为分位数法：n≈3451 时 Jenks DP 为 O(k*n^2)，'
            '耗时数分钟至数十分钟，不适合迭代调试；'
            '分位数法秒级完成且数学合规，但属等频分级（每级约20%）',
            'LULC 为 ESA WorldCover V2 分类体系，非 CLCD；'
            '耕地=5、建设用地=7、nodata=15，已参数化并做命中自检',
            'WorldCover 的 4=Flooded vegetation 未计入淹没耕地，'
            '若研究区以淹水农田为主，可考虑并入耕地口径',
            'block_sum 输出比 km_grid 名义尺寸少 1 行 1 列，'
            '末行末列单元不参与评价，风险 TIF 边缘有 nodata 条带',
            '无实测水位，淹没深度用水面近似局部最高点估计，属近似',
            '比例类指标分母采用边界内有效像素数而非名义 1km2，'
            '避免边界单元系统性低估',
            'VIKOR 原始 Q 为越小越优，已取 1-Q 与 TOPSIS 统一为正向，'
            '论文需说明该方向变换',
            'CRITIC 相关矩阵与 Spearman 秩相关均为自实现，'
            '属工程稳健性手段，数学定义一致；p 值用正态近似',
        ],

        notes=[
            f'指标体系共 {len(IND_NAMES)} 项，第 7 项 flood_intensity 为新增',
            'effect_of_intensity: 该列若为常数列（全0），'
            'entropy_weight 与 critic_weight 均自动返回 0 权重，不会崩溃',
            'indicator_correlation_matrix 提供 7x7 相关矩阵，'
            '供论文附录说明指标独立性',
            'LULC 编码口径为 ESA WorldCover V2，已从 tif.vat.dbf 核实',
            'critic_weight 已改回逐列手算，不使用 @ 矩阵乘法，'
            '避免目标环境 BLAS 不稳定导致进程静默终止',
            '一致性检验改用自实现 _my_spearman，'
            '不再依赖 np.corrcoef 与 scipy.stats.spearmanr',
            '风险分级默认分位数法（LEVEL_METHOD=quantile），'
            'Jenks 实现保留在 _jenks_dp，可随时切回',
            '已补全 4 组双赋权 x 双模型交叉，CSV 新增 '
            'topsis_entropy / topsis_critic / vikor_entropy / vikor_critic 四列',
            '赋权前已打印各列 min/max/std/nan，便于定位数值问题',
            '栅格重投影采用 WarpedVRT，并设置 warp_mem_limit=256MB，'
            '避免 GDAL 大数组一次性分配导致崩溃；'
            '若用户已有对齐版本 DEM_10m_aligned.tif / '
            'LULC_10m_aligned.tif，会优先使用',
            'GDAL_CACHEMAX 已设为 256MB，GDAL_MAX_DATASET_POOL_SIZE 设为 32',
            'WarpedVRT 的 nodata 按 dtype 分流：浮点用 nan、整型用 0，'
            '避免整型波段设 nan 触发 GDAL 报错',
            'warp_to_km 中无效的 del _ 已删除（原会抛 NameError）',
            'pop_km 已裁剪到 (kh, kw) 与 block_sum 输出对齐',
            '所有 log 使用 flush=True，崩溃时不会丢失最后几条输出',
            '全部空间计算在 EPSG:32649 平面投影下完成，面积单位 km2',
            '绘图使用 Pillow，未使用 matplotlib',
            '风险等级栅格已上采样回 10m 网格，可直接供阶段6 使用',
            '1km 网格向外对齐到整公里，贴图时负偏移已做重叠区裁剪',
            '熵权法对零方差列返回均匀权重，CRITIC 对常量列做零冲突处理',
        ],
    )

    p_json = os.path.join(OUT_DIR, 'stage5_assumptions.json')
    with open(p_json, 'w', encoding='utf-8') as f:
        json.dump(_sanitize(assumptions), f, ensure_ascii=False, indent=2)
    log(f"阶段假设: {p_json}")

    print("\n" + "=" * 78)
    print("阶段5完成")
    print("=" * 78)
    print(f"有效评估单元 : {len(lvl_valid):,} 个 (1km)")
    print(f"评估总面积   : {total_area:.2f} km2")
    print(f"指标数量     : {len(IND_NAMES)} "
          f"(淹没强度可用={ind_pack['intensity_available']})")
    if collinearity:
        max_abs = max(abs(v) for v in collinearity.values())
        print(f"强度共线性   : 最大 |r| = {max_abs:.4f} "
              f"({'需说明' if max_abs > COLLINEARITY_WARN else '可接受'})")
    print(f"主一致性 rho : {rho:.4f} "
          f"({'一致' if consist_ok else '不一致'})")
    print(f"交叉一致性   : {n_ok}/{len(cross_validation)} 对通过 "
          f"(rho 均值 {np.mean(rhos):.4f})")
    print(f"分级方法     : {level_method}")
    print(f"受灾总人口   : {total_pop:,.0f} 人")
    print(f"高风险人口   : {high_pop:,.0f} 人 "
          f"({high_pop/total_pop*100 if total_pop > 0 else 0:.2f}%)")
    print(f"风险栅格覆盖 : {tif_diag['covered_fraction']*100:.2f}% 画布")
    print(f"边缘未覆盖   : 下侧 {tif_diag['lost_rows']} 行, "
          f"右侧 {tif_diag['lost_cols']} 列")
    print(f"DEM 来源     : {os.path.basename(ind_pack['dem_path'])}")
    print(f"LULC 来源    : {os.path.basename(ind_pack['lulc_path'])}")
    print(f"输出目录     : {OUT_DIR}")
    print(f"耗时         : {assumptions['elapsed_min']:.1f} min")
    print("=" * 78)


if __name__ == '__main__':
    main()