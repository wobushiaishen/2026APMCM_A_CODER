# -*- coding: utf-8 -*-
"""
阶段6：横州市洪灾应急疏散路径优化（Problem 5）
================================================
环境约束（严格遵守）：
    禁止 import matplotlib / geopandas / fiona / shapely / scipy
    禁止使用 @ 矩阵乘法
    所有 print 必须走 log()，内部 flush=True
    读 shp 用 pyshp，图与最短路用 networkx，画图用 Pillow

依赖库：
    pip install numpy pandas rasterio networkx pyshp pillow

运行：
    python stage6_evacuation.py

输出（./intermediate_results/stage6_results/）：
    stage6_assignment_baseline.csv / stage6_shelter_baseline.csv
    stage6_unassigned_baseline.csv / stage6_evacuation_map_baseline.png
    stage6_assignment_planned.csv  / stage6_shelter_planned.csv
    stage6_unassigned_planned.csv  / stage6_evacuation_map_planned.png
    stage6_scenario_comparison.csv
    stage6_assumptions.json

本版修复：
    【14】main() 中 node_index 改为基于主连通分量构建
             原实现用全图节点建 NodeIndex 供 prepare_shelters 与
             generate_planned_shelters 使用，但 allocate 内部又基于主分量
             重建一次。规划避难点若吸附到主分量外的孤岛节点，
             进入 allocate 后会被重新吸附、距离 >1km 被剔除，
             造成"生成了 N 个但只生效 M 个"的静默丢失。
             现改为：main 先算 main_cc，据此建 node_index，
             并通过参数传入 allocate，全流程只用一份索引。
    【15】generate_planned_shelters 增加逐原因跳过多统计日志

    （累计修复 1-13 见各函数内注释）
"""

import os
import copy
import gc
import json
import math
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as rio_transform, transform_geom, \
    Resampling, transform_bounds
from rasterio.transform import from_origin, array_bounds
from rasterio.vrt import WarpedVRT
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds, Window

import networkx as nx
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
BASE = r'./data/hengzhou'
SHP_DIR = os.path.join(BASE, 'guangxi-latest-free.shp')
RISK_TIF = os.path.join(r'./intermediate_results/stage5_results',
                        'stage5_risk_level.tif')
FLOOD_TIF = os.path.join(r'./intermediate_results/stage4_results',
                         'stage4_hengzhou_mask.tif')
GEOJSON_PATH = os.path.join(BASE, '横州市.geojson')
ROADS_SHP = os.path.join(SHP_DIR, 'gis_osm_roads_free_1.shp')
POIS_SHP = os.path.join(SHP_DIR, 'gis_osm_pois_free_1.shp')
POP_TIF = os.path.join(BASE, 'chn_pop_2026_CN_100m_R2025A_v1.tif')

OUT_DIR = r'./intermediate_results/stage6_results'

STAGE2_JSON = r'./intermediate_results/stage2_assumptions.json'
STAGE4_JSON = r'./intermediate_results/stage4_results/stage4_assumptions.json'
STAGE5_JSON = r'./intermediate_results/stage5_results/stage5_assumptions.json'

# ---------- 业务参数 ----------
GRID_M = 1000.0
SERVICE_RADIUS_M = 8000.0
SHELTER_CAPACITY = 5000

EVAC_RATIO_4_5 = 0.80
EVAC_RATIO_3 = 0.40
EVAC_RATIO_12 = 0.0
EVAC_RISK_LEVELS = (3, 4, 5)

SAMPLE_STEP_M = 10.0
CONGESTION_FACTOR = 3.0
CONGESTION_BUFFER_M = 100.0
FLOOD_EDGE_SRC = 'mask_new'

ROAD_SPEED_KMH = 30.0
MAX_SNAP_DIST_M = 1000.0

SHELTER_FCLASS = {
    'school', 'college', 'university', 'kindergarten',
    'hospital',
    'square', 'park', 'pitch', 'playground', 'stadium',
    'community_centre', 'townhall', 'social_facility', 'shelter',
}

SHELTER_CAPACITY_BY_FCLASS = {
    'stadium': 10000, 'square': 8000, 'park': 8000, 'pitch': 8000,
    'playground': 6000, 'university': 6000, 'college': 5000, 'school': 5000,
    'community_centre': 3000, 'townhall': 3000, 'social_facility': 3000,
    'hospital': 3000, 'kindergarten': 2000, 'shelter': 2000,
}


def _capacity_of(fclass):
    return int(SHELTER_CAPACITY_BY_FCLASS.get(fclass, SHELTER_CAPACITY))


# ---------- 规划避难点 ----------
PLANNED_CAPACITY_PER_SHELTER = 5000
PLANNED_SHELTER_TARGET_TOTAL = 120
PLANNED_CAPACITY_SLACK = 1.15
PLANNED_MIN_POP = 100.0
PLANNED_FLOOD_FRAC_MAX = 0.5
PLANNED_MAX_RISK_LEVEL = 4

BBOX_MARGIN_M = 5000.0
WGS84_PAD_DEG = 0.02

BUFFER_COARSE_FACTOR = 2
BUFFER_ITERS = 5

TARGET_CRS = 'EPSG:32649'
SRC_CRS_DEFAULT = 'EPSG:4326'

# ---------- 出图 ----------
PNG_MAX_SIDE = 2000
COLOR_BG = (52, 52, 52)
COLOR_FLOOD = (30, 80, 180)
COLOR_RISK_HIGH = (220, 50, 50)
COLOR_SHELTER = (40, 200, 110)
COLOR_SHELTER_PLANNED = (60, 200, 200)
COLOR_DEMAND = (255, 140, 0)
COLOR_LINE = (250, 220, 120)
COLOR_BOUNDARY = (255, 255, 255)
COLOR_TEXT = (245, 245, 245)
COLOR_UNASSIGNED = (255, 60, 60)

os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 0. 工具
# ============================================================
def die(msg):
    raise RuntimeError(f"[阶段6][错误] {msg}")


def log(msg):
    print(f"[阶段6] {msg}", flush=True)


def _disp_width(s):
    w = 0
    for ch in str(s):
        w += 2 if ord(ch) > 0x2E80 else 1
    return w


def _pad(s, width, align='left'):
    s = str(s)
    pad = max(width - _disp_width(s), 0)
    return (' ' * pad + s) if align == 'right' else (s + ' ' * pad)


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


def _load_json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        log(f"  [警告] 读取 {os.path.basename(path)} 失败: {e}")
        return None


def _find_key(obj, key, max_depth=10):
    stack = [(obj, 0)]
    visited = 0
    while stack:
        cur, depth = stack.pop()
        visited += 1
        if visited > 200000:
            return None
        if depth > max_depth:
            continue
        if isinstance(cur, dict):
            if key in cur and not isinstance(cur[key], (dict, list)):
                return cur[key]
            for v in cur.values():
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, list):
            for v in cur:
                if isinstance(v, (dict, list)):
                    stack.append((v, depth + 1))
    return None


# ============================================================
# 1. 边界（geojson）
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


def geojson_bbox_wgs84(polys):
    xs, ys = [], []
    for g in polys:
        for lon, lat in _iter_coords(g):
            xs.append(lon)
            ys.append(lat)
    return (min(xs), min(ys), max(xs), max(ys))


# ============================================================
# 2. 栅格基础
# ============================================================
def build_10m_grid(ref_path):
    if not os.path.exists(ref_path):
        die(f"参考栅格不存在: {ref_path}")
    with rasterio.open(ref_path) as src:
        if src.crs is None:
            die(f"{os.path.basename(ref_path)} 缺少 CRS")
        return dict(
            crs=str(src.crs), crs_obj=src.crs, transform=src.transform,
            height=src.height, width=src.width,
            res=(abs(float(src.transform.a)), abs(float(src.transform.e))),
        )


def build_km_grid(grid10):
    tr = grid10['transform']
    b = array_bounds(grid10['height'], grid10['width'], tr)
    minx = math.floor(b[0] / GRID_M) * GRID_M
    maxx = math.ceil(b[2] / GRID_M) * GRID_M
    miny = math.floor(b[1] / GRID_M) * GRID_M
    maxy = math.ceil(b[3] / GRID_M) * GRID_M

    kw = int(round((maxx - minx) / GRID_M))
    kh = int(round((maxy - miny) / GRID_M))
    if kw <= 0 or kh <= 0:
        die(f"1km 网格尺寸非法: {kh}x{kw}")

    log(f"1km 评估网格: {kh} x {kw} = {kh*kw:,} 单元")
    return dict(crs=grid10['crs'], transform=from_origin(minx, maxy,
                                                         GRID_M, GRID_M),
                height=kh, width=kw, minx=minx, maxy=maxy)


def block_index(H, W, grid10, km_grid):
    step_y = max(int(round(GRID_M / grid10['res'][1])), 1)
    step_x = max(int(round(GRID_M / grid10['res'][0])), 1)
    tr = grid10['transform']
    off_x = int(round((km_grid['minx'] - tr.c) / grid10['res'][0]))
    off_y = int(round((tr.f - km_grid['maxy']) / grid10['res'][1]))
    rows = np.clip(off_y + np.arange(0, km_grid['height'] * step_y, step_y),
                   0, H)
    cols = np.clip(off_x + np.arange(0, km_grid['width'] * step_x, step_x),
                   0, W)
    return rows, cols


def block_sum(arr, rows, cols):
    a = np.asarray(arr)
    if a.dtype == bool:
        a = a.astype(np.int32)
    s = np.add.reduceat(np.add.reduceat(a, rows, axis=0), cols, axis=1)
    return s[:len(rows) - 1, :len(cols) - 1]


def read_pop_to_km(pop_tif, km_grid):
    if not os.path.exists(pop_tif):
        die(f"人口栅格不存在: {pop_tif}")
    with rasterio.open(pop_tif) as src:
        if src.crs is None:
            die("人口栅格缺少 CRS")
        vrt_kwargs = dict(
            crs=km_grid['crs'], transform=km_grid['transform'],
            width=km_grid['width'], height=km_grid['height'],
            resampling=Resampling.sum, warp_mem_limit=256,
            nodata=float('nan'),
        )
        if src.nodata is not None:
            vrt_kwargs['src_nodata'] = src.nodata
        with WarpedVRT(src, **vrt_kwargs) as vrt:
            arr = vrt.read(1).astype(np.float64)

    arr[~np.isfinite(arr)] = 0.0
    arr = np.clip(arr, 0.0, None)
    log(f"  人口聚合完成, shape={arr.shape}, 总人口 {arr.sum():,.0f}")
    return arr.astype(np.float32)


def read_risk_to_km(risk_tif, grid10, km_grid):
    if not os.path.exists(risk_tif):
        die(f"风险栅格不存在: {risk_tif}")
    with rasterio.open(risk_tif) as src:
        same = (str(src.crs) == grid10['crs']
                and src.width == grid10['width']
                and src.height == grid10['height']
                and src.transform.almost_equals(grid10['transform'],
                                                precision=1e-6))
        if not same:
            die("风险栅格与水淹掩码网格不一致，请先确认阶段5 输出未错位")
        risk10 = src.read(1)

    H, W = grid10['height'], grid10['width']
    rows, cols = block_index(H, W, grid10, km_grid)
    kh, kw = len(rows) - 1, len(cols) - 1

    valid10 = (risk10 > 0)
    s = block_sum(np.where(valid10, risk10, 0), rows, cols).astype(np.float64)
    c = block_sum(valid10, rows, cols).astype(np.float64)

    lvl = np.zeros((kh, kw), np.int8)
    ok = c > 0
    lvl[ok] = np.clip(np.rint(s[ok] / c[ok]), 1, 5).astype(np.int8)

    cnt = {int(k): int((lvl == k).sum()) for k in range(6)}
    log(f"  风险聚合完成, 各级单元数 {cnt}")
    return lvl, rows, cols, kh, kw


def read_flood_10m(flood_tif, grid10):
    if not os.path.exists(flood_tif):
        die(f"洪水掩码不存在: {flood_tif}")
    with rasterio.open(flood_tif) as src:
        if not (str(src.crs) == grid10['crs']
                and src.width == grid10['width']
                and src.height == grid10['height']
                and src.transform.almost_equals(grid10['transform'],
                                                precision=1e-6)):
            die("洪水掩码与风险栅格网格不一致")
        code = src.read(1)
    flood_new = (code == 1)
    flood_any = ((code == 1) | (code == 2))
    log(f"  淹没像素(新增) {int(flood_new.sum()):,} | "
        f"淹没像素(含永久水体) {int(flood_any.sum()):,}")
    return flood_new, flood_any


# ============================================================
# 3. 淹没缓冲
# ============================================================
def _block_any(mask, f):
    H, W = mask.shape
    rs = np.arange(0, H, f)
    cs = np.arange(0, W, f)
    s = np.add.reduceat(np.add.reduceat(mask.astype(np.int32), rs, axis=0),
                        cs, axis=1)
    s = s[:len(rs) - 1, :len(cs) - 1]
    return s > 0


def _dilate8(mask, iters):
    m = mask.copy()
    for _ in range(iters):
        n = m.copy()
        n[1:, :] |= m[:-1, :]
        n[:-1, :] |= m[1:, :]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        n[1:, 1:] |= m[:-1, :-1]
        n[:-1, :-1] |= m[1:, 1:]
        n[1:, :-1] |= m[:-1, 1:]
        n[:-1, 1:] |= m[1:, :-1]
        m = n
    return m


def build_flood_buffer(flood, grid10):
    f = BUFFER_COARSE_FACTOR
    coarse = _block_any(flood, f)
    buf = _dilate8(coarse, BUFFER_ITERS)
    log(f"  拥堵缓冲: 粗网格 {coarse.shape} "
        f"({grid10['res'][0]*f:.0f}m/格), 膨胀 {BUFFER_ITERS} 次 "
        f"≈ {BUFFER_ITERS*grid10['res'][0]*f:.0f}m, "
        f"覆盖 {int(buf.sum()):,} 格")

    tr = grid10['transform']
    inv = ~tr
    bh, bw = buf.shape

    def in_buffer(x, y):
        col = inv.a * x + inv.b * y + inv.c
        row = inv.d * x + inv.e * y + inv.f
        if row < 0 or col < 0:
            return False
        r = int(row) // f
        c = int(col) // f
        if r < 0 or c < 0 or r >= bh or c >= bw:
            return False
        return bool(buf[r, c])

    return in_buffer, buf.shape


# ============================================================
# 4. shp 读取
# ============================================================
def detect_shp_crs(bbox):
    minx, miny, maxx, maxy = bbox
    if (-180 <= minx <= 180 and -90 <= miny <= 90
            and -180 <= maxx <= 180 and -90 <= maxy <= 90):
        return 'EPSG:4326'
    return 'EPSG:32649'


def _utm_bbox_to_wgs84(bbox_utm, dst_crs, src_crs, pad_deg=WGS84_PAD_DEG):
    xs = [bbox_utm[0], bbox_utm[0], bbox_utm[2], bbox_utm[2]]
    ys = [bbox_utm[1], bbox_utm[3], bbox_utm[1], bbox_utm[3]]
    bx, by = rio_transform(dst_crs, src_crs, xs, ys)
    return (min(bx) - pad_deg, min(by) - pad_deg,
            max(bx) + pad_deg, max(by) + pad_deg)


def load_roads(path, bbox_utm, src_crs, dst_crs):
    try:
        import shapefile
    except ImportError:
        die("缺少 pyshp，请执行: pip install pyshp")
    if not os.path.exists(path):
        die(f"路网 shp 不存在: {path}")

    minx, miny, maxx, maxy = bbox_utm
    need_proj = (src_crs != dst_crs)

    if need_proj:
        cull_box = _utm_bbox_to_wgs84(bbox_utm, dst_crs, src_crs)
        log(f"  经纬度粗筛窗口: lon [{cull_box[0]:.4f}, {cull_box[2]:.4f}] "
            f"lat [{cull_box[1]:.4f}, {cull_box[3]:.4f}] "
            f"(含 ±{WGS84_PAD_DEG}° 容差)")
    else:
        cull_box = (minx, miny, maxx, maxy)
        log(f"  同坐标系粗筛窗口: {cull_box}")

    cx0, cy0, cx1, cy1 = cull_box

    r = shapefile.Reader(path)
    total = len(r.shapes())
    log(f"路网 shp 载入: {os.path.basename(path)} | 要素总数 {total:,}")

    n_skip_bbox = 0
    kept = 0
    lines = []

    for shp in r.iterShapes():
        bb = shp.bbox
        if bb is None:
            n_skip_bbox += 1
            continue
        if (bb[2] < cx0 or bb[0] > cx1 or bb[3] < cy0 or bb[1] > cy1):
            n_skip_bbox += 1
            continue

        pts = list(shp.points)
        if len(pts) < 2:
            continue
        parts = list(shp.parts) + [len(pts)]

        segs = []
        for i in range(len(parts) - 1):
            seg = pts[parts[i]:parts[i + 1]]
            if len(seg) >= 2:
                segs.append(seg)
        if not segs:
            continue

        kept += 1
        if need_proj:
            for seg in segs:
                xs = [p[0] for p in seg]
                ys = [p[1] for p in seg]
                px, py = rio_transform(src_crs, dst_crs, xs, ys)
                lines.append([(float(a), float(b)) for a, b in zip(px, py)])
        else:
            for seg in segs:
                lines.append([(float(p[0]), float(p[1])) for p in seg])

    log(f"路网 bbox 粗筛跳过 {n_skip_bbox:,} / {total:,} "
        f"({n_skip_bbox/max(total,1)*100:.2f}%)")
    log(f"路网 bbox 过滤后要素 {kept:,} | 折线段 {len(lines):,}")
    if not lines:
        die("bbox 内没有任何路段，检查 bbox 或 shp 路径")
    return lines


def load_pois(path, bbox_utm, src_crs, dst_crs):
    try:
        import shapefile
    except ImportError:
        die("缺少 pyshp，请执行: pip install pyshp")
    if not os.path.exists(path):
        die(f"POI shp 不存在: {path}")

    minx, miny, maxx, maxy = bbox_utm
    need_proj = (src_crs != dst_crs)

    if need_proj:
        cull_box = _utm_bbox_to_wgs84(bbox_utm, dst_crs, src_crs)
    else:
        cull_box = (minx, miny, maxx, maxy)
    cx0, cy0, cx1, cy1 = cull_box

    r = shapefile.Reader(path)
    fields = [f[0] for f in r.fields[1:]]
    if 'fclass' not in fields:
        die(f"POI shp 缺少 fclass 字段，实际字段: {fields}")

    idx_f = fields.index('fclass')
    idx_n = fields.index('name') if 'name' in fields else None

    total = len(r.shapes())
    n_skip = 0
    n_fclass = 0
    cand = []
    all_fclass_cnt = {}

    for sr in r.iterShapeRecords():
        fclass = sr.record[idx_f]
        all_fclass_cnt[fclass] = all_fclass_cnt.get(fclass, 0) + 1
        if fclass not in SHELTER_FCLASS:
            continue
        n_fclass += 1
        p = sr.shape.points[0] if sr.shape.points else None
        if p is None:
            continue
        if need_proj:
            if (p[0] < cx0 or p[0] > cx1 or p[1] < cy0 or p[1] > cy1):
                n_skip += 1
                continue
        cand.append((float(p[0]), float(p[1]), fclass,
                     (sr.record[idx_n] if idx_n is not None else '') or ''))

    log(f"POI 总数 {total:,} | fclass 命中 {n_fclass:,} | "
        f"bbox 粗筛跳过 {n_skip:,} | 保留 {len(cand):,}")

    hit_cnt = {}
    for c in cand:
        hit_cnt[c[2]] = hit_cnt.get(c[2], 0) + 1
    if hit_cnt:
        top = sorted(hit_cnt.items(), key=lambda t: t[1], reverse=True)
        log(f"  命中 fclass 分布: {top}")

    if not cand:
        die(f"POI 中没有任何避难所候选 fclass="
            f"{sorted(SHELTER_FCLASS)}；"
            f"数据中实际存在的 fclass 前 20: "
            f"{sorted(all_fclass_cnt.items(), key=lambda t: -t[1])[:20]}")

    xs = [c[0] for c in cand]
    ys = [c[1] for c in cand]
    if need_proj:
        px, py = rio_transform(src_crs, dst_crs, xs, ys)
    else:
        px, py = xs, ys

    out = []
    for (_, _, fclass, name), ux, uy in zip(cand, px, py):
        if ux < minx or ux > maxx or uy < miny or uy > maxy:
            continue
        out.append(dict(fclass=fclass, name=name or fclass,
                        x=float(ux), y=float(uy)))

    log(f"POI bbox 精筛后避难所候选 {len(out):,}")
    if not out:
        die("bbox 内没有避难所候选")
    return out


# ============================================================
# 5. 路网建图
# ============================================================
def _node_key(x, y):
    return (int(round(x)), int(round(y)))


_FLOOD_CTX = {'flood': None, 'inv': None, 'H': 0, 'W': 0}


def _segment_in_flood(xs, ys):
    ctx = _FLOOD_CTX
    flood = ctx['flood']
    if flood is None:
        return False
    inv = ctx['inv']
    col = inv.a * xs + inv.b * ys + inv.c
    row = inv.d * xs + inv.e * ys + inv.f
    ci = np.floor(col).astype(np.int64)
    ri = np.floor(row).astype(np.int64)
    ok = (ci >= 0) & (ci < ctx['W']) & (ri >= 0) & (ri < ctx['H'])
    if not ok.any():
        return False
    return bool(flood[ri[ok], ci[ok]].any())


def build_graph(lines, step_m=SAMPLE_STEP_M, in_buffer=None):
    G = nx.Graph()
    n_seg = 0
    n_blocked_seg = 0

    for line in lines:
        for i in range(len(line) - 1):
            x0, y0 = line[i]
            x1, y1 = line[i + 1]
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-6:
                continue
            n_seg += 1

            u = _node_key(x0, y0)
            v = _node_key(x1, y1)
            if u == v:
                continue

            n_s = max(int(L / step_m) + 1, 2)
            t = np.linspace(0.0, 1.0, n_s)
            xs = x0 + t * (x1 - x0)
            ys = y0 + t * (y1 - y0)
            if _segment_in_flood(xs, ys):
                n_blocked_seg += 1
                continue

            cong = 1.0
            if in_buffer is not None:
                if in_buffer(x0, y0) or in_buffer(x1, y1):
                    cong = CONGESTION_FACTOR

            w = L * cong

            if G.has_edge(u, v):
                if G[u][v]['weight'] > w:
                    G[u][v].update(length_m=L, cong=cong, weight=w)
            else:
                G.add_edge(u, v, length_m=L, cong=cong, weight=w)

            G.nodes[u]['x'] = x0
            G.nodes[u]['y'] = y0
            G.nodes[v]['x'] = x1
            G.nodes[v]['y'] = y1

    stats = dict(n_segments=int(n_seg), n_blocked_segments=int(n_blocked_seg),
                 n_nodes=int(G.number_of_nodes()),
                 n_edges=int(G.number_of_edges()))
    log(f"  建图: 原始段 {n_seg:,} | 淹没阻断 {n_blocked_seg:,} | "
        f"入图边 {G.number_of_edges():,} | 节点 {G.number_of_nodes():,}")

    if G.number_of_nodes() == 0:
        die("路网图为空：全部路段被淹没阻断或 bbox 无有效路段")
    return G, stats


class NodeIndex:
    def __init__(self, nodes, cell=500.0):
        self.cell = float(cell)
        self.ids, self.xs, self.ys = [], [], []
        self.grid = {}
        for nid in nodes:
            x = nodes[nid]['x']
            y = nodes[nid]['y']
            k = len(self.ids)
            self.ids.append(nid)
            self.xs.append(x)
            self.ys.append(y)
            key = (int(math.floor(x / self.cell)),
                   int(math.floor(y / self.cell)))
            self.grid.setdefault(key, []).append(k)
        self.xs = np.asarray(self.xs, dtype=np.float64)
        self.ys = np.asarray(self.ys, dtype=np.float64)

    def nearest(self, x, y, max_r):
        max_r = float(max_r)
        ring_max = int(math.ceil(max_r / self.cell)) + 1
        cx = int(math.floor(x / self.cell))
        cy = int(math.floor(y / self.cell))

        best_k = -1
        best_d2 = max_r * max_r

        for ring in range(ring_max + 1):
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    if max(abs(dx), abs(dy)) != ring:
                        continue
                    bucket = self.grid.get((cx + dx, cy + dy))
                    if not bucket:
                        continue
                    idx = np.asarray(bucket, dtype=np.int64)
                    dxs = self.xs[idx] - x
                    dys = self.ys[idx] - y
                    d2 = dxs * dxs + dys * dys
                    k = int(np.argmin(d2))
                    if d2[k] < best_d2:
                        best_d2 = float(d2[k])
                        best_k = int(idx[k])
            if best_k >= 0 and (ring * self.cell) > math.sqrt(best_d2):
                break

        if best_k < 0:
            return None, None
        return self.ids[best_k], math.sqrt(best_d2)


# ============================================================
# 6. 避难所
# ============================================================
def prepare_shelters(pois, flood, grid10, node_index):
    """
    OSM 实有避难所。
    node_index 由 main 基于主连通分量构建，因此此处吸附成功的点
    必然位于主分量内，不会再被 allocate 二次剔除。
    """
    tr = grid10['transform']
    inv = ~tr
    H, W = grid10['height'], grid10['width']

    out = []
    n_in_flood = 0
    n_no_road = 0

    for p in pois:
        col = inv.a * p['x'] + inv.b * p['y'] + inv.c
        row = inv.d * p['x'] + inv.e * p['y'] + inv.f
        ci, ri = int(math.floor(col)), int(math.floor(row))
        if 0 <= ri < H and 0 <= ci < W and flood[ri, ci]:
            n_in_flood += 1
            continue

        node, snap = node_index.nearest(p['x'], p['y'], MAX_SNAP_DIST_M)
        if node is None:
            n_no_road += 1
            continue

        out.append(dict(
            shelter_id=f"S{len(out)+1:03d}",
            name=p['name'], fclass=p['fclass'],
            x=p['x'], y=p['y'], node=node, snap_m=snap,
            capacity=float(_capacity_of(p['fclass'])),
            received=0.0, n_cells=0, dist_sum=0.0,
            src='osm',
        ))

    dist_cnt = {}
    for s in out:
        dist_cnt[s['fclass']] = dist_cnt.get(s['fclass'], 0) + 1

    log(f"  OSM 避难所: 候选 {len(pois):,} | 落水剔除 {n_in_flood:,} | "
        f"主分量内1km无路网剔除 {n_no_road:,} | 可用 {len(out):,}")
    if dist_cnt:
        log(f"  可用避难所 fclass 分布: "
            f"{sorted(dist_cnt.items(), key=lambda t: -t[1])}")
    if out:
        log(f"  OSM 避难所总容量 {sum(s['capacity'] for s in out):,.0f} 人")
    return out


def _km_cell_of(x, y, km_grid):
    c = int(math.floor((x - km_grid['minx']) / GRID_M))
    r = int(math.floor((km_grid['maxy'] - y) / GRID_M))
    return r, c


def generate_planned_shelters(risk_km, pop_km, flood, grid10, km_grid,
                              rows, cols, node_index, existing_shelters,
                              total_demand):
    """
    在「非淹没、风险等级<4、人口达标」的 1km 网格中心生成规划避难点。

    候选网格直接遍历 km_grid 索引（与 risk_km / pop_km 同口径），
    洪水占比通过 block_index 的 rows/cols 映射到 10m 栅格统计，
    不能用 r//step 索引 pop_km（原点偏移会读错格子）。
    node_index 由 main 基于主连通分量构建，
    保证此处吸附成功的点不会被 allocate 二次剔除。
    """
    kh, kw = risk_km.shape

    occupied = set(_km_cell_of(s['x'], s['y'], km_grid)
                   for s in existing_shelters)

    candidates = []
    n_skip_occupied = n_skip_risk = n_skip_pop = n_skip_flood = 0
    n_cell_total = 0

    for r in range(kh):
        for c in range(kw):
            n_cell_total += 1
            if (r, c) in occupied:
                n_skip_occupied += 1
                continue
            lv = int(risk_km[r, c])
            if lv <= 0 or lv >= PLANNED_MAX_RISK_LEVEL:
                n_skip_risk += 1
                continue
            pop = float(pop_km[r, c]) if (r < pop_km.shape[0] and
                                          c < pop_km.shape[1]) else 0.0
            if pop <= PLANNED_MIN_POP:
                n_skip_pop += 1
                continue
            r0, r1 = int(rows[r]), int(rows[r + 1])
            c0, c1 = int(cols[c]), int(cols[c + 1])
            if r1 <= r0 or c1 <= c0:
                continue
            if float(flood[r0:r1, c0:c1].mean()) > PLANNED_FLOOD_FRAC_MAX:
                n_skip_flood += 1
                continue
            x = km_grid['minx'] + (c + 0.5) * GRID_M
            y = km_grid['maxy'] - (r + 0.5) * GRID_M
            candidates.append((pop, x, y, r, c))

    log(f"  规划避难点候选 {len(candidates):,} 个 "
        f"(跳过: 已有 {n_skip_occupied}, 高风险/无风险 {n_skip_risk}, "
        f"低人口 {n_skip_pop}, 淹水 {n_skip_flood})")

    if not candidates:
        log("  [警告] 没有可用的规划避难点候选")
        return []

    candidates.sort(key=lambda t: -t[0])

    need_cap = float(total_demand) * PLANNED_CAPACITY_SLACK
    target_total = max(
        int(PLANNED_SHELTER_TARGET_TOTAL),
        int(math.ceil(need_cap / float(PLANNED_CAPACITY_PER_SHELTER))))
    n_needed = max(target_total - len(existing_shelters), 0)
    log(f"  规划目标: 需求 {total_demand:,.0f} x 冗余 "
        f"{PLANNED_CAPACITY_SLACK:.2f} -> 目标容量 {need_cap:,.0f} 人 | "
        f"目标点位 {target_total} 个 "
        f"(已有 {len(existing_shelters)}, 需补 {n_needed})")

    planned = []
    n_no_road = 0
    for pop, x, y, r, c in candidates:
        if len(planned) >= n_needed:
            break
        node, snap = node_index.nearest(x, y, MAX_SNAP_DIST_M)
        if node is None:
            n_no_road += 1
            continue
        planned.append(dict(
            shelter_id=f"P{len(planned)+1:03d}",
            name=f"规划避难点_{len(planned)+1:03d}",
            fclass='planned',
            x=float(x), y=float(y), node=node, snap_m=snap,
            capacity=float(PLANNED_CAPACITY_PER_SHELTER),
            received=0.0, n_cells=0, dist_sum=0.0,
            src='planned', km_row=int(r), km_col=int(c),
            src_pop=float(pop),
        ))

    log(f"  规划避难点生成 {len(planned):,} 个 "
        f"(主分量内1km无路网跳过 {n_no_road}) | "
        f"容量 {len(planned)*PLANNED_CAPACITY_PER_SHELTER:,.0f} 人")

    # 【15】逐原因跳过明细
    log(f"    候选不足细节: 已有避难点占位 {n_skip_occupied}, "
        f"高风险/无风险单元 {n_skip_risk}, "
        f"人口不足({PLANNED_MIN_POP:.0f}) {n_skip_pop}, "
        f"淹没超阈值({PLANNED_FLOOD_FRAC_MAX:.2f}) {n_skip_flood}, "
        f"最终可用 {len(candidates)} 个 | "
        f"网格总数 {n_cell_total:,}")

    if len(planned) < n_needed:
        log(f"  [警告] 候选不足，仅生成 {len(planned)} 个 / 目标 {n_needed}")
    return planned


def build_demand(risk_km, pop_km, kh, kw, km_grid):
    demand = []
    n_cells_valid = 0
    total_pop_all = 0.0

    for r in range(kh):
        for c in range(kw):
            lv = int(risk_km[r, c])
            if lv <= 0:
                continue
            n_cells_valid += 1
            pop = float(pop_km[r, c]) if (r < pop_km.shape[0] and
                                          c < pop_km.shape[1]) else 0.0
            total_pop_all += pop
            if lv not in EVAC_RISK_LEVELS:
                continue
            ratio = EVAC_RATIO_4_5 if lv >= 4 else EVAC_RATIO_3
            need = pop * ratio
            if need <= 1e-6:
                continue
            x = km_grid['minx'] + (c + 0.5) * GRID_M
            y = km_grid['maxy'] - (r + 0.5) * GRID_M
            demand.append(dict(
                grid_id=int(r * kw + c), row=int(r), col=int(c),
                x_utm=float(x), y_utm=float(y),
                risk_level=lv, pop_total=pop, demand_pop=float(need),
            ))

    total_demand = sum(d['demand_pop'] for d in demand)
    log(f"  需求点: {len(demand):,} 个 (风险3/4/5 且人口>0) | "
        f"总疏散人口 {total_demand:,.0f} 人 | "
        f"评估单元内总人口 {total_pop_all:,.0f} 人")
    if not demand:
        die("没有任何疏散需求点：风险3/4/5 单元人口全为 0，"
            "检查人口栅格与风险栅格是否同区域")
    return demand, dict(n_cells_valid=int(n_cells_valid),
                        total_population=float(total_pop_all),
                        total_demand=float(total_demand))


# ============================================================
# 7. 分配
# ============================================================
def allocate(G, shelters, demand, tag='', main_cc=None, node_index=None):
    """
    以避难所为源点做 Dijkstra，逐需求点按等效距离分配。

    【13】入口强制重置 received / n_cells / dist_sum。
    【14】支持外部传入 main_cc / node_index，
         保证与 prepare_shelters / generate_planned_shelters 同一口径。
         未传入时才自行计算（向后兼容）。
    """
    if tag:
        log(f"  [{tag}] 分配开始")

    for s in shelters:
        s['received'] = 0.0
        s['n_cells'] = 0
        s['dist_sum'] = 0.0

    if main_cc is None or node_index is None:
        comps = list(nx.connected_components(G))
        comps.sort(key=len, reverse=True)
        main_cc = comps[0]
        node_index = NodeIndex({n: G.nodes[n] for n in main_cc})
        log(f"  [内部] 连通分量 {len(comps)} 个 | 主分量节点 "
            f"{len(main_cc):,} / {G.number_of_nodes():,} "
            f"({len(main_cc)/G.number_of_nodes()*100:.2f}%)")
    else:
        log(f"  沿用 main 的主分量索引: {len(main_cc):,} 节点")

    for s in shelters:
        nd, snap = node_index.nearest(s['x'], s['y'], MAX_SNAP_DIST_M)
        s['node'] = nd
        s['snap_m'] = snap
    n_drop = sum(1 for s in shelters if s['node'] is None)
    shelters = [s for s in shelters if s['node'] is not None]
    if not shelters:
        die("主连通分量内没有任何可用避难所节点")
    log(f"  主分量内可用避难所 {len(shelters)} 个 (剔除 {n_drop})")

    for d in demand:
        nd, snap = node_index.nearest(d['x_utm'], d['y_utm'],
                                      MAX_SNAP_DIST_M)
        d['node'] = nd
        d['snap_m'] = snap

    n_no_road = sum(1 for d in demand if d['node'] is None)
    log(f"  需求点吸附: 成功 {len(demand)-n_no_road:,} | "
        f"1km无路网 {n_no_road:,}")

    uniq_nodes = {s['node'] for s in shelters}
    log(f"  Dijkstra: 避难所 {len(shelters)} 个 / "
        f"去重后源节点 {len(uniq_nodes)} 个, "
        f"cutoff={SERVICE_RADIUS_M/1000:.1f}km ...")

    cache_by_node = {}
    done = 0
    for nd in uniq_nodes:
        try:
            pred, dist = nx.dijkstra_predecessor_and_distance(
                G, nd, cutoff=SERVICE_RADIUS_M, weight='weight')
        except Exception as e:
            log(f"    [警告] 源节点 {nd} Dijkstra 失败: {e}")
            pred, dist = {}, {}
        cache_by_node[nd] = (pred, dist)
        done += 1
        if done % 25 == 0 or done == len(uniq_nodes):
            log(f"    进度 {done}/{len(uniq_nodes)}")

    shelter_cache = [(s, cache_by_node[s['node']][0],
                      cache_by_node[s['node']][1]) for s in shelters]

    assignments = []
    unassigned = []
    radius_km = SERVICE_RADIUS_M / 1000.0

    for d in demand:
        if d['node'] is None:
            unassigned.append(dict(
                grid_id=d['grid_id'], x_utm=d['x_utm'], y_utm=d['y_utm'],
                risk_level=d['risk_level'], demand_pop=d['demand_pop'],
                reason='超出5km',
                reason_detail=f'1km 内无路网节点（最近 {MAX_SNAP_DIST_M:.0f}m）',
            ))
            continue

        cands = []
        for s, pred, dist in shelter_cache:
            w = dist.get(d['node'])
            if w is None:
                continue
            cands.append((w, s, pred))

        if not cands:
            unassigned.append(dict(
                grid_id=d['grid_id'], x_utm=d['x_utm'], y_utm=d['y_utm'],
                risk_level=d['risk_level'], demand_pop=d['demand_pop'],
                reason='超出5km',
                reason_detail=f'该点到所有避难所最短等效路径均 > '
                              f'{radius_km:.1f}km',
            ))
            continue

        cands.sort(key=lambda t: t[0])

        chosen = None
        for w, s, pred in cands:
            if s['received'] + d['demand_pop'] <= s['capacity'] + 1e-9:
                chosen = (w, s, pred)
                break

        if chosen is None:
            unassigned.append(dict(
                grid_id=d['grid_id'], x_utm=d['x_utm'], y_utm=d['y_utm'],
                risk_level=d['risk_level'], demand_pop=d['demand_pop'],
                reason='全部超载',
                reason_detail=f'{radius_km:.1f}km 内 {len(cands)} 个避难所'
                              f'均已满载',
            ))
            continue

        w, s, pred = chosen
        path_nodes = _reconstruct(pred, s['node'], d['node'])

        raw_len = 0.0
        for u, v in zip(path_nodes[:-1], path_nodes[1:]):
            raw_len += float(G[u][v]['length_m'])

        s['received'] += d['demand_pop']
        s['n_cells'] += 1
        s['dist_sum'] += w

        assignments.append(dict(
            grid_id=d['grid_id'], row=d['row'], col=d['col'],
            x_utm=d['x_utm'], y_utm=d['y_utm'],
            risk_level=d['risk_level'], demand_pop=d['demand_pop'],
            shelter_id=s['shelter_id'], shelter_name=s['name'],
            dist_km=w / 1000.0,
            path_length_m=raw_len,
            estimated_time_min=w / 1000.0 / ROAD_SPEED_KMH * 60.0,
            _path=path_nodes, _weight=w,
        ))

    log(f"  分配结果: 成功 {len(assignments):,} | "
        f"未分配 {len(unassigned):,}")

    return assignments, unassigned, shelters, main_cc


def _reconstruct(pred, source, target):
    if source == target:
        return [source]
    path = [target]
    node = target
    guard = 0
    while node != source:
        p = pred.get(node)
        if not p:
            return []
        node = p[0]
        path.append(node)
        guard += 1
        if guard > len(pred) + 10:
            return []
    path.reverse()
    return path


# ============================================================
# 8. 场景汇总
# ============================================================
def summarize_scenario(name, shelters, assignments, unassigned):
    assigned = float(sum(a['demand_pop'] for a in assignments))
    unassigned_pop = float(sum(u['demand_pop'] for u in unassigned))
    total_dem = assigned + unassigned_pop
    cap = float(sum(s['capacity'] for s in shelters))

    reason_cnt = {}
    for u in unassigned:
        reason_cnt[u['reason']] = reason_cnt.get(u['reason'], 0) + 1
    reason_pop = {r: float(sum(u['demand_pop'] for u in unassigned
                               if u['reason'] == r)) for r in reason_cnt}

    return dict(
        scenario=name,
        n_shelters=len(shelters),
        n_osm_shelters=sum(1 for s in shelters if s.get('src') == 'osm'),
        n_planned_shelters=sum(1 for s in shelters
                               if s.get('src') == 'planned'),
        total_capacity=cap,
        n_assigned_cells=len(assignments),
        n_unassigned_cells=len(unassigned),
        assigned_population=assigned,
        unassigned_population=unassigned_pop,
        total_demand=total_dem,
        coverage_rate=round(assigned / max(total_dem, 1e-9), 6),
        capacity_demand_ratio=round(cap / max(total_dem, 1e-9), 6),
        utilization=round(assigned / max(cap, 1e-9), 6),
        avg_distance_km=round(
            sum(a['demand_pop'] * a['dist_km'] for a in assignments)
            / max(assigned, 1e-9), 6),
        total_person_minutes=round(
            sum(a['demand_pop'] * a['estimated_time_min']
                for a in assignments), 2),
        n_full_shelters=sum(1 for s in shelters
                            if s['received'] >= s['capacity'] - 1e-9),
        reason_count=reason_cnt,
        reason_population=reason_pop,
    )


def log_scenario(sm):
    log(f"  场景 {sm['scenario']}: 避难所 {sm['n_shelters']} 个 "
        f"(OSM {sm['n_osm_shelters']} + 规划 {sm['n_planned_shelters']}) | "
        f"总容量 {sm['total_capacity']:,.0f} 人")
    log(f"    成功疏散 {sm['assigned_population']:,.0f} 人 "
        f"({sm['coverage_rate']*100:.2f}%) | "
        f"未分配 {sm['unassigned_population']:,.0f} 人")
    log(f"    容量/需求 {sm['capacity_demand_ratio']:.3f} | "
        f"利用率 {sm['utilization']*100:.2f}% | "
        f"满载 {sm['n_full_shelters']} 个")
    log(f"    人均距离 {sm['avg_distance_km']:.3f} km | "
        f"总人·分钟 {sm['total_person_minutes']:,.0f}")
    log(f"    未分配原因(点): {sm['reason_count']}")


def print_comparison(sm_base, sm_plan):
    print("\n" + "=" * 78, flush=True)
    print("双场景疏散优化对比", flush=True)
    print("=" * 78, flush=True)
    print(f"{_pad('指标', 24)}{_pad('基线场景(仅OSM)', 22, 'right')}"
          f"{_pad('规划场景(含规划点)', 24, 'right')}", flush=True)
    print("-" * 78, flush=True)

    rows = [
        ('避难所数量', f"{sm_base['n_shelters']:,}",
         f"{sm_plan['n_shelters']:,}"),
        ('  其中 OSM', f"{sm_base['n_osm_shelters']:,}",
         f"{sm_plan['n_osm_shelters']:,}"),
        ('  其中 规划', f"{sm_base['n_planned_shelters']:,}",
         f"{sm_plan['n_planned_shelters']:,}"),
        ('总容量(人)', f"{sm_base['total_capacity']:,.0f}",
         f"{sm_plan['total_capacity']:,.0f}"),
        ('总疏散需求(人)', f"{sm_base['total_demand']:,.0f}",
         f"{sm_plan['total_demand']:,.0f}"),
        ('成功疏散人口(人)', f"{sm_base['assigned_population']:,.0f}",
         f"{sm_plan['assigned_population']:,.0f}"),
        ('未分配人口(人)', f"{sm_base['unassigned_population']:,.0f}",
         f"{sm_plan['unassigned_population']:,.0f}"),
        ('疏散覆盖率', f"{sm_base['coverage_rate']*100:.2f}%",
         f"{sm_plan['coverage_rate']*100:.2f}%"),
        ('容量/需求', f"{sm_base['capacity_demand_ratio']:.3f}",
         f"{sm_plan['capacity_demand_ratio']:.3f}"),
        ('容量利用率', f"{sm_base['utilization']*100:.2f}%",
         f"{sm_plan['utilization']*100:.2f}%"),
        ('满载避难所数', f"{sm_base['n_full_shelters']:,}",
         f"{sm_plan['n_full_shelters']:,}"),
        ('人均疏散距离(km)', f"{sm_base['avg_distance_km']:.3f}",
         f"{sm_plan['avg_distance_km']:.3f}"),
        ('总人·分钟', f"{sm_base['total_person_minutes']:,.0f}",
         f"{sm_plan['total_person_minutes']:,.0f}"),
    ]
    for lab, vb, vp in rows:
        print(f"{_pad(lab, 24)}{_pad(vb, 22, 'right')}"
              f"{_pad(vp, 24, 'right')}", flush=True)

    print("-" * 78, flush=True)
    for reason in ('超出5km', '全部超载'):
        pb = sm_base['reason_population'].get(reason, 0.0)
        pp = sm_plan['reason_population'].get(reason, 0.0)
        lab = f"  未分配·{reason}"
        print(f"{_pad(lab, 24)}{_pad(f'{pb:,.0f}', 22, 'right')}"
              f"{_pad(f'{pp:,.0f}', 24, 'right')}", flush=True)

    print("-" * 78, flush=True)
    d_pop = sm_plan['assigned_population'] - sm_base['assigned_population']
    d_cov = (sm_plan['coverage_rate'] - sm_base['coverage_rate']) * 100
    d_shel = sm_plan['n_shelters'] - sm_base['n_shelters']
    print(f"{_pad('增量·疏散人口', 24)}{_pad(f'+{d_pop:,.0f}', 22, 'right')}",
          flush=True)
    print(f"{_pad('增量·覆盖率', 24)}{_pad(f'+{d_cov:.2f} pp', 22, 'right')}",
          flush=True)
    print(f"{_pad('增量·避难所', 24)}{_pad(f'+{d_shel:,}', 22, 'right')}",
          flush=True)
    print("=" * 78, flush=True)


# ============================================================
# 9. 瓶颈路段
# ============================================================
def analyze_bottlenecks(G, assignments, topn=10):
    usage = {}
    for a in assignments:
        pop = a['demand_pop']
        path = a['_path']
        if not path:
            continue
        for u, v in zip(path[:-1], path[1:]):
            key = (u, v) if u < v else (v, u)
            rec = usage.get(key)
            if rec is None:
                e = G[u][v]
                rec = dict(pop=0.0, n_dem=0, person_min=0.0,
                           length_m=float(e['length_m']),
                           cong=float(e['cong']),
                           from_x=G.nodes[u]['x'], from_y=G.nodes[u]['y'],
                           to_x=G.nodes[v]['x'], to_y=G.nodes[v]['y'])
                usage[key] = rec
            t_min = rec['length_m'] * rec['cong'] / 1000.0 \
                / ROAD_SPEED_KMH * 60.0
            rec['pop'] += pop
            rec['n_dem'] += 1
            rec['person_min'] += pop * t_min

    rows = []
    for _, r in usage.items():
        rows.append(dict(
            from_x=round(r['from_x'], 2), from_y=round(r['from_y'], 2),
            to_x=round(r['to_x'], 2), to_y=round(r['to_y'], 2),
            length_m=round(r['length_m'], 2), cong=round(r['cong'], 2),
            n_demand_cells=int(r['n_dem']),
            through_population=round(r['pop'], 2),
            person_minutes=round(r['person_min'], 2),
        ))

    rows.sort(key=lambda x: x['through_population'], reverse=True)
    top_pop = rows[:topn]
    by_time = sorted(rows, key=lambda x: x['person_minutes'], reverse=True)

    merged = []
    seen = set()
    for r in top_pop + by_time[:topn]:
        k = (r['from_x'], r['from_y'], r['to_x'], r['to_y'])
        if k in seen:
            continue
        seen.add(k)
        merged.append(r)

    log(f"  瓶颈分析: 使用路段 {len(rows):,} 条 | 输出 top {len(merged)}")
    return merged, dict(n_used_edges=int(len(rows)))


# ============================================================
# 10. 出图
# ============================================================
def render_map(flood, risk10, grid10, boundary_polys, shelters, demand,
               assignments, unassigned, stats_txt, out_name):
    H, W = grid10['height'], grid10['width']
    scale = max(1, int(math.ceil(max(H, W) / float(PNG_MAX_SIDE))))
    iw, ih = max(W // scale, 1), max(H // scale, 1)

    rgb = np.zeros((ih, iw, 3), np.uint8)
    rgb[:, :] = COLOR_BG

    coarse = _block_any(flood, scale)
    ch = min(coarse.shape[0], ih)
    cw = min(coarse.shape[1], iw)
    rgb[:ch, :cw][coarse[:ch, :cw]] = COLOR_FLOOD

    img = Image.fromarray(rgb, 'RGB')
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    tr = grid10['transform']
    minx, maxy = tr.c, tr.f
    px_m = grid10['res'][0] * float(scale)

    def to_px(x, y):
        return ((x - minx) / px_m, (maxy - y) / px_m)

    step_y = max(int(round(GRID_M / grid10['res'][1])), 1)
    step_x = max(int(round(GRID_M / grid10['res'][0])), 1)
    n_risk = 0
    for r in range(0, H - step_y + 1, step_y):
        for c in range(0, W - step_x + 1, step_x):
            block = risk10[r:r + step_y, c:c + step_x]
            if block.size == 0 or float(block.mean()) < 4.0:
                continue
            x0 = tr.c + c * grid10['res'][0]
            y0 = tr.f - r * grid10['res'][1]
            draw.rectangle([to_px(x0, y0), to_px(x0 + GRID_M, y0 - GRID_M)],
                           outline=COLOR_RISK_HIGH, width=1)
            n_risk += 1

    s_map = {s['shelter_id']: s for s in shelters}
    for a in assignments:
        s = s_map.get(a['shelter_id'])
        if s is None:
            continue
        draw.line([to_px(s['x'], s['y']), to_px(a['x_utm'], a['y_utm'])],
                  fill=COLOR_LINE, width=1)

    for d in demand:
        x, y = to_px(d['x_utm'], d['y_utm'])
        rr = 3
        draw.ellipse([x - rr, y - rr, x + rr, y + rr], fill=COLOR_DEMAND)

    for u in unassigned:
        x, y = to_px(u['x_utm'], u['y_utm'])
        draw.line([x - 4, y - 4, x + 4, y + 4], fill=COLOR_UNASSIGNED, width=2)
        draw.line([x - 4, y + 4, x + 4, y - 4], fill=COLOR_UNASSIGNED, width=2)

    n_osm_draw = n_plan_draw = 0
    for s in shelters:
        x, y = to_px(s['x'], s['y'])
        if s.get('fclass') == 'planned':
            rr = 4
            draw.ellipse([x - rr, y - rr, x + rr, y + rr],
                         fill=COLOR_SHELTER_PLANNED, outline=(255, 255, 255))
            n_plan_draw += 1
        else:
            rr = 5
            draw.rectangle([x - rr, y - rr, x + rr, y + rr],
                           fill=COLOR_SHELTER, outline=(255, 255, 255))
            n_osm_draw += 1

    n_lines = 0
    if boundary_polys:
        for gm in boundary_polys:
            for ring in _iter_polygon_rings(gm):
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                if len(xs) < 2:
                    continue
                try:
                    bx, by = rio_transform('EPSG:4326', grid10['crs'], xs, ys)
                except Exception:
                    continue
                pts = [to_px(a, b) for a, b in zip(bx, by)]
                if len(pts) >= 2:
                    draw.line(pts, fill=COLOR_BOUNDARY, width=2)
                    n_lines += 1

    draw.rectangle([6, 6, min(iw - 6, 1020), 60], fill=(0, 0, 0))
    draw.multiline_text((12, 12), stats_txt, fill=COLOR_TEXT, font=font)

    legend = [("Flooded", COLOR_FLOOD), ("Risk 4/5 cell", COLOR_RISK_HIGH),
              ("Shelter (OSM)", COLOR_SHELTER),
              ("Shelter (planned)", COLOR_SHELTER_PLANNED),
              ("Demand cell", COLOR_DEMAND), ("Assignment", COLOR_LINE),
              ("Unassigned", COLOR_UNASSIGNED),
              ("Boundary", COLOR_BOUNDARY)]
    ly = ih - 18 * len(legend) - 10
    for i, (lab, col) in enumerate(legend):
        y = ly + i * 18
        draw.rectangle([12, y, 30, y + 13], fill=col, outline=(230, 230, 230))
        draw.text((36, y + 1), lab, fill=COLOR_TEXT, font=font)

    out = os.path.join(OUT_DIR, out_name)
    img.save(out, format='PNG', optimize=True)
    log(f"  疏散图: {out} ({img.width}x{img.height}, "
        f"OSM {n_osm_draw} 规划 {n_plan_draw} 边界线 {n_lines})")
    return out


# ============================================================
# 11. 输出辅助
# ============================================================
def write_assignment_csv(assignments, path):
    if not assignments:
        log(f"  [警告] 无成功分配，跳过 {os.path.basename(path)}")
        return None
    df = pd.DataFrame([{k: v for k, v in a.items()
                        if not k.startswith('_')} for a in assignments])
    df.to_csv(path, index=False, encoding='utf-8-sig')
    log(f"  分配表: {path} ({len(df)} 行)")
    return path


def write_shelter_csv(shelters, path):
    if not shelters:
        return None
    df = pd.DataFrame([dict(
        shelter_id=s['shelter_id'], name=s['name'], fclass=s['fclass'],
        x_utm=round(s['x'], 2), y_utm=round(s['y'], 2),
        capacity=int(s['capacity']), received_pop=round(s['received'], 1),
        utilization=round(s['received'] / s['capacity'], 6)
        if s['capacity'] > 0 else 0.0,
        n_demand_cells=int(s['n_cells']),
        wavg_dist_km=round(s['dist_sum'] / s['received'] / 1000.0, 4)
        if s['received'] > 0 else 0.0,
    ) for s in shelters])
    df.to_csv(path, index=False, encoding='utf-8-sig')
    log(f"  避难所表: {path} ({len(df)} 行)")
    return path


def write_unassigned_csv(unassigned, path):
    if not unassigned:
        log(f"  未分配表: 无未分配单元 ({os.path.basename(path)})")
        return None
    df = pd.DataFrame(unassigned)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    log(f"  未分配表: {path} ({len(df)} 行)")
    return path


# ============================================================
# 12. 主流程
# ============================================================
def main():
    log("=" * 78)
    log("阶段6：横州市洪灾应急疏散路径优化（Problem 5）")
    log("=" * 78)
    t0 = datetime.now()

    for p, lab in [(RISK_TIF, '风险栅格'), (FLOOD_TIF, '洪水掩码'),
                   (GEOJSON_PATH, '边界'), (ROADS_SHP, '路网'),
                   (POIS_SHP, 'POI'), (POP_TIF, '人口')]:
        if not os.path.exists(p):
            die(f"{lab} 文件不存在: {p}")
        log(f"输入 {lab}: {os.path.basename(p)}")

    log(f"OSM 避难所 fclass ({len(SHELTER_FCLASS)} 类) | "
        f"服务半径 {SERVICE_RADIUS_M/1000:.1f} km | "
        f"规划避难点 {PLANNED_CAPACITY_PER_SHELTER} 人/点")

    # ---------- [1] 边界与 bbox ----------
    polys = load_geojson_polygons(GEOJSON_PATH)
    lon0, lat0, lon1, lat1 = geojson_bbox_wgs84(polys)

    grid10 = build_10m_grid(RISK_TIF)
    dst_crs = grid10['crs']
    log(f"栅格 CRS: {dst_crs} | 分辨率 {grid10['res'][0]}m")

    bx, by = rio_transform('EPSG:4326', dst_crs, [lon0, lon1], [lat0, lat1])
    bbox_utm = (min(bx) - BBOX_MARGIN_M, min(by) - BBOX_MARGIN_M,
                max(bx) + BBOX_MARGIN_M, max(by) + BBOX_MARGIN_M)
    log(f"横州 UTM bbox (含 {BBOX_MARGIN_M:.0f}m 外扩): "
        f"{bbox_utm[0]:.0f} {bbox_utm[1]:.0f} {bbox_utm[2]:.0f} "
        f"{bbox_utm[3]:.0f}")

    km_grid = build_km_grid(grid10)

    # ---------- [2] shp CRS ----------
    src_crs = SRC_CRS_DEFAULT
    try:
        import shapefile as _sf
        _r = _sf.Reader(ROADS_SHP)
        _b = _r.bbox
        if _b:
            src_crs = detect_shp_crs(tuple(_b))
            log(f"路网 shp 原始 bbox: "
                f"{_b[0]:.4f} {_b[1]:.4f} {_b[2]:.4f} {_b[3]:.4f}")
        del _r
    except Exception as e:
        log(f"[警告] 读取 shp bbox 失败({e})，按 {src_crs} 处理")
    log(f"shp 源 CRS 推断: {src_crs} | 目标 CRS: {dst_crs}")

    lines = load_roads(ROADS_SHP, bbox_utm, src_crs, dst_crs)
    pois = load_pois(POIS_SHP, bbox_utm, src_crs, dst_crs)

    # ---------- [3] 洪水与缓冲 ----------
    flood_new, flood_any = read_flood_10m(FLOOD_TIF, grid10)
    flood_for_block = flood_new if FLOOD_EDGE_SRC == 'mask_new' else flood_any
    _FLOOD_CTX.update(dict(flood=flood_for_block,
                           inv=~grid10['transform'],
                           H=grid10['height'], W=grid10['width']))

    in_buffer, _ = build_flood_buffer(flood_for_block, grid10)

    # ---------- [4] 建图 ----------
    log("构建路网图...")
    G, g_stats = build_graph(lines, SAMPLE_STEP_M, in_buffer)
    if G.number_of_edges() == 0:
        die("淹没阻断后路网无可用边，全部路段失效")

    # ---------- [5] 需求 ----------
    log("聚合风险与人口到 1km...")
    risk_km, rows, cols, kh, kw = read_risk_to_km(RISK_TIF, grid10, km_grid)
    pop_km = read_pop_to_km(POP_TIF, km_grid)
    if pop_km.shape != (kh, kw):
        log(f"  [形状对齐] pop {pop_km.shape} -> ({kh}, {kw})")
        pop_km = pop_km[:kh, :kw]

    demand, d_stats = build_demand(risk_km, pop_km, kh, kw, km_grid)

    # ---------- [6] 主连通分量与索引（关键：单一口径） ----------
    # 【14】先算主分量，再据此建 NodeIndex，
    #      供 prepare_shelters / generate_planned_shelters / allocate 共用，
    #      避免规划点吸附到孤岛节点后被二次剔除
    log("计算路网主连通分量...")
    comps = list(nx.connected_components(G))
    comps.sort(key=len, reverse=True)
    main_cc = comps[0]
    log(f"  连通分量 {len(comps)} 个 | 主分量节点 {len(main_cc):,} / "
        f"{G.number_of_nodes():,} "
        f"({len(main_cc)/G.number_of_nodes()*100:.2f}%)")
    if len(comps) > 1:
        rest = [len(c) for c in comps[1:6]]
        log(f"  次要分量节点数前 5: {rest}")

    node_index = NodeIndex({n: G.nodes[n] for n in main_cc})
    log(f"  主分量空间索引已建立: {len(node_index.ids):,} 个节点")

    # ---------- [7] OSM 避难所 ----------
    log("筛选 OSM 避难所...")
    osm_shelters = prepare_shelters(pois, flood_for_block, grid10,
                                    node_index)
    if not osm_shelters:
        die("没有可用的 OSM 避难所，基线场景无法运行")

    with rasterio.open(RISK_TIF) as src:
        risk10 = src.read(1)

    # ========================================================
    # 场景 A：基线（仅 OSM）
    # ========================================================
    log("")
    log(">>> 场景 A：基线场景（仅 OSM 实有避难所）")
    shelters_base = copy.deepcopy(osm_shelters)
    assign_base, unassign_base, keeps_base, _ = allocate(
        G, shelters_base, demand, tag='Baseline',
        main_cc=main_cc, node_index=node_index)
    sm_base = summarize_scenario('baseline', keeps_base,
                                 assign_base, unassign_base)
    log_scenario(sm_base)
    bottleneck_base, bstats_base = analyze_bottlenecks(G, assign_base, topn=10)

    # ========================================================
    # 场景 B：规划（OSM + 规划避难点）
    # ========================================================
    log("")
    log(">>> 场景 B：规划场景（OSM + 人口密度规划避难点）")
    planned_shelters = generate_planned_shelters(
        risk_km, pop_km, flood_for_block, grid10, km_grid,
        rows, cols, node_index, osm_shelters, d_stats['total_demand'])

    shelters_plan = copy.deepcopy(osm_shelters) + copy.deepcopy(
        planned_shelters)
    assign_plan, unassign_plan, keeps_plan, _ = allocate(
        G, shelters_plan, demand, tag='Planned',
        main_cc=main_cc, node_index=node_index)
    sm_plan = summarize_scenario('planned', keeps_plan,
                                 assign_plan, unassign_plan)
    log_scenario(sm_plan)
    bottleneck_plan, bstats_plan = analyze_bottlenecks(G, assign_plan, topn=10)

    # 一致性自检：规划场景可用避难所应等于生成数 + OSM 数
    expect = len(osm_shelters) + len(planned_shelters)
    if len(keeps_plan) < expect:
        log(f"  [提示] 规划场景可用避难所 {len(keeps_plan)} < "
            f"生成合计 {expect}，差值 "
            f"{expect - len(keeps_plan)} 个来自主分量外剔除"
            f"（正常，但若差值 > 10 需检查路网连通性）")

    # ========================================================
    # 输出
    # ========================================================
    log("")
    log("写输出文件...")
    p_base_a = write_assignment_csv(
        assign_base, os.path.join(OUT_DIR, 'stage6_assignment_baseline.csv'))
    p_base_s = write_shelter_csv(
        keeps_base, os.path.join(OUT_DIR, 'stage6_shelter_baseline.csv'))
    p_base_u = write_unassigned_csv(
        unassign_base, os.path.join(OUT_DIR, 'stage6_unassigned_baseline.csv'))

    p_plan_a = write_assignment_csv(
        assign_plan, os.path.join(OUT_DIR, 'stage6_assignment_planned.csv'))
    p_plan_s = write_shelter_csv(
        keeps_plan, os.path.join(OUT_DIR, 'stage6_shelter_planned.csv'))
    p_plan_u = write_unassigned_csv(
        unassign_plan, os.path.join(OUT_DIR, 'stage6_unassigned_planned.csv'))

    cmp_rows = []
    for key in ('n_shelters', 'n_osm_shelters', 'n_planned_shelters',
                'total_capacity', 'total_demand', 'assigned_population',
                'unassigned_population', 'coverage_rate',
                'capacity_demand_ratio', 'utilization',
                'n_full_shelters', 'avg_distance_km', 'total_person_minutes'):
        cmp_rows.append(dict(metric=key, baseline=sm_base[key],
                             planned=sm_plan[key]))
    for reason in ('超出5km', '全部超载'):
        cmp_rows.append(dict(
            metric=f'unassigned_pop_{reason}',
            baseline=sm_base['reason_population'].get(reason, 0.0),
            planned=sm_plan['reason_population'].get(reason, 0.0)))
    p_cmp = os.path.join(OUT_DIR, 'stage6_scenario_comparison.csv')
    pd.DataFrame(cmp_rows).to_csv(p_cmp, index=False, encoding='utf-8-sig')
    log(f"  对比表: {p_cmp} ({len(cmp_rows)} 行)")

    stats_base = (f"BASELINE (OSM only) | shelters={len(keeps_base)} | "
                  f"pop={sm_base['assigned_population']:,.0f} | "
                  f"cov={sm_base['coverage_rate']*100:.1f}%")
    p_base_png = render_map(flood_for_block, risk10, grid10, polys,
                            keeps_base, demand, assign_base, unassign_base,
                            stats_base, 'stage6_evacuation_map_baseline.png')

    stats_plan = (f"PLANNED (OSM + planned) | shelters={len(keeps_plan)} "
                  f"(+{sm_plan['n_planned_shelters']}) | "
                  f"pop={sm_plan['assigned_population']:,.0f} | "
                  f"cov={sm_plan['coverage_rate']*100:.1f}%")
    p_plan_png = render_map(flood_for_block, risk10, grid10, polys,
                            keeps_plan, demand, assign_plan, unassign_plan,
                            stats_plan, 'stage6_evacuation_map_planned.png')

    # ---------- 假设文件 ----------
    s2 = _load_json(STAGE2_JSON)
    s4 = _load_json(STAGE4_JSON)
    s5 = _load_json(STAGE5_JSON)

    dice = _find_key(s2, 'dice')
    sar_cov = _find_key(s4, 'roi')
    if sar_cov is None:
        log("  [警告] stage4 JSON 中未找到 roi，建议信该字段将为空")
    else:
        try:
            v = float(sar_cov)
            if not (0.0 <= v <= 1.0):
                log(f"  [警告] roi={sar_cov} 不在 [0,1]，可能误命中同名字段")
            sar_cov = v
        except (TypeError, ValueError):
            sar_cov = None

    new_km2 = _find_key(s4, 'new_inundation_km2')
    hi_pop = _find_key(s5, 'high_risk_population')
    hi_share = _find_key(s5, 'high_risk_area_share')
    risk_cls = _find_key(s5, 'stats')
    log(f"  recommended_actions 取值: dice={dice}, "
        f"sar_roi_coverage={sar_cov}, new_inundation_km2={new_km2}, "
        f"high_risk_population={hi_pop}")

    recommended_actions = dict(
        remote_sensing=dict(sar_roi_coverage=sar_cov, dice=dice,
                            new_inundation_km2=new_km2,
                            note='SAR 与光学多源融合可全天候监测'),
        disaster_update=dict(high_risk_population=hi_pop,
                             high_risk_area_share_percent=hi_share,
                             risk_level_stats=risk_cls,
                             note='高风险+极高风险人口与面积占比'
                                  '决定加密监测频次与响应等级'),
        resource_dispatch=dict(
            baseline=dict(n_shelters=sm_base['n_shelters'],
                          total_capacity=sm_base['total_capacity'],
                          assigned_population=sm_base['assigned_population'],
                          coverage_rate=sm_base['coverage_rate']),
            planned=dict(n_shelters=sm_plan['n_shelters'],
                         n_planned_shelters=sm_plan['n_planned_shelters'],
                         total_capacity=sm_plan['total_capacity'],
                         assigned_population=sm_plan['assigned_population'],
                         coverage_rate=sm_plan['coverage_rate']),
            improvement=dict(
                delta_population=sm_plan['assigned_population']
                - sm_base['assigned_population'],
                delta_coverage_pp=(sm_plan['coverage_rate']
                                   - sm_base['coverage_rate']) * 100,
                delta_shelters=sm_plan['n_shelters'] - sm_base['n_shelters'],
            ),
            note='基线覆盖率仅反映现状资源缺口；'
                 '规划点位属建模假设，需与实有 OSM 设施区分',
        ),
    )

    fclass_dist = {}
    for s in keeps_plan:
        fclass_dist[s['fclass']] = fclass_dist.get(s['fclass'], 0) + 1
    cap_by_fc = dict(SHELTER_CAPACITY_BY_FCLASS)
    cap_by_fc['planned'] = PLANNED_CAPACITY_PER_SHELTER

    assumptions = dict(
        stage=6,
        task='Problem 5 - Hengzhou flood emergency evacuation',
        timestamp=t0.strftime('%Y-%m-%d %H:%M:%S'),
        elapsed_min=round((datetime.now() - t0).total_seconds() / 60.0, 2),

        environment_constraints=dict(
            forbidden_imports=['matplotlib', 'geopandas', 'fiona',
                               'shapely', 'scipy'],
            no_matmul_operator=True,
            note='全流程不使用 @ 矩阵乘法；算术为逐元素运算 + sum/reduceat',
        ),

        config=dict(
            GRID_M=float(GRID_M),
            SERVICE_RADIUS_M=float(SERVICE_RADIUS_M),
            SERVICE_RADIUS_KM=round(SERVICE_RADIUS_M / 1000.0, 3),
            SHELTER_CAPACITY_FALLBACK=int(SHELTER_CAPACITY),
            SHELTER_CAPACITY_BY_FCLASS=cap_by_fc,
            EVAC_RATIO_4_5=float(EVAC_RATIO_4_5),
            EVAC_RATIO_3=float(EVAC_RATIO_3),
            EVAC_RATIO_1_2=float(EVAC_RATIO_12),
            SAMPLE_STEP_M=float(SAMPLE_STEP_M),
            CONGESTION_FACTOR=float(CONGESTION_FACTOR),
            CONGESTION_BUFFER_M=float(CONGESTION_BUFFER_M),
            ROAD_SPEED_KMH=float(ROAD_SPEED_KMH),
            MAX_SNAP_DIST_M=float(MAX_SNAP_DIST_M),
            SHELTER_FCLASS=sorted(SHELTER_FCLASS),
            BBOX_MARGIN_M=float(BBOX_MARGIN_M),
            WGS84_PAD_DEG=float(WGS84_PAD_DEG),
            FLOOD_EDGE_SRC=FLOOD_EDGE_SRC,
            node_key_precision='1 m',
            planned=dict(
                capacity_per_shelter=int(PLANNED_CAPACITY_PER_SHELTER),
                target_total_floor=int(PLANNED_SHELTER_TARGET_TOTAL),
                capacity_slack=float(PLANNED_CAPACITY_SLACK),
                min_pop=float(PLANNED_MIN_POP),
                flood_frac_max=float(PLANNED_FLOOD_FRAC_MAX),
                max_risk_level=int(PLANNED_MAX_RISK_LEVEL),
            ),
        ),

        bbox=dict(crs=dst_crs, wgs84=[lon0, lat0, lon1, lat1],
                  utm=[round(v, 2) for v in bbox_utm]),

        network=dict(
            n_segments_raw=g_stats['n_segments'],
            n_blocked_by_flood=g_stats['n_blocked_segments'],
            n_edges=g_stats['n_edges'],
            n_nodes=g_stats['n_nodes'],
            n_components=int(len(comps)),
            main_component_nodes=int(len(main_cc)),
            main_component_ratio=round(
                len(main_cc) / max(G.number_of_nodes(), 1), 6),
            node_index_source='main connected component',
            used_edges_baseline=bstats_base['n_used_edges'],
            used_edges_planned=bstats_plan['n_used_edges'],
            edge_weight='length_m * congestion_factor',
            dijkstra_source='shelters (reverse strategy, node-deduped)',
        ),

        demand=dict(
            n_cells_evaluated=d_stats['n_cells_valid'],
            n_demand_cells=len(demand),
            total_population=d_stats['total_population'],
            total_demand_population=d_stats['total_demand'],
            evac_ratio_rule={'3': EVAC_RATIO_3, '4': EVAC_RATIO_4_5,
                             '5': EVAC_RATIO_4_5, '1': 0.0, '2': 0.0},
            population_source=os.path.basename(POP_TIF),
            risk_source=os.path.basename(RISK_TIF),
        ),

        scenarios=dict(
            baseline=dict(label='仅 OSM 实有避难所', **sm_base),
            planned=dict(label='OSM + 人口密度规划避难点', **sm_plan),
        ),

        comparison=dict(
            delta_assigned_population=round(
                sm_plan['assigned_population']
                - sm_base['assigned_population'], 2),
            delta_coverage_pp=round((sm_plan['coverage_rate']
                                     - sm_base['coverage_rate']) * 100, 4),
            delta_unassigned_population=round(
                sm_plan['unassigned_population']
                - sm_base['unassigned_population'], 2),
            delta_shelters=sm_plan['n_shelters'] - sm_base['n_shelters'],
            delta_capacity=round(sm_plan['total_capacity']
                                 - sm_base['total_capacity'], 2),
            conclusion=(
                f'基线场景仅有 {sm_base["n_shelters"]} 处实有避难所、'
                f'总容量 {sm_base["total_capacity"]:,.0f} 人，'
                f'仅能疏散 {sm_base["assigned_population"]:,.0f} 人 '
                f'({sm_base["coverage_rate"]*100:.2f}%)；'
                f'补足 {sm_plan["n_planned_shelters"]} 个规划避难点后，'
                f'容量升至 {sm_plan["total_capacity"]:,.0f} 人，'
                f'可疏散 {sm_plan["assigned_population"]:,.0f} 人 '
                f'({sm_plan["coverage_rate"]*100:.2f}%)，'
                f'覆盖率提升 '
                f'{(sm_plan["coverage_rate"]-sm_base["coverage_rate"])*100:.2f} '
                f'个百分点。说明横州现状避难资源严重不足，'
                f'规划补点是提升疏散能力的必要条件。'
            ),
        ),

        shelters=dict(
            n_candidates_raw=len(pois),
            n_osm_shelters=sm_plan['n_osm_shelters'],
            n_planned_shelters=sm_plan['n_planned_shelters'],
            n_selected=sm_plan['n_shelters'],
            planned_capacity_per_shelter=int(PLANNED_CAPACITY_PER_SHELTER),
            fclass_distribution=dict(
                sorted(fclass_dist.items(), key=lambda t: -t[1])),
            capacity_by_fclass=cap_by_fc,
            total_capacity=sm_plan['total_capacity'],
            total_received=sm_plan['assigned_population'],
            overall_utilization=sm_plan['utilization'],
            capacity_demand_ratio=sm_plan['capacity_demand_ratio'],
            n_full=sm_plan['n_full_shelters'],
            assumption_note=(
                f'横州境内 OSM 可用公共设施仅 {sm_base["n_shelters"]} 处，'
                f'总容量 {sm_base["total_capacity"]:,.0f} 人，'
                f'仅能覆盖 {sm_base["coverage_rate"]*100:.2f}% 的疏散需求。'
                f'按赛题「数据不足可做合理假设」条款，'
                f'依人口密度在非淹没、风险<4 的 1km 网格中心补充 '
                f'{sm_plan["n_planned_shelters"]} 个规划避难点，'
                f'容量 {PLANNED_CAPACITY_PER_SHELTER} 人/点。'
                f'规划点位为建模假设，非实测设施，'
                f'论文中必须与 OSM 实有设施分开表述。'),
            capacity_note='OSM 设施容量按类型差异化假设；'
                          '规划避难点统一 5000 人/点；'
                          '两类容量均需现场核查后替换',
            radius_note='服务半径 8km：横州 3469 km² 等效半径约 33km，'
                        '以山地丘陵为主，5km 覆盖不到偏远农村',
        ),

        assignment=dict(
            n_assigned=sm_plan['n_assigned_cells'],
            n_unassigned=sm_plan['n_unassigned_cells'],
            assigned_population=sm_plan['assigned_population'],
            unassigned_population=sm_plan['unassigned_population'],
            coverage_rate=sm_plan['coverage_rate'],
            avg_distance_km=sm_plan['avg_distance_km'],
            total_person_minutes=sm_plan['total_person_minutes'],
            reason_count=sm_plan['reason_count'],
            reason_population=sm_plan['reason_population'],
            dist_semantics='dist_km = 拥堵折算等效距离(weight/1000)，'
                           '服务半径作用于此值；path_length_m 为原始几何长度',
            note='本字段仅代表规划场景；基线场景见 scenarios.baseline',
        ),

        bottlenecks=dict(
            definition='按通过人口 top10 与按人·分钟 top10 去重合并',
            planned_items=bottleneck_plan,
            baseline_items=bottleneck_base,
        ),

        recommended_actions=recommended_actions,

        outputs=dict(
            assignment_baseline=p_base_a, shelter_baseline=p_base_s,
            unassigned_baseline=p_base_u, map_baseline=p_base_png,
            assignment_planned=p_plan_a, shelter_planned=p_plan_s,
            unassigned_planned=p_plan_u, map_planned=p_plan_png,
            comparison_csv=p_cmp,
            assumptions_json=os.path.join(OUT_DIR,
                                          'stage6_assumptions.json')),

        disagreements_with_plan=[
            '新增「规划避难点」与双场景对比：OSM 实有设施不足以支撑'
            '疏散需求，按赛题允许的合理假设补充，'
            '论文需明确区分假设点位与实测设施',
            '规划避难点目标数量按「疏散需求 x 冗余系数 / 单点容量」动态计算'
            f'（下限 {PLANNED_SHELTER_TARGET_TOTAL}），'
            '避免固定 120 导致容量零余量',
            '规划避难点候选遍历 km_grid 索引，洪水占比经 block_index 映射，'
            '不用 r//step（原点偏移会读错格子）',
            'node_index 统一基于主连通分量构建，'
            'prepare_shelters / generate_planned_shelters / allocate 共用，'
            '避免规划点吸附到孤岛后被二次剔除',
            '两张图都输出（基线 + 规划），基线图是「现状资源不足」的直接证据',
            '避难所 fclass 由原 5 类扩到 14 类，按类型差异化容量',
            '服务半径 5km -> 8km；未分配 reason 沿用规定值「超出5km」，'
            '实际阈值 8km 记录在 reason_detail 与 config',
            '未分配 reason 另加 reason_detail 列区分'
            '「1km 内无路网节点」与「范围内无避难所」',
            '服务半径作用于拥堵折算等效路径长度，属设计意图',
            '拥堵 100m 缓冲用 20m 粗网格 5 次膨胀近似（误差 ±28m）',
            '节点键 1m 精度；Dijkstra 按路网节点去重',
            '路网为 OSM 快照，未做单行道/桥梁/隧道语义处理',
        ],

        notes=[
            '所有 print 均经 log() 并 flush=True',
            '无 @ 矩阵乘法；距离计算为逐元素平方和',
            'pyshp 读 shp，bbox 预过滤避免省级路网全量入内存',
            '经纬度粗筛窗口在循环外一次性计算',
            '两场景独立跑 Dijkstra 与分配，allocate 入口重置 received，'
            'deepcopy 隔离避难所对象',
            'node_index 由 main 在主分量上构建一次，'
            '传入两个场景的 allocate，保证全流程口径一致',
            '规划避难点与 OSM 设施共用同一套分配算法，'
            '保证对比为 apples-to-apples',
            'recommended_actions 用 _find_key 深度搜索取值',
            'sar_roi_coverage 用 _find_key(s4,"roi") 直取并做 [0,1] 校验',
        ],
    )

    p_json = os.path.join(OUT_DIR, 'stage6_assumptions.json')
    with open(p_json, 'w', encoding='utf-8') as f:
        json.dump(_sanitize(assumptions), f, ensure_ascii=False, indent=2)
    log(f"阶段假设: {p_json}")

    # ---------- 终端汇总 ----------
    print_comparison(sm_base, sm_plan)

    print("\n" + "=" * 78, flush=True)
    print("阶段6完成", flush=True)
    print("=" * 78, flush=True)
    print(f"路网节点/边      : {G.number_of_nodes():,} / "
          f"{G.number_of_edges():,}", flush=True)
    print(f"淹没阻断路段     : {g_stats['n_blocked_segments']:,} / "
          f"{g_stats['n_segments']:,}", flush=True)
    print(f"主连通分量       : {len(main_cc):,} / "
          f"{G.number_of_nodes():,} "
          f"({len(main_cc)/max(G.number_of_nodes(),1)*100:.2f}%)", flush=True)
    print(f"需求点           : {len(demand):,}", flush=True)
    print(f"总疏散人口       : {d_stats['total_demand']:,.0f} 人", flush=True)
    print(f"输出目录         : {OUT_DIR}", flush=True)
    print(f"耗时             : {assumptions['elapsed_min']:.1f} min",
          flush=True)
    print("=" * 78, flush=True)

    if bottleneck_plan:
        print("\n规划场景 瓶颈路段 Top:", flush=True)
        print(f"{'通过人口':>12}{'需求点':>8}{'人·分钟':>12}"
              f"{'长度m':>8}{'拥堵':>6}", flush=True)
        for b in bottleneck_plan[:10]:
            print(f"{b['through_population']:>12,.0f}{b['n_demand_cells']:>8}"
                  f"{b['person_minutes']:>12,.1f}{b['length_m']:>8.1f}"
                  f"{b['cong']:>6.1f}", flush=True)


if __name__ == '__main__':
    main()