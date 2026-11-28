import glob
import numpy as np
import rasterio
import json
import os

print('=' * 70)
print('[1] GF3B 分辨率与尺寸检查')
print('=' * 70)
gf3b_files = glob.glob('./data/hengzhou/NCDC_GF3B_after/*.tiff')
if gf3b_files:
    p = gf3b_files[0]
    with rasterio.open(p) as src:
        print(f'文件: {os.path.basename(p)}')
        print(f'分辨率: {src.res}')
        print(f'CRS: {src.crs}')
        print(f'尺寸 (H x W): {src.shape}')
        print(f'dtype: {src.dtypes[0]}')
        print(f'nodata: {src.nodata}')
else:
    print('❌ 没找到 GF3B 文件')

print()
print('=' * 70)
print('[2] 训练集（附件1）光学数据量纲检查')
print('=' * 70)
pre_files = sorted(glob.glob('./data/attachment1/pre-disaster optical images/*'))
pre_files = [f for f in pre_files if f.lower().endswith(('.tif','.tiff'))]
if pre_files:
    p = pre_files[0]
    with rasterio.open(p) as src:
        print(f'文件: {os.path.basename(p)}')
        print(f'波段数: {src.count} | dtype: {src.dtypes}')
        a = src.read()
        for i in range(min(src.count, 4)):
            b = a[i].astype('float64')
            b = b[np.isfinite(b)]
            if b.size == 0:
                continue
            p1, p50, p99 = np.percentile(b, [1, 50, 99])
            print(f'  ch{i+1}: min={b.min():.3f} p1={p1:.3f} p50={p50:.3f} p99={p99:.3f} max={b.max():.3f}')
else:
    print('❌ 没找到训练集光学数据')

print()
print('=' * 70)
print('[3] 阶段1 assumptions 里记录的量纲信息')
print('=' * 70)
ap = './intermediate_results/stage1_assumptions.json'
if os.path.exists(ap):
    with open(ap, encoding='utf-8') as f:
        d = json.load(f)
    for k, v in d.items():
        kl = k.lower()
        if any(x in kl for x in ['rgb', 'reflect', 'dn', 'value', 'range', 'scale', 'norm', 'channel', 'optical']):
            print(f'{k} = {v}')
else:
    print('❌ 没找到 stage1_assumptions.json')
