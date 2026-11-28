import os, planetary_computer, pystac_client, odc.stac, rioxarray
from dask.diagnostics import ProgressBar

catalog = pystac_client.Client.open(
    'https://planetarycomputer.microsoft.com/api/stac/v1',
    modifier=planetary_computer.sign_inplace)
bbox = [109.1, 22.5, 109.5, 22.9]
out_path = './data/hengzhou/preprocessed/S1_VV.tif'

print('正在搜索 Sentinel-1...')
items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2026-07-01/2026-07-15').items())
if not items:
    items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2026-06-01/2026-08-31').items())

items.sort(key=lambda x: x.datetime)
print(f'选用: {items[-1].id} ({items[-1].datetime})')

print('正在下载并裁剪...')
ds = odc.stac.load([items[-1]], bands=['vv'], bbox=bbox, crs='EPSG:32649', resolution=10, chunks={})

# 直接写出为带坐标的 GeoTIFF
with ProgressBar():
    # 提取 vv 波段，去掉多余的 time 维度
    vv = ds['vv'].squeeze()
    vv.rio.to_raster(out_path)

print(f'✅ 直接生成带坐标的 TIF 成功: {out_path}')
