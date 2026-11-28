import os, planetary_computer, pystac_client, odc.stac
from dask.diagnostics import ProgressBar

catalog = pystac_client.Client.open(
    'https://planetarycomputer.microsoft.com/api/stac/v1',
    modifier=planetary_computer.sign_inplace)
bbox = [109.1, 22.5, 109.5, 22.9]

print('正在搜索 2026年7月 的 Sentinel-1...')
items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2026-07-01/2026-07-15').items())
if not items:
    print('7月没找到，放宽到 6-8月...')
    items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2026-06-01/2026-08-31').items())

items.sort(key=lambda x: x.datetime)
print(f'选用: {items[-1].id} ({items[-1].datetime})')

ds = odc.stac.load([items[-1]], bands=['vv'], bbox=bbox, crs='EPSG:32649', resolution=10, chunks={})
with ProgressBar():
    ds.to_netcdf('./S1_raw.nc')

print('✅ 下载完成！文件保存在当前目录: ./S1_raw.nc')
