import os
import planetary_computer
import pystac_client
import odc.stac
from dask.diagnostics import ProgressBar

catalog = pystac_client.Client.open(
    'https://planetarycomputer.microsoft.com/api/stac/v1',
    modifier=planetary_computer.sign_inplace
)
out_dir = './data/hengzhou'
os.makedirs(out_dir, exist_ok=True)
bbox = [109.1, 22.5, 109.5, 22.9]

print('--- 1. 正在搜索 S1 (8月) ---')
s1_items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2024-08-01/2024-08-31').items())
if s1_items:
    print(f'找到 S1: {s1_items[0].id}，开始加载数据（建图中）...')
    
    # 强制分块
    ds_s1 = odc.stac.load([s1_items[0]], bands=['vv', 'vh'], bbox=bbox, crs='EPSG:32649', resolution=10, chunks={})
    
    print('开始下载 S1 像素数据（请看下方进度条）：')
    # 使用 ProgressBar 显示真实下载进度
    with ProgressBar():
        ds_s1.to_netcdf(os.path.join(out_dir, 'hengzhou_S1_after.nc'))
    print('✅ S1 下载成功！')

print('\n--- 2. 正在搜索 S2 (1-5月) ---')
s2_items = list(catalog.search(collections=['sentinel-2-l2a'], bbox=bbox, datetime='2024-01-01/2024-05-31').items())
if s2_items:
    s2_items.sort(key=lambda x: x.properties.get('eo:cloud_cover', 100))
    best_s2 = s2_items[0]
    cloud_cover = best_s2.properties.get('eo:cloud_cover', 'N/A')
    print(f'找到 S2: {best_s2.id} (云量 {cloud_cover}%)，开始加载数据（建图中）...')
    
    ds_s2 = odc.stac.load([best_s2], bands=['B02', 'B03', 'B04', 'B08'], bbox=bbox, crs='EPSG:32649', resolution=10, chunks={})
    
    print('开始下载 S2 像素数据（请看下方进度条）：')
    with ProgressBar():
        ds_s2.to_netcdf(os.path.join(out_dir, 'hengzhou_S2_before.nc'))
    print('✅ S2 下载成功！')

print('\n全部任务执行完毕！请去 data/hengzhou/ 检查文件。')
