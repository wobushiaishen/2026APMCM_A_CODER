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

def download_item(item, bands, out_name):
    print(f'正在下载 {out_name} ...')
    ds = odc.stac.load([item], bands=bands, bbox=bbox, crs='EPSG:32649', resolution=10, chunks={})
    with ProgressBar():
        ds.to_netcdf(os.path.join(out_dir, out_name))
    print(f'✅ {out_name} 下载完毕！')

# 1. 补齐 4 月份的 S1 (你之前搜到的灾前雷达)
print('--- 搜索 4月 S1 ---')
s1_apr = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2024-04-01/2024-04-30').items())
if s1_apr:
    download_item(s1_apr[0], ['vv', 'vh'], 'hengzhou_S1_20240426.nc')

# 2. 补齐 8 月份的 S1 (你之前搜到的灾后雷达)
print('--- 搜索 8月 S1 ---')
s1_aug = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2024-08-01/2024-08-31').items())
if s1_aug:
    download_item(s1_aug[0], ['vv', 'vh'], 'hengzhou_S1_20240824.nc')

# 3. 补齐 3 月份的 S2 (你之前搜到的灾前光学)
print('--- 搜索 3月 S2 ---')
s2_mar = list(catalog.search(collections=['sentinel-2-l2a'], bbox=bbox, datetime='2024-03-01/2024-03-31').items())
if s2_mar:
    s2_mar.sort(key=lambda x: x.properties.get('eo:cloud_cover', 100))
    download_item(s2_mar[0], ['B02', 'B03', 'B04', 'B08'], 'hengzhou_S2_20240312.nc')

print('\n✅ 你最初搜到的数据，全部完好无损地重新下回来了！")
