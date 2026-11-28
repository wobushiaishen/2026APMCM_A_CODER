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

def safe_download(item, bands, out_name):
    filepath = os.path.join(out_dir, out_name)
    if os.path.exists(filepath):
        print(f'已存在 {out_name}，跳过下载。')
        return
    print(f'正在下载 {out_name} ...')
    ds = odc.stac.load([item], bands=bands, bbox=bbox, crs='EPSG:32649', resolution=10, chunks={})
    with ProgressBar():
        ds.to_netcdf(filepath)
    print(f'✅ {out_name} 下载完毕！')

# 1. 搜 7 月份 S1 (雷达数据穿透云层，最有机会搜到)
print('--- 搜索 7月 灾后 S1 ---')
s1_jul = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime='2026-07-01/2026-07-20').items())
if s1_jul:
    for item in s1_jul[:1]: # 有的话下一景
        safe_download(item, ['vv', 'vh'], 'hengzhou_S1_20260706.nc')
else:
    print('❌ 微软库里 7 月份没有 S1 过境，继续用 8 月的替代。')

# 2. 搜 7 月份 S2 (光学)
print('--- 搜索 7月 灾前 S2 ---')
s2_jun = list(catalog.search(collections=['sentinel-2-l2a'], bbox=bbox, datetime='2026-06-20/2026-07-10').items())
if s2_jun:
    s2_jun.sort(key=lambda x: x.properties.get('eo:cloud_cover', 100))
    best_s2 = s2_jun[0]
    print(f"找到 7月前后的 S2，云量: {best_s2.properties.get('eo:cloud_cover')}%")
    safe_download(best_s2, ['B02', 'B03', 'B04', 'B08'], 'hengzhou_S2_20260701.nc')
else:
    print('❌ 微软库没搜到 S2，南方的汛期光学图太难了，用你之前的 3 月份光学代替。')

print('全部搜刮完毕！')
