import planetary_computer, pystac_client, odc.stac, rioxarray
from dask.diagnostics import ProgressBar

catalog = pystac_client.Client.open(
    'https://planetarycomputer.microsoft.com/api/stac/v1',
    modifier=planetary_computer.sign_inplace)

# 用横州 geojson 实际 bbox：108.7974~109.6216, 22.4843~23.1322，外扩一点
bbox = [108.7, 22.4, 109.7, 23.2]

items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox,
                            datetime='2026-07-01/2026-07-15').items())
if not items:
    items = list(catalog.search(collections=['sentinel-1-grd'], bbox=bbox,
                                datetime='2026-06-01/2026-08-31').items())
items.sort(key=lambda x: x.datetime)
print(f'选用: {items[-1].id}')

ds = odc.stac.load([items[-1]], bands=['vv'], bbox=bbox,
                   crs='EPSG:32649', resolution=10, chunks={})
with ProgressBar():
    vv = ds['vv'].squeeze()
    vv.rio.to_raster(r'C:\Users\ZQX\Desktop\2026apmcm_coding\data\hengzhou\preprocessed\S1_VV_full.tif')
print('✅ 完成')
