import rioxarray

# 打开原始 NC
ds = rioxarray.open_rasterio('./data/hengzhou/preprocessed/S1_raw.nc')

# odc.stac 下载时指定了 bands=['vv']，变量名通常叫 'vv'，去掉可能存在的多余维度
if 'vv' in ds:
    vv = ds['vv']
else:
    vv = ds[list(ds.data_vars)[0]]

vv = vv.squeeze()  # 去掉 time 等单例维度

# 直接保存为 TIF，此时 CRS(EPSG:32649) 和 10m 分辨率都会自动保留
vv.rio.to_raster('./data/hengzhou/preprocessed/S1_VV.tif')
print('✅ S1_VV.tif 转换成功！')
