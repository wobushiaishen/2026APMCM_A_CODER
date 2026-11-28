import xarray as xr
import rioxarray

# 读取刚刚下载的文件
ds = xr.open_dataset('./S1_raw.nc')

# 强制写回 EPSG:32649 坐标系
ds = ds.rio.write_crs('EPSG:32649')
ds = ds.rio.set_spatial_dims(x_dim='x', y_dim='y', inplace=False)

# 提取 vv 并去掉多余维度
vv = ds['vv'].squeeze()

# 保存为带有坐标的 TIF
vv.rio.to_raster('./S1_VV.tif')
print('✅ 坐标已修复，生成: S1_VV.tif')
