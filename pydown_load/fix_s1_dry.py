import xarray as xr
import rioxarray

# 绝对路径，直接读主项目里的文件
nc_path = r'C:\Users\ZQX\Desktop\2026apmcm_coding\data\hengzhou\preprocessed\S1_raw.nc'
out_path = r'C:\Users\ZQX\Desktop\2026apmcm_coding\data\hengzhou\preprocessed\S1_VV.tif'

print('正在读取:', nc_path)
ds = xr.open_dataset(nc_path)

# 强制写回 EPSG:32649 坐标系
ds = ds.rio.write_crs('EPSG:32649')

# 提取 vv
if 'vv' in ds:
    vv = ds['vv']
else:
    vv = ds[list(ds.data_vars)[0]]

# 去掉多余维度
vv = vv.squeeze()

print('正在保存到:', out_path)
vv.rio.to_raster(out_path)
print('✅ 坐标修复成功，已生成带坐标的 S1_VV.tif')
