#%%
import xarray as xr
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from shapely import make_valid
from joblib import Parallel, delayed

"""
# 先使用原始ECMWF预报数据的经纬度网格，计算CAMELS每个流域的网格比例（weights_da）
"""

# =========================
# 基础数据
# =========================
ec_sample = xr.open_dataarray('/mnt/sdj/ECMWF_0p25grid_fcst_CONUS/prcp/pf_grouped/ECMWF_prcp_pf_group_2022-01-03.nc', engine='cfgrib')

lon_vals = ec_sample.longitude.values
lat_vals = ec_sample.latitude.values
nlon = len(lon_vals)
nlat = len(lat_vals)

dlon = float(np.abs(lon_vals[1] - lon_vals[0]))
dlat = float(np.abs(lat_vals[1] - lat_vals[0]))
half_dlon = dlon / 2
half_dlat = dlat / 2

# =========================
# 构造所有网格 polygon
# =========================
cell_polys = np.empty((nlat, nlon), dtype=object)
for i, lat in enumerate(lat_vals):
    for j, lon in enumerate(lon_vals):
        cell_polys[i, j] = box(
            lon - half_dlon, lat - half_dlat,
            lon + half_dlon, lat + half_dlat
        )
        
# 变成 GeoDataFrame，后面便于投影和索引
cell_records = []
for i in range(nlat):
    for j in range(nlon):
        cell_records.append({
            'i': i,
            'j': j,
            'lat': lat_vals[i],
            'lon': lon_vals[j],
            'geometry': cell_polys[i, j]
        })

grid_gdf = gpd.GeoDataFrame(cell_records, crs='EPSG:4326')

# 投影到等面积坐标系，后续用于面积计算
grid_gdf_aea = grid_gdf.to_crs('EPSG:5070')

# 为了快速取 cell area
cell_area_2d = np.zeros((nlat, nlon), dtype=np.float64)
for _, row in grid_gdf_aea.iterrows():
    cell_area_2d[row['i'], row['j']] = row.geometry.area


# =========================
# 读取流域shp
# =========================
# basin id
basin_id_csv = pd.read_csv('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/guage_coords.csv')  # 筛选后的512个流域
basin_id_csv['gauge_id'] = basin_id_csv['gauge_id'].astype(str).str.zfill(8)
basin_ids = basin_id_csv['gauge_id'].values

# basin shp
basin_shp = gpd.read_file('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/CAMELS_basin_shp/basin_polygon_merge.shp')
basin_shp = basin_shp.to_crs('EPSG:4326')
basin_shp['Basin_ID'] = basin_shp['Basin_ID'].astype(str).str.zfill(8)

# 只保留需要的流域，并保证顺序一致
basin_shp = basin_shp[basin_shp['Basin_ID'].isin(basin_ids)].copy()
basin_shp = basin_shp.set_index('Basin_ID').loc[basin_ids].reset_index()

# 投影到等面积坐标系
basin_shp_aea = basin_shp.to_crs('EPSG:5070')
basin_shp_aea['geometry'] = basin_shp_aea.geometry.apply(make_valid)


# =========================
# 并行为每个流域计算权重
# =========================
# 核心逻辑
# 先用流域外接矩形筛候选格点
# 对候选格点做真实面积相交
# 权重 = 相交面积
# 最后归一化到和为 1
# =========================
def build_basin_weight_one(basin_row, grid_gdf_aea, lon_vals, lat_vals, half_dlon, half_dlat):
    """
    返回单个流域的二维权重 (nlat, nlon)
    权重 = 相交面积 / 全部相交面积之和
    """
    bid = basin_row['Basin_ID']
    basin_geom_aea = basin_row.geometry

    # basin 在原始经纬度下的 bbox，用于快速筛选候选格点
    # 注意：这里 basin_row 是 EPSG:5070 下的，所以要先单独拿原始 shp 的 bbox 更合适
    # 为简单起见，这里改成先把 basin 再转回 4326 取 bounds
    basin_geom_ll = gpd.GeoSeries([basin_geom_aea], crs='EPSG:5070').to_crs('EPSG:4326').iloc[0]
    minx, miny, maxx, maxy = basin_geom_ll.bounds

    lon_candidate = (lon_vals + half_dlon >= minx) & (lon_vals - half_dlon <= maxx)
    lat_candidate = (lat_vals + half_dlat >= miny) & (lat_vals - half_dlat <= maxy)

    lat_idx = np.where(lat_candidate)[0]
    lon_idx = np.where(lon_candidate)[0]

    weights = np.zeros((len(lat_vals), len(lon_vals)), dtype=np.float64)

    if len(lat_idx) == 0 or len(lon_idx) == 0:
        return bid, weights

    # 候选格点索引集合
    cand = grid_gdf_aea[
        grid_gdf_aea['i'].isin(lat_idx) & grid_gdf_aea['j'].isin(lon_idx)
    ].copy()

    # 逐格点求相交面积
    inter_areas = []
    for _, row in cand.iterrows():
        inter = row.geometry.intersection(basin_geom_aea)
        area = inter.area if not inter.is_empty else 0.0
        inter_areas.append(area)

    cand['inter_area'] = inter_areas
    cand = cand[cand['inter_area'] > 0].copy()

    if len(cand) == 0:
        # 兜底：若无任何相交格点，则选最近格点
        basin_centroid_ll = gpd.GeoSeries([basin_geom_aea], crs='EPSG:5070').to_crs('EPSG:4326').iloc[0].centroid
        j_near = np.argmin(np.abs(lon_vals - basin_centroid_ll.x))
        i_near = np.argmin(np.abs(lat_vals - basin_centroid_ll.y))
        weights[i_near, j_near] = 1.0
        return bid, weights

    # 用相交面积作为原始权重，再归一化
    total_inter_area = cand['inter_area'].sum()
    cand['weight'] = cand['inter_area'] / total_inter_area

    for _, row in cand.iterrows():
        weights[int(row['i']), int(row['j'])] = row['weight']

    return bid, weights


# 并行执行
results = Parallel(n_jobs=16, backend='loky', verbose=10)(
    delayed(build_basin_weight_one)(
        basin_shp_aea.iloc[k],
        grid_gdf_aea,
        lon_vals, lat_vals,
        half_dlon, half_dlat
    )
    for k in range(len(basin_shp_aea))
)
# 整理成dataarray
weight_stack = np.stack([r[1] for r in results], axis=0)  # (nbasin, nlat, nlon)
basin_order = [r[0] for r in results]

weights_da = xr.DataArray(
    weight_stack,
    coords={
        'basin_id': basin_order,
        'lat': lat_vals,
        'lon': lon_vals
    },
    dims=['basin_id', 'lat', 'lon'],
    name='basin_grid_weight_(ECMWF_fcst)'
)
weights_da.to_netcdf('/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260420/00_CAMELS_dataset_precessing/ECMWF_fcst_basin_grid_weight.nc')










# %%
