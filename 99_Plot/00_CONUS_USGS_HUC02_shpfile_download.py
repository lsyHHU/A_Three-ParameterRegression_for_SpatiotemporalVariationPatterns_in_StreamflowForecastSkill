#%%
import requests
import geopandas as gpd
from pathlib import Path

# ============================================================
# 1. 输出路径
# ============================================================
OUTDIR = Path("/data/selfdata/datalsy/CAMELS_LSTM_Q_predict_260601/99_Plot/HUC2")
OUTDIR.mkdir(parents=True, exist_ok=True)

geojson_file = OUTDIR / "USGS_WBD_HUC2_CONUS.geojson"
shp_file = OUTDIR / "USGS_WBD_HUC2_CONUS.shp"
gpkg_file = OUTDIR / "USGS_WBD_HUC2_CONUS.gpkg"

# ============================================================
# 2. ArcGIS REST query endpoint
#    Layer 1 = 2-digit HU (Region)
# ============================================================
url = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/1/query"

huc2_codes = [f"{i:02d}" for i in range(1, 19)]
where_clause = "huc2 IN ({})".format(",".join([f"'{x}'" for x in huc2_codes]))

params = {
    "where": where_clause,
    "outFields": "huc2,name,states,areasqkm,areaacres",
    "returnGeometry": "true",
    "outSR": "4326",
    "f": "geojson",

    # 可选：降低几何复杂度，避免服务端或网络传输压力过大。
    # 如果你只用于CONUS大图叠加边界，这通常足够。
    # 如果你需要精确边界，可删除这两行。
    "geometryPrecision": 5,
    "maxAllowableOffset": 0.001,
}

headers = {
    "User-Agent": "Mozilla/5.0"
}

r = requests.get(url, params=params, headers=headers, timeout=120)
r.raise_for_status()

# ArcGIS 有时会以 HTTP 200 返回 error JSON，因此额外检查
js = r.json()
if "error" in js:
    raise RuntimeError(js["error"])

geojson_file.write_text(r.text, encoding="utf-8")

# ============================================================
# 3. 读取为 GeoDataFrame
# ============================================================
huc2 = gpd.read_file(geojson_file)

# 字段标准化
huc2["huc2"] = huc2["huc2"].astype(str).str.zfill(2)
huc2 = huc2[huc2["huc2"].isin(huc2_codes)].copy()
huc2 = huc2.sort_values("huc2").reset_index(drop=True)

print(huc2[["huc2", "name", "states", "areasqkm"]])
print(huc2.crs)

# ============================================================
# 4. 保存
#    建议优先保存为 GeoPackage；shp 也可以保存一份备用。
# ============================================================
huc2.to_file(gpkg_file, layer="huc2", driver="GPKG")
huc2.to_file(shp_file, driver="ESRI Shapefile", encoding="utf-8")

print(f"Saved GeoJSON: {geojson_file}")
print(f"Saved GPKG:    {gpkg_file}")
print(f"Saved SHP:     {shp_file}")






# %%
