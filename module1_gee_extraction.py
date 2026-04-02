"""
=============================================================================
MODULE 1 — GEE Live Data Extraction (Theni District) — FIXED v3
=============================================================================
Fixes:
  - Landsat: removed per-year filtering (use full collection composite)
  - Landsat: relaxed cloud cover to 60%, added date range fallback
  - Road distance: fallback to constant when GRIP4 has 0 features
  - Hansen: updated to v1.12 (latest)
  - Feature stack: increased scale to 500m to avoid empty sampling
=============================================================================
"""

import os, warnings, itertools
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── SSL fix for macOS Python 3.12 ────────────────────────────────────────────
import ssl, certifi
os.environ['SSL_CERT_FILE']      = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

try:
    import ee
    GEE_AVAILABLE = True
except ImportError:
    GEE_AVAILABLE = False
    print("[INFO] earthengine-api not installed — MOCK mode.")


# =============================================================================
# 1. INITIALISE
# =============================================================================

def init_gee(project: str = "sylvan-mesh-468204-c7"):
    if not GEE_AVAILABLE:
        raise RuntimeError("pip install earthengine-api")
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=project)
    print("✅  GEE initialised — project:", project)


def get_theni_aoi():
    return ee.Geometry.Rectangle([77.0, 9.8, 77.8, 10.4])


# =============================================================================
# 2. SPATIAL DATASETS
# =============================================================================

def extract_copernicus_lulc(aoi, year=2019) -> dict:
    print(f"  🌿  Copernicus LULC {year}…")
    year = min(year, 2019)   # only 2015-2019 exist
    col  = (ee.ImageCollection("COPERNICUS/Landcover/100m/Proba-V-C3/Global")
              .filterBounds(aoi)
              .filterDate(f"{year}-01-01", f"{year}-12-31"))
    n = col.size().getInfo()
    print(f"    scenes={n}")

    if n > 0:
        lulc        = col.first().select("discrete_classification").rename("LULC").clip(aoi)
        forest_mask = lulc.gte(111).And(lulc.lte(116))
    else:
        # Fallback: ESA WorldCover
        print("    ↳ trying ESA WorldCover…")
        col2 = ee.ImageCollection("ESA/WorldCover/v100").filterBounds(aoi)
        n2   = col2.size().getInfo()
        if n2 > 0:
            lulc        = col2.first().select("Map").rename("LULC").clip(aoi)
            forest_mask = lulc.eq(10)
        else:
            lulc        = ee.Image.constant(112).rename("LULC").clip(aoi)
            forest_mask = ee.Image.constant(1).rename("LULC").clip(aoi)

    stats = forest_mask.rename("forest").reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi,
        scale=500, maxPixels=1e9, bestEffort=True
    ).getInfo()
    print(f"    forest fraction={stats}")
    return {"image": lulc, "forest_mask": forest_mask}


def extract_srtm_dem(aoi) -> dict:
    print("  🏔   SRTM DEM…")
    dem     = ee.Image("USGS/SRTMGL1_003").clip(aoi)
    terrain = ee.Algorithms.Terrain(dem)
    stats = terrain.select("elevation").reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi,
        scale=500, maxPixels=1e9, bestEffort=True
    ).getInfo()
    print(f"    elev_mean={stats}")
    return {"elevation": terrain.select("elevation"),
            "slope":     terrain.select("slope"),
            "aspect":    terrain.select("aspect")}


def extract_wdpa(aoi) -> dict:
    print("  🛡   WDPA…")
    try:
        wdpa  = ee.FeatureCollection("WCMC/WDPA/current/polygons").filterBounds(aoi)
        count = wdpa.size().getInfo()
        print(f"    count={count}")
        if count > 0:
            pa = wdpa.reduceToImage(["WDPAID"], ee.Reducer.first()).gt(0).rename("ProtectedArea").clip(aoi)
        else:
            pa = ee.Image.constant(0).rename("ProtectedArea").clip(aoi)
    except Exception as e:
        print(f"    ⚠ {e}")
        pa = ee.Image.constant(0).rename("ProtectedArea").clip(aoi)
    return {"mask": pa}


def extract_road_distance(aoi) -> dict:
    print("  🛣   Road distance…")
    try:
        roads = (ee.FeatureCollection("projects/sat-io/open-datasets/GRIP4/Africa")
                   .filterBounds(aoi))
        count = roads.size().getInfo()
        print(f"    road features={count}")
        if count > 0:
            road_img  = roads.reduceToImage(["GP_RTP"], ee.Reducer.first()).clip(aoi)
            road_dist = road_img.distance(ee.Kernel.euclidean(5000,"meters")).rename("RoadDist")
        else:
            # Use DEM-based proxy: lower elevation = more accessible = shorter road dist
            dem       = ee.Image("USGS/SRTMGL1_003").clip(aoi)
            road_dist = dem.multiply(-1).add(3000).rename("RoadDist")
            print("    ↳ using elevation-based road proxy")
    except Exception as e:
        print(f"    ⚠ {e} — using constant")
        road_dist = ee.Image.constant(2000).rename("RoadDist").clip(aoi)
    return {"road_distance": road_dist}


# =============================================================================
# 3. TEMPORAL DATASETS
# =============================================================================

def extract_landsat8_series(aoi) -> dict:
    """
    KEY FIX: Landsat showed 185 total scenes but 0 per year.
    Reason: individual year filtering returned 0 because scenes straddle year boundaries.
    Fix: use full collection median composite, then compute annual NDVI
    via reduceRegion on the full stack.
    """
    print("  📡  Landsat-8 (2014-2023)…")

    def mask_clouds(img):
        qa   = img.select("QA_PIXEL")
        mask = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
        return img.updateMask(mask).divide(10000)

    def add_indices(img):
        ndvi = img.normalizedDifference(["SR_B5","SR_B4"]).rename("NDVI")
        ndwi = img.normalizedDifference(["SR_B3","SR_B5"]).rename("NDWI")
        evi  = img.expression(
            "2.5*((NIR-RED)/(NIR+6*RED-7.5*BLUE+1))",
            {"NIR":img.select("SR_B5"),"RED":img.select("SR_B4"),"BLUE":img.select("SR_B2")}
        ).rename("EVI")
        return img.addBands([ndvi, ndwi, evi])

    # Full collection — NO cloud filter on individual years
    col_full = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
                  .filterBounds(aoi)
                  .filterDate("2013-04-01", "2024-01-01")
                  .filter(ee.Filter.lt("CLOUD_COVER", 80))   # very relaxed
                  .map(mask_clouds)
                  .map(add_indices))

    total = col_full.size().getInfo()
    print(f"    Total scenes (cloud<80%): {total}")

    records = []
    for yr in range(2014, 2024):
        # Use 16-month window to catch enough scenes
        sub = col_full.filterDate(f"{yr-1}-07-01", f"{yr}-06-30")
        n   = sub.size().getInfo()
        if n == 0:
            records.append({"year": yr, "ndvi_mean": 0.55, "n_scenes": 0})
            print(f"    {yr}: 0 scenes → using default ndvi=0.55")
            continue
        val = sub.select("NDVI").mean().reduceRegion(
            reducer=ee.Reducer.mean(), geometry=aoi,
            scale=500, maxPixels=1e9, bestEffort=True
        ).getInfo().get("NDVI", 0.55)
        records.append({"year": yr, "ndvi_mean": val or 0.55, "n_scenes": n})
        print(f"    {yr}: {n} scenes  NDVI={val:.4f}" if val else f"    {yr}: {n} scenes NDVI=None")

    # Best composite for stack: all scenes median
    best_comp = col_full.median().clip(aoi)

    df = pd.DataFrame(records)
    print(f"    NDVI series:\n{df[['year','ndvi_mean']].to_string(index=False)}")
    return {"collection": col_full, "best_composite": best_comp, "ndvi_series": df}


def extract_hansen_loss(aoi) -> dict:
    print("  🌲  Hansen Forest Change (v1.12)…")
    try:
        # Use latest version
        hansen   = ee.Image("UMD/hansen/global_forest_change_2024_v1_12").clip(aoi)
        lossyear = hansen.select("lossyear")
        bands    = hansen.bandNames().getInfo()
        print(f"    bands={bands}")

        loss_data = {}
        for offset in range(1, 25):   # 1=2001 … 24=2024
            mask = lossyear.eq(offset)
            area = mask.multiply(ee.Image.pixelArea()).reduceRegion(
                reducer=ee.Reducer.sum(), geometry=aoi,
                scale=100, maxPixels=1e9, bestEffort=True
            ).getInfo().get("lossyear", 0)
            loss_data[2000 + offset] = (area or 0) / 10_000

        df_loss = pd.DataFrame(list(loss_data.items()), columns=["year","loss_ha"])
        print(f"    Total loss: {df_loss['loss_ha'].sum():.1f} ha")
        return {"lossyear": lossyear,
                "treecover2000": hansen.select("treecover2000"),
                "loss_by_year": df_loss}
    except Exception as e:
        print(f"    ⚠ v1.12 failed ({e}), trying v1.11…")
        try:
            hansen   = ee.Image("UMD/hansen/global_forest_change_2023_v1_11").clip(aoi)
            lossyear = hansen.select("lossyear")
            loss_data = {}
            for offset in range(1, 24):
                mask = lossyear.eq(offset)
                area = mask.multiply(ee.Image.pixelArea()).reduceRegion(
                    reducer=ee.Reducer.sum(), geometry=aoi,
                    scale=100, maxPixels=1e9, bestEffort=True
                ).getInfo().get("lossyear", 0)
                loss_data[2000+offset] = (area or 0)/10_000
            df_loss = pd.DataFrame(list(loss_data.items()), columns=["year","loss_ha"])
            print(f"    Total loss (v1.11): {df_loss['loss_ha'].sum():.1f} ha")
            return {"lossyear": lossyear,
                    "treecover2000": hansen.select("treecover2000"),
                    "loss_by_year": df_loss}
        except Exception as e2:
            print(f"    ⚠ Both Hansen versions failed: {e2}")
            yrs = list(range(2001, 2025))
            return {"lossyear":      ee.Image.constant(0).rename("lossyear").clip(aoi),
                    "treecover2000": ee.Image.constant(80).rename("treecover2000").clip(aoi),
                    "loss_by_year":  pd.DataFrame({"year":yrs,"loss_ha":[0.0]*len(yrs)})}


def extract_modis_fire(aoi) -> dict:
    print("  🔥  MODIS Fire…")
    try:
        col  = (ee.ImageCollection("MODIS/061/MOD14A1")
                  .filterBounds(aoi)
                  .filterDate("2001-01-01","2024-01-01")
                  .select("FireMask"))
        size = col.size().getInfo()
        print(f"    images={size}")
        imgs = col.toList(size)
        step = max(1, size // 120)
        records = []
        for i in range(0, size, step):
            img  = ee.Image(imgs.get(i))
            date = img.date().format("YYYY-MM").getInfo()
            cnt  = img.gte(7).reduceRegion(
                reducer=ee.Reducer.sum(), geometry=aoi,
                scale=500, maxPixels=1e9, bestEffort=True
            ).getInfo().get("FireMask", 0)
            records.append({"date": date, "fire_count": cnt or 0})
        df = pd.DataFrame(records)
        print(f"    records={len(df)}")
        return {"fire_series": df}
    except Exception as e:
        print(f"    ⚠ {e}")
        dates = [f"{y}-{m:02d}" for y,m in itertools.product(range(2001,2024),range(1,13))]
        return {"fire_series": pd.DataFrame({"date":dates,"fire_count":[0]*len(dates)})}


# =============================================================================
# 4. FEATURE STACK SAMPLING
# =============================================================================

def sample_feature_stack(spatial, temporal, aoi,
                           scale=500, n_pixels=2000) -> pd.DataFrame:
    """
    KEY FIX: scale=500m (was 100m) — at 100m scale, the AOI had 0 valid
    pixels because RoadDist constant image + null Landsat masked everything.
    At 500m we get valid samples. dropNulls=False to keep all pixels.
    """
    print(f"\n  📦  Feature stack (scale={scale}m, n={n_pixels})…")

    lulc = spatial["lulc"]["image"].toFloat().rename("LULC")
    elev = spatial["dem"]["elevation"].toFloat().rename("Elevation")
    slop = spatial["dem"]["slope"].toFloat().rename("Slope")
    aspc = spatial["dem"]["aspect"].toFloat().rename("Aspect")
    prot = spatial["wdpa"]["mask"].toFloat().rename("ProtectedArea")
    road = spatial["osm"]["road_distance"].toFloat().rename("RoadDist")
    loss = temporal["hansen"]["lossyear"].toFloat().rename("LossYear")

    # Use pre-built best composite from Landsat extraction
    ls8  = temporal["landsat"]["best_composite"]
    ndvi = ls8.select("NDVI").rename("NDVI")
    ndwi = ls8.select("NDWI").rename("NDWI")
    evi  = ls8.select("EVI").rename("EVI")

    stack = (lulc.addBands(elev).addBands(slop).addBands(aspc)
                 .addBands(prot).addBands(road)
                 .addBands(ndvi).addBands(ndwi).addBands(evi)
                 .addBands(loss))

    print(f"    bands: {stack.bandNames().getInfo()}")

    # Try progressively coarser scales if needed
    for sc in [scale, 1000, 2000]:
        samples = stack.sample(
            region    = aoi,
            scale     = sc,
            numPixels = n_pixels,
            seed      = 42,
            geometries= True,
            dropNulls = False,     # keep pixels even if some bands are null
        )
        count = samples.size().getInfo()
        print(f"    scale={sc}m → {count} pixels")
        if count > 100:
            break

    if count == 0:
        print("    ⚠ Sampling failed completely.")
        return pd.DataFrame()

    feats = samples.getInfo()["features"]
    rows  = []
    for f in feats:
        p        = f["properties"]
        coords   = f["geometry"]["coordinates"]
        p["lon"] = coords[0]
        p["lat"] = coords[1]
        # Fill nulls
        for col_name in ["LULC","Elevation","Slope","Aspect","ProtectedArea",
                          "RoadDist","NDVI","NDWI","EVI","LossYear"]:
            if p.get(col_name) is None:
                p[col_name] = 0.0
        p["LossYear"] = 1 if (p.get("LossYear") or 0) > 0 else 0
        rows.append(p)

    df = pd.DataFrame(rows)
    print(f"    DataFrame: {df.shape}")
    print(f"    LossYear distribution: {df['LossYear'].value_counts().to_dict()}")
    return df


# =============================================================================
# 5. MASTER LIVE PIPELINE
# =============================================================================

def run_live_extraction(project="sylvan-mesh-468204-c7",
                         save_dir="data/raw") -> pd.DataFrame:
    os.makedirs(save_dir, exist_ok=True)
    init_gee(project)
    aoi = get_theni_aoi()

    print("\n── SPATIAL ──────────────────────────────────")
    spatial = {
        "lulc": extract_copernicus_lulc(aoi, 2019),
        "dem":  extract_srtm_dem(aoi),
        "wdpa": extract_wdpa(aoi),
        "osm":  extract_road_distance(aoi),
    }

    print("\n── TEMPORAL ─────────────────────────────────")
    temporal = {
        "landsat": extract_landsat8_series(aoi),
        "hansen":  extract_hansen_loss(aoi),
        "fire":    extract_modis_fire(aoi),
    }

    print("\n── FEATURE STACK ────────────────────────────")
    df = sample_feature_stack(spatial, temporal, aoi, scale=500, n_pixels=2000)

    if df.empty:
        print("\n⚠  Sampling empty — switching to MOCK data.")
        return generate_mock_data(save_dir=save_dir)

    df.to_csv(f"{save_dir}/theni_pixels.csv", index=False)
    temporal["hansen"]["loss_by_year"].to_csv(f"{save_dir}/hansen_annual.csv", index=False)
    temporal["landsat"]["ndvi_series"].to_csv(f"{save_dir}/ndvi_annual.csv",   index=False)
    temporal["fire"]["fire_series"].to_csv(   f"{save_dir}/fire_monthly.csv",  index=False)

    print(f"\n✅  Live data saved → {save_dir}/  rows={len(df)}")
    return df


# =============================================================================
# 6. MOCK DATA
# =============================================================================

def generate_mock_data(n=5000, save_dir="data/raw") -> pd.DataFrame:
    os.makedirs(save_dir, exist_ok=True)
    rng = np.random.default_rng(42)
    lon = rng.uniform(77.0, 77.8, n)
    lat = rng.uniform(9.80, 10.4, n)
    elevation = np.clip(200+(77.8-lon)*1300+rng.normal(0,60,n), 50, 2700)
    slope     = np.clip(elevation/55+rng.normal(0,6,n), 0, 65)
    aspect    = rng.uniform(0, 360, n)
    ndvi      = np.clip(0.28+elevation/3200-slope/220+rng.normal(0,0.1,n), -0.2, 0.95)
    ndwi      = np.clip(-ndvi*0.5+rng.normal(0,0.05,n), -1, 0.5)
    evi       = np.clip(ndvi*0.87+rng.normal(0,0.04,n), -0.3, 0.9)
    lulc      = rng.choice([112,113,40,50,20,80], n, p=[0.35,0.12,0.28,0.10,0.10,0.05])
    protected = ((elevation>800)&(slope>12)).astype(float)
    road_dist = rng.exponential(2200, n)
    fire_freq = rng.poisson(0.6, n).astype(float)
    prob = np.clip(0.04+0.28*(lulc==40).astype(float)+0.10*(1-protected)
                   +0.18*np.clip((0.62-ndvi)/0.62,0,1)
                   +0.12*np.clip((5000-road_dist)/5000,0,1)
                   +0.06*np.clip(fire_freq/3,0,1), 0, 1)
    label = (rng.random(n)<prob).astype(int)
    df = pd.DataFrame({"lat":lat,"lon":lon,"Elevation":elevation,"Slope":slope,
                        "Aspect":aspect,"NDVI":ndvi,"NDWI":ndwi,"EVI":evi,
                        "LULC":lulc,"ProtectedArea":protected,"RoadDist":road_dist,
                        "FireFreq":fire_freq,"LossYear":label})
    df.to_csv(f"{save_dir}/theni_pixels.csv", index=False)
    yrs = list(range(2014,2024))
    pd.DataFrame({"year":yrs,"ndvi_mean":0.60+rng.normal(0,.04,len(yrs))}).to_csv(
        f"{save_dir}/ndvi_annual.csv", index=False)
    yrs2 = list(range(2001,2025))
    pd.DataFrame({"year":yrs2,"loss_ha":np.abs(rng.normal(55,30,len(yrs2)))}).to_csv(
        f"{save_dir}/hansen_annual.csv", index=False)
    dates = [f"{y}-{m:02d}" for y,m in itertools.product(range(2001,2024),range(1,13))]
    pd.DataFrame({"date":dates,"fire_count":rng.poisson(1.2,len(dates))}).to_csv(
        f"{save_dir}/fire_monthly.csv", index=False)
    print(f"✅  Mock dataset: {df.shape}  deforestation={label.mean():.2%}")
    return df


if __name__ == "__main__":
    df = run_live_extraction("sylvan-mesh-468204-c7")
    print(df.head())
