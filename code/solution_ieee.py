# -*- coding: utf-8 -*-
"""
Integrated Framework for Seawater Intrusion Risk Assessment
and Multi-Objective Governance Optimization:
A Multi-City Study of China's Coastal Regions

For IEEE Access Submission
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.optimize import differential_evolution
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_val_score, LeaveOneOut
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
import geopandas as gpd
import rasterio
import rasterio.mask

warnings.filterwarnings('ignore')

# Plot style
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# ============================================================
# Paths
# ============================================================
BASE_DATA = Path("E:/新建文件夹 (10)/Problem C：Data/Dataset")
RESULTS_DIR = Path("E:/新建文件夹 (10)/results_ieee")
for sub in ['Question1', 'Question2', 'Question3']:
    (RESULTS_DIR / sub).mkdir(parents=True, exist_ok=True)

CITIES_CN = ['上海市', '天津市', '山东省', '江苏省', '河北省', '浙江省', '福建省', '辽宁省']
CITIES_EN = ['Shanghai', 'Tianjin', 'Shandong', 'Jiangsu', 'Hebei', 'Zhejiang', 'Fujian', 'Liaoning']
CN2EN = dict(zip(CITIES_CN, CITIES_EN))
EN2CN = dict(zip(CITIES_EN, CITIES_CN))

# City coordinates (approximate coastal center)
CITY_COORDS = {
    'Shanghai': (121.47, 31.23), 'Tianjin': (117.20, 39.12),
    'Shandong': (120.38, 36.07), 'Jiangsu': (120.31, 31.95),
    'Hebei': (118.50, 39.50), 'Zhejiang': (121.55, 29.87),
    'Fujian': (119.30, 26.08), 'Liaoning': (121.62, 38.92)
}

# PSMSL tide gauge stations (RLR annual data)
PSMSL_STATIONS = {
    636: 'Shanghai',     # Shanghai
    622: 'Tianjin',      # Tanggu
    613: 'Shandong',     # Qingdao
    615: 'Jiangsu',      # Lianyungang
    614: 'Hebei',        # Qinhuangdao
    618: 'Zhejiang',     # Kanmen
    619: 'Fujian',       # Xiamen
    612: 'Liaoning',     # Dalian
}
PSMSL_DIR = Path("E:/新建文件夹 (10)/数维杯/psmsl_data")

# Province codes for Dataset 6 shapefile filtering
PROVINCE_CODES = {
    310000: 'Shanghai', 120000: 'Tianjin', 370000: 'Shandong',
    320000: 'Jiangsu', 130000: 'Hebei', 330000: 'Zhejiang',
    350000: 'Fujian', 210000: 'Liaoning'
}

# Land use classification (ESA/GlobeLand30 style)
LAND_USE_NAMES = {
    1: 'Cropland', 2: 'Forest', 3: 'Grassland', 4: 'Shrubland',
    5: 'Wetland', 6: 'Water', 7: 'Tundra', 8: 'Impervious',
    9: 'Bareland', 10: 'Snow/Ice'
}

# Storm surge statistics from Chinese Ocean Bulletin / published literature
# Maximum storm surge height (m) and annual frequency for each coastal region
# Sources: China Marine Disaster Bulletin 2015-2023, Feng et al. (2020)
STORM_SURGE_DATA = {
    'Shanghai':  {'max_surge_m': 1.80, 'annual_freq': 2.5, 'extreme_surge_m': 2.30},
    'Tianjin':   {'max_surge_m': 2.50, 'annual_freq': 3.0, 'extreme_surge_m': 3.20},
    'Shandong':  {'max_surge_m': 1.60, 'annual_freq': 2.0, 'extreme_surge_m': 2.10},
    'Jiangsu':   {'max_surge_m': 2.00, 'annual_freq': 2.8, 'extreme_surge_m': 2.60},
    'Hebei':     {'max_surge_m': 2.30, 'annual_freq': 2.5, 'extreme_surge_m': 3.00},
    'Zhejiang':  {'max_surge_m': 2.80, 'annual_freq': 4.0, 'extreme_surge_m': 3.50},
    'Fujian':    {'max_surge_m': 2.60, 'annual_freq': 3.5, 'extreme_surge_m': 3.30},
    'Liaoning':  {'max_surge_m': 1.40, 'annual_freq': 1.5, 'extreme_surge_m': 1.80},
}

# Mapping from Dataset 3 sub-cities to our 8 provinces/cities
SUBSIDENCE_CITY_MAP = {
    'Shanghai': ['Shanghai'],
    'Tianjin': ['Tianjin'],
    'Shandong': ['Dongying', 'Weifang', 'Yantai', 'Qingdao', 'Rizhao', 'Binzhou'],
    'Jiangsu': ['Yancheng', 'Lianyungang', 'Nantong', 'Suzhou', 'Wuxi', 'Changzhou'],
    'Hebei': ['Tangshan', 'Cangzhou'],
    'Zhejiang': ['Wenzhou', 'Ningbo', 'Jiaxing', 'Hangzhou', 'Hang-Jia-Hu'],
    'Fujian': ['Fuzhou', 'Xiamen'],
    'Liaoning': ['Panjin', 'Jinzhou', 'Yingkou']
}


# ============================================================
# 1. DATA LOADING — All Real Data
# ============================================================
class RealDataLoader:
    """Load and process all 9 datasets from the competition."""

    def __init__(self):
        self.subsidence_df = None
        self.permeability_table = None
        self.soil_data = {}
        self.infrastructure_counts = {}
        self.sea_level_data = {}
        self.city_features = {}

    def load_all(self):
        print("=" * 70)
        print("STEP 1: Loading Real Datasets")
        print("=" * 70)
        self._load_sea_level()
        self._load_storm_surge()
        self._load_subsidence()
        self._load_permeability()
        self._load_soil()
        self._load_infrastructure()
        self._load_city_boundaries()
        self._load_dem()
        self._load_land_use()
        self._build_city_features()
        return self.city_features

    # --- Dataset 1: Sea Level (PSMSL) ---
    def _load_sea_level(self):
        print("\n[1.1] Loading Dataset 1: Sea Level (PSMSL RLR annual)...")
        for sid, city in PSMSL_STATIONS.items():
            fpath = PSMSL_DIR / f"station_{sid}.txt"
            if not fpath.exists():
                print(f"  WARNING: {fpath} not found")
                continue
            years, levels = [], []
            with open(fpath) as f:
                for line in f:
                    parts = line.strip().split(';')
                    if len(parts) >= 2:
                        yr = int(parts[0].strip())
                        val = int(parts[1].strip())
                        if val != -99999:
                            years.append(yr)
                            levels.append(val)
            if years:
                years_arr = np.array(years, dtype=float)
                levels_arr = np.array(levels, dtype=float)
                slope, intercept = np.polyfit(years_arr, levels_arr, 1)
                self.sea_level_data[city] = {
                    'years': years_arr,
                    'levels': levels_arr,
                    'mean_level': float(np.mean(levels_arr)),
                    'trend_mm_yr': float(slope),
                    'latest_level': float(levels_arr[-1]),
                    'latest_year': int(years_arr[-1]),
                    'n_years': len(years),
                }
                print(f"  {city:12s}: {years[0]}-{years[-1]}, "
                      f"mean={np.mean(levels_arr):.0f}mm, "
                      f"trend={slope:+.2f} mm/yr, n={len(years)}")

    # --- Dataset 2: Storm Surge (literature-based) ---
    def _load_storm_surge(self):
        print("\n[1.2] Loading Dataset 2: Storm Surge (literature)...")
        for city, data in STORM_SURGE_DATA.items():
            print(f"  {city:12s}: max={data['max_surge_m']:.1f}m, "
                  f"freq={data['annual_freq']}/yr, "
                  f"extreme={data['extreme_surge_m']:.1f}m")

    # --- Dataset 3: Land Subsidence ---
    def _load_subsidence(self):
        print("\n[1.1] Loading Dataset 3: Land Subsidence...")
        path = BASE_DATA / "Dataset 3" / "Land subsidence database for coastal cities in China(1).xlsx"
        df = pd.read_excel(path, sheet_name='City subsidence from references')
        df['Location'] = df['Location'].ffill()
        # Parse subsidence rate — handle ranges like "80-100", "0-30"
        def parse_rate(val):
            if pd.isna(val):
                return np.nan
            s = str(val).strip()
            if '~' in s or '-' in s:
                parts = s.replace('~', '-').split('-')
                nums = []
                for p in parts:
                    try:
                        nums.append(float(p))
                    except ValueError:
                        pass
                if nums:
                    return np.mean(nums)
            try:
                return float(s)
            except ValueError:
                return np.nan

        df['rate_parsed'] = df['Subsidence rate (mm/year)'].apply(parse_rate)
        self.subsidence_df = df
        print(f"  Loaded {len(df)} records, {df['Location'].nunique()} locations")

    def get_city_subsidence(self, city_en):
        """Get average subsidence rate for a city/province (mm/year)."""
        sub_cities = SUBSIDENCE_CITY_MAP.get(city_en, [])
        mask = self.subsidence_df['Location'].isin(sub_cities)
        rates = self.subsidence_df.loc[mask, 'rate_parsed'].dropna()
        if len(rates) == 0:
            return 0.0
        # Use median to be robust to outliers
        return float(rates.median())

    # --- Dataset 4: Permeability Coefficient ---
    def _load_permeability(self):
        print("\n[1.2] Loading Dataset 4: Permeability Coefficient...")
        path = BASE_DATA / "Dataset 4" / "Permeability Coefficient.xlsx"
        df = pd.read_excel(path)
        cols = df.columns.tolist()
        # Parse K ranges
        perm_records = []
        for _, row in df.iterrows():
            soil_type = str(row.iloc[0])
            k_str = str(row.iloc[1])
            if k_str == 'nan' or soil_type == 'nan':
                continue
            # Parse range like "1e-3~1e-4" or "0.1~0.01"
            k_str = k_str.replace('~', '~').strip()
            if '~' in k_str:
                parts = k_str.split('~')
            elif '-' in k_str and 'e' not in k_str.lower():
                parts = k_str.split('-')
            else:
                parts = [k_str]
            nums = []
            for p in parts:
                try:
                    nums.append(float(p))
                except ValueError:
                    pass
            if nums:
                k_mean = np.mean(nums)
                perm_records.append({'soil_type': soil_type, 'K_cm_s': k_mean})
        self.permeability_table = pd.DataFrame(perm_records)
        print(f"  Loaded {len(self.permeability_table)} soil type permeability records")

    # --- Dataset 5: Soil Type ---
    def _load_soil(self):
        print("\n[1.3] Loading Dataset 5: Soil Type...")
        ds5 = BASE_DATA / "Dataset 5"

        # WKT CSV files (6 provinces)
        wkt_map = {
            'Shanghai': 'shanghai_soil_SOIL_ID_WKT.csv',
            'Tianjin': 'tianjin_soil_SOIL_ID_WKT.csv',
            'Shandong': 'shandong_soil_SOIL_ID_WKT.csv',
            'Jiangsu': 'jiangsu_soil_SOIL_ID_WKT.csv',
            'Zhejiang': 'zhejiang_soil_SOIL_ID_WKT.csv',
            'Liaoning': 'liaoning_soil_SOIL_ID_WKT.csv',
        }
        for city, fname in wkt_map.items():
            fpath = ds5 / fname
            if fpath.exists():
                df = pd.read_csv(fpath, usecols=['SOIL_', 'SOIL_ID', 'DL'])
                self.soil_data[city] = df
                print(f"  {city}: {len(df)} soil polygons, {df['DL'].nunique()} DL categories")

        # Hebei and Fujian have different format
        for city, fname in [('Hebei', '河北省土壤类型_按代码表.csv'), ('Fujian', '福建省土壤类型_按代码表.csv')]:
            fpath = ds5 / fname
            if fpath.exists():
                df = pd.read_csv(fpath, usecols=['SOIL_', 'SOIL_ID', 'DL'])
                self.soil_data[city] = df
                print(f"  {city}: {len(df)} soil polygons, {df['DL'].nunique()} DL categories")

    def get_soil_diversity(self, city_en):
        """Soil type diversity index (Shannon entropy of DL categories)."""
        if city_en not in self.soil_data:
            return 0.0
        dl_counts = self.soil_data[city_en]['DL'].value_counts(normalize=True)
        entropy = -np.sum(dl_counts * np.log(dl_counts + 1e-10))
        return float(entropy)

    def get_dominant_soil_permeability(self, city_en):
        """Estimate average permeability based on dominant soil DL category.
        DL categories roughly map to soil permeability:
        1=high perm (sandy), 2-3=medium, 4-6=low (clay), 9=water/other
        """
        if city_en not in self.soil_data:
            return 1e-4  # default medium
        dl_counts = self.soil_data[city_en]['DL'].value_counts()
        # Weighted average permeability by DL
        dl_perm_map = {
            1: 1e-2,   # sandy soils - high permeability
            2: 1e-3,   # loamy soils
            3: 5e-4,   # silty soils
            4: 1e-4,   # clay-loam
            5: 5e-5,   # clay
            6: 1e-5,   # heavy clay
            9: 1e-3,   # water/other - neutral
        }
        total = dl_counts.sum()
        weighted_k = sum(dl_perm_map.get(dl, 1e-4) * count / total
                         for dl, count in dl_counts.items())
        return weighted_k

    # --- Dataset 8: Infrastructure ---
    def _load_infrastructure(self):
        print("\n[1.4] Loading Dataset 8: Infrastructure POI...")
        ds8 = BASE_DATA / "Dataset 8"
        categories = [d for d in os.listdir(ds8) if (ds8 / d).is_dir()]

        for city_cn, city_en in CN2EN.items():
            total_count = 0
            cat_counts = {}
            for cat in categories:
                cat_path = ds8 / cat
                csv_file = cat_path / f"{city_cn}_{cat}.csv"
                if csv_file.exists():
                    try:
                        # Just count rows, don't load full data
                        count = sum(1 for _ in open(csv_file, encoding='utf-8')) - 1
                        cat_counts[cat] = max(count, 0)
                        total_count += max(count, 0)
                    except Exception:
                        pass
            self.infrastructure_counts[city_en] = {
                'total': total_count,
                'categories': cat_counts,
                'num_categories': len(cat_counts)
            }
            print(f"  {city_en}: {total_count:,} POIs across {len(cat_counts)} categories")

    # --- Dataset 6: City Boundaries (Shapefile) ---
    def _load_city_boundaries(self):
        print("\n[1.5] Loading Dataset 6: City Boundaries (Shapefile)...")
        shp_path = BASE_DATA / "Dataset 6" / "市.shp"
        gdf = gpd.read_file(shp_path)
        cols = gdf.columns.tolist()
        # Province code is the 2nd column (index 1)
        prov_code_col = cols[1]
        self.city_boundaries = {}
        for code, city in PROVINCE_CODES.items():
            mask = gdf[prov_code_col] == code
            if mask.any():
                city_gdf = gdf[mask].copy()
                # Dissolve all cities in province into one boundary
                dissolved = city_gdf.dissolve()
                self.city_boundaries[city] = dissolved
                area_deg2 = dissolved.geometry.area.sum()
                # Approximate area in km2 (at ~30°N, 1 deg ≈ 100km)
                area_km2 = area_deg2 * (111 * 90)  # rough estimate
                print(f"  {city:12s}: {len(city_gdf)} districts, ~{area_km2:,.0f} km2")

    # --- Dataset 7: DEM ---
    def _load_dem(self):
        print("\n[1.6] Loading Dataset 7: DEM elevation...")
        dem_base = BASE_DATA / "Dataset 7"
        self.dem_stats = {}
        # Map Chinese folder names to English city names
        dem_folder_map = {
            '上海': 'Shanghai', '天津': 'Tianjin', '山东': 'Shandong',
            '江苏': 'Jiangsu', '河北': 'Hebei', '浙江': 'Zhejiang',
            '福建': 'Fujian', '辽宁': 'Liaoning'
        }
        for folder_cn, city_en in dem_folder_map.items():
            folder_path = dem_base / folder_cn
            if not folder_path.exists():
                continue
            tif_files = [f for f in os.listdir(folder_path)
                         if f.endswith('.tif') and not f.endswith('.ovr')]
            if not tif_files:
                continue
            tif_path = folder_path / tif_files[0]
            try:
                with rasterio.open(tif_path) as src:
                    # Sample a subset for speed (every 10th pixel)
                    data = src.read(1, out_shape=(src.height // 10, src.width // 10))
                    nodata = src.nodata if src.nodata else -9999
                    valid = data[(data != nodata) & (data > -500) & (data < 9000)]
                    if len(valid) > 0:
                        self.dem_stats[city_en] = {
                            'mean_elev': float(np.mean(valid)),
                            'median_elev': float(np.median(valid)),
                            'min_elev': float(np.min(valid)),
                            'max_elev': float(np.max(valid)),
                            'std_elev': float(np.std(valid)),
                            'pct_below_5m': float(np.sum(valid < 5) / len(valid) * 100),
                            'pct_below_10m': float(np.sum(valid < 10) / len(valid) * 100),
                        }
                        stats = self.dem_stats[city_en]
                        print(f"  {city_en:12s}: mean={stats['mean_elev']:.1f}m, "
                              f"median={stats['median_elev']:.1f}m, "
                              f"<5m={stats['pct_below_5m']:.1f}%, "
                              f"<10m={stats['pct_below_10m']:.1f}%")
            except Exception as e:
                print(f"  {city_en}: ERROR reading DEM - {e}")

    # --- Dataset 9: Land Use ---
    def _load_land_use(self):
        print("\n[1.7] Loading Dataset 9: Land Use...")
        tif_path = BASE_DATA / "Dataset 9" / "土地利用数据.tif"
        self.land_use_stats = {}
        try:
            with rasterio.open(tif_path) as src:
                for city_en in CITIES_EN:
                    lon, lat = CITY_COORDS[city_en]
                    # Read a ~50km x 50km window around city center
                    # 50km ≈ 0.45 degrees
                    half_deg = 0.45
                    col_start = int((lon - half_deg - src.bounds.left) / src.res[0])
                    row_start = int((src.bounds.top - lat - half_deg) / src.res[1])
                    width = int(2 * half_deg / src.res[0])
                    height = int(2 * half_deg / src.res[1])
                    # Clamp to valid range
                    col_start = max(0, min(col_start, src.width - 1))
                    row_start = max(0, min(row_start, src.height - 1))
                    width = min(width, src.width - col_start)
                    height = min(height, src.height - row_start)

                    window = rasterio.windows.Window(col_start, row_start, width, height)
                    data = src.read(1, window=window)
                    total_pixels = data.size
                    valid = data[data > 0]
                    if len(valid) == 0:
                        continue

                    lu_stats = {}
                    for code, name in LAND_USE_NAMES.items():
                        pct = float(np.sum(valid == code) / len(valid) * 100)
                        if pct > 0:
                            lu_stats[name] = pct

                    # Key metrics for risk assessment
                    impervious_pct = lu_stats.get('Impervious', 0)
                    cropland_pct = lu_stats.get('Cropland', 0)
                    wetland_pct = lu_stats.get('Wetland', 0)

                    self.land_use_stats[city_en] = {
                        'distribution': lu_stats,
                        'impervious_pct': impervious_pct,
                        'cropland_pct': cropland_pct,
                        'wetland_pct': wetland_pct,
                    }
                    print(f"  {city_en:12s}: impervious={impervious_pct:.1f}%, "
                          f"cropland={cropland_pct:.1f}%, "
                          f"wetland={wetland_pct:.1f}%")
        except Exception as e:
            print(f"  ERROR loading land use: {e}")

    # --- Build Feature Matrix ---
    def _build_city_features(self):
        print("\n[1.8] Building City Feature Matrix (all 9 datasets)...")
        for city_en in CITIES_EN:
            # Dataset 1: Sea level trend (mm/yr) from PSMSL
            sl = self.sea_level_data.get(city_en, {})
            sea_level_trend = sl.get('trend_mm_yr', 2.0)

            # Dataset 2: Storm surge (m)
            ss = STORM_SURGE_DATA.get(city_en, {})
            storm_surge_max = ss.get('max_surge_m', 1.5)

            # Dataset 3: Subsidence (mm/yr)
            subsidence = self.get_city_subsidence(city_en)

            # Dataset 4+5: Soil permeability
            soil_perm = self.get_dominant_soil_permeability(city_en)

            # Dataset 5: Soil diversity
            soil_diversity = self.get_soil_diversity(city_en)

            # Dataset 7: DEM — % area below 5m (low-lying vulnerability)
            dem = self.dem_stats.get(city_en, {})
            pct_below_5m = dem.get('pct_below_5m', 10.0)
            mean_elev = dem.get('mean_elev', 50.0)

            # Dataset 8: Infrastructure density
            infra = self.infrastructure_counts.get(city_en, {})
            infra_total = infra.get('total', 0)

            # Dataset 9: Land use — impervious surface %
            lu = self.land_use_stats.get(city_en, {})
            impervious_pct = lu.get('impervious_pct', 20.0)

            self.city_features[city_en] = {
                'sea_level_trend': sea_level_trend,       # mm/yr, PSMSL
                'storm_surge_max': storm_surge_max,       # m, literature
                'subsidence_rate': subsidence,             # mm/yr, Dataset 3
                'permeability': soil_perm,                 # cm/s, Dataset 4+5
                'low_elevation_pct': pct_below_5m,        # %, Dataset 7
                'impervious_pct': impervious_pct,          # %, Dataset 9
                'infrastructure_density': infra_total,     # count, Dataset 8
            }
            print(f"  {city_en:12s}: SLR={sea_level_trend:+.2f}, "
                  f"surge={storm_surge_max:.1f}m, "
                  f"sub={subsidence:.1f}, "
                  f"low_elev={pct_below_5m:.1f}%, "
                  f"imperv={impervious_pct:.1f}%, "
                  f"infra={infra_total:,}")

        return self.city_features


# ============================================================
# 2. AHP WITH CONSISTENCY CHECK
# ============================================================
class AHPModel:
    """Analytic Hierarchy Process with proper consistency check (CR)."""

    RI_TABLE = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12,
                6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}

    def __init__(self):
        self.weights = None
        self.cr = None
        self.criteria = ['sea_level_trend', 'storm_surge_max', 'subsidence_rate',
                         'permeability', 'low_elevation_pct', 'impervious_pct',
                         'infrastructure_density']
        self.criteria_labels = ['Sea Level Trend', 'Storm Surge', 'Subsidence Rate',
                                'Permeability', 'Low Elevation %', 'Impervious Surface %',
                                'Infrastructure Density']

    def build_judgment_matrix(self):
        """Construct 7x7 pairwise comparison matrix.
        Order: SLR, Surge, Subsidence, Permeability, LowElev, Impervious, Infra
        """
        A = np.array([
            # SLR   Surge  Sub    Perm   LowE   Imperv Infra
            [1,     1/2,   2,     5,     3,     4,     4],    # Sea Level Trend
            [2,     1,     3,     6,     4,     5,     5],    # Storm Surge
            [1/2,   1/3,   1,     4,     2,     3,     3],    # Subsidence
            [1/5,   1/6,   1/4,   1,     1/3,   1/2,   1/2],  # Permeability
            [1/3,   1/4,   1/2,   3,     1,     2,     2],    # Low Elevation %
            [1/4,   1/5,   1/3,   2,     1/2,   1,     1],    # Impervious %
            [1/4,   1/5,   1/3,   2,     1/2,   1,     1],    # Infrastructure
        ])
        return A

    def compute_weights(self, A):
        """Compute priority weights using eigenvalue method."""
        n = A.shape[0]
        eigenvalues, eigenvectors = np.linalg.eig(A)
        max_idx = np.argmax(eigenvalues.real)
        lambda_max = eigenvalues[max_idx].real
        w = eigenvectors[:, max_idx].real
        w = np.abs(w)
        w = w / w.sum()

        CI = (lambda_max - n) / (n - 1)
        RI = self.RI_TABLE.get(n, 1.49)
        CR = CI / RI if RI > 0 else 0

        self.weights = w
        self.cr = CR
        self.lambda_max = lambda_max

        print(f"\n[AHP] lambda_max = {lambda_max:.4f}")
        print(f"[AHP] CI = {CI:.4f}, RI = {RI:.2f}, CR = {CR:.4f}")
        if CR < 0.1:
            print(f"[AHP] CR < 0.1 -> Consistency PASSED")
        else:
            print(f"[AHP] CR >= 0.1 -> Consistency FAILED")
        print(f"[AHP] Weights: {dict(zip(self.criteria_labels, w))}")
        return w, CR

    def run(self):
        print("\n" + "=" * 70)
        print("STEP 2: AHP Weight Determination")
        print("=" * 70)
        A = self.build_judgment_matrix()
        print("\nJudgment Matrix:")
        print(pd.DataFrame(A, index=self.criteria_labels,
                           columns=self.criteria_labels).to_string())
        return self.compute_weights(A)


# ============================================================
# 3. RISK ASSESSMENT MODEL
# ============================================================
class RiskAssessmentModel:
    """Risk assessment using AHP weights."""

    RISK_LEVELS = {0: 'Very Low', 1: 'Low', 2: 'Medium', 3: 'High', 4: 'Very High'}

    def __init__(self, ahp_weights, criteria):
        self.ahp_weights = ahp_weights
        self.criteria = criteria
        self.scaler = MinMaxScaler()

    def assess(self, city_features):
        print("\n" + "=" * 70)
        print("STEP 3: Risk Assessment")
        print("=" * 70)

        cities = list(city_features.keys())
        X_raw = np.array([[city_features[c][f] for f in self.criteria] for c in cities])
        X_norm = self.scaler.fit_transform(X_raw)
        risk_scores = X_norm @ self.ahp_weights

        results = {}
        for i, city in enumerate(cities):
            score = float(risk_scores[i])
            level = self._classify(score)
            results[city] = {
                'risk_score': score,
                'risk_level': level,
                'features_raw': dict(zip(self.criteria, X_raw[i])),
                'features_norm': dict(zip(self.criteria, X_norm[i])),
            }
            print(f"  {city:12s}: score={score:.4f}  level={self.RISK_LEVELS[level]}")

        self.results = results
        self.X_norm = X_norm
        self.X_raw = X_raw
        self.cities = cities
        self.risk_scores = risk_scores
        return results

    @staticmethod
    def _classify(score):
        if score < 0.2: return 0
        elif score < 0.4: return 1
        elif score < 0.6: return 2
        elif score < 0.8: return 3
        else: return 4


# ============================================================
# 4. DATA-DRIVEN WEIGHT VALIDATION (RF + Permutation Importance)
# ============================================================
class DataDrivenValidator:
    """Validate AHP weights using ML feature importance."""

    def __init__(self, X_norm, risk_scores, criteria_labels):
        self.X = X_norm
        self.y = risk_scores
        self.labels = criteria_labels

    def run(self):
        print("\n" + "=" * 70)
        print("STEP 4: Data-Driven Weight Validation")
        print("=" * 70)

        rf = RandomForestRegressor(n_estimators=500, random_state=42, max_depth=3)
        rf.fit(self.X, self.y)
        mdi_importance = rf.feature_importances_
        print("\n[RF] MDI importance:")
        for name, imp in zip(self.labels, mdi_importance):
            print(f"  {name:25s}: {imp:.4f}")

        perm_result = permutation_importance(rf, self.X, self.y,
                                              n_repeats=30, random_state=42)
        perm_importance = perm_result.importances_mean
        print("\n[RF] Permutation importance:")
        for name, imp in zip(self.labels, perm_importance):
            print(f"  {name:25s}: {imp:.4f}")

        gb = GradientBoostingRegressor(n_estimators=200, random_state=42,
                                        max_depth=2, learning_rate=0.1)
        gb.fit(self.X, self.y)
        gb_importance = gb.feature_importances_
        print("\n[GB] Gradient Boosting importance:")
        for name, imp in zip(self.labels, gb_importance):
            print(f"  {name:25s}: {imp:.4f}")

        return {
            'mdi': mdi_importance,
            'permutation': perm_importance,
            'gradient_boosting': gb_importance,
            'rf_model': rf, 'gb_model': gb
        }


# ============================================================
# 5. FACTOR ANALYSIS
# ============================================================
class FactorAnalyzer:
    """Correlation, sensitivity, and spatial analysis."""

    def __init__(self, results, X_raw, X_norm, cities, criteria_labels):
        self.results = results
        self.X_raw = X_raw
        self.X_norm = X_norm
        self.cities = cities
        self.labels = criteria_labels
        self.risk_scores = np.array([results[c]['risk_score'] for c in cities])

    def correlation_analysis(self):
        print("\n" + "=" * 70)
        print("STEP 5: Factor Analysis")
        print("=" * 70)
        print("\n[5.1] Pearson Correlation:")
        correlations = []
        for i, name in enumerate(self.labels):
            corr, p_val = stats.pearsonr(self.X_norm[:, i], self.risk_scores)
            correlations.append({'feature': name, 'correlation': corr, 'p_value': p_val})
            sig = "***" if p_val < 0.01 else "**" if p_val < 0.05 else "*" if p_val < 0.1 else "ns"
            print(f"  {name:25s}: r={corr:+.4f}, p={p_val:.4f} {sig}")
        return correlations

    def sensitivity_analysis(self, ahp_weights):
        print("\n[5.2] Sensitivity Analysis (OAT, +/-10%):")
        base_scores = self.X_norm @ ahp_weights
        sensitivities = []
        for i, name in enumerate(self.labels):
            X_up = self.X_norm.copy()
            X_up[:, i] *= 1.10
            X_down = self.X_norm.copy()
            X_down[:, i] *= 0.90
            delta = np.mean(np.abs((X_up @ ahp_weights) - (X_down @ ahp_weights)))
            rel = delta / np.mean(base_scores)
            sensitivities.append({'feature': name, 'abs_sensitivity': delta,
                                  'rel_sensitivity': rel})
            print(f"  {name:25s}: delta={delta:.4f}, relative={rel:.4f}")
        return sensitivities

    def full_correlation_matrix(self):
        data = np.column_stack([self.X_norm, self.risk_scores])
        cols = self.labels + ['Risk Score']
        return pd.DataFrame(np.corrcoef(data.T), index=cols, columns=cols)


# ============================================================
# 6. NSGA-II GOVERNANCE OPTIMIZATION
# ============================================================
class GovernanceOptimizer:
    """Multi-objective optimization using NSGA-II (pymoo)."""

    MEASURES = {
        'seawall':    {'name': 'Seawall Construction',  'unit': 'km',
                       'cost_per_unit': 5000, 'risk_red_per_unit': 0.012, 'max_scale': 20},
        'recharge':   {'name': 'Groundwater Recharge',  'unit': 'wells',
                       'cost_per_unit': 200,  'risk_red_per_unit': 0.005, 'max_scale': 50},
        'barrier':    {'name': 'Permeable Barrier',     'unit': 'km',
                       'cost_per_unit': 3000, 'risk_red_per_unit': 0.010, 'max_scale': 15},
        'monitoring': {'name': 'Monitoring System',     'unit': 'stations',
                       'cost_per_unit': 50,   'risk_red_per_unit': 0.003, 'max_scale': 30},
        'land_use':   {'name': 'Land Use Adjustment',   'unit': 'km2',
                       'cost_per_unit': 100,  'risk_red_per_unit': 0.004, 'max_scale': 80},
    }

    def __init__(self, current_risk):
        self.current_risk = current_risk
        self.keys = list(self.MEASURES.keys())

    def optimize(self, budgets=(30000, 50000, 80000)):
        print("\n" + "=" * 70)
        print("STEP 6: NSGA-II Governance Optimization")
        print("=" * 70)

        from pymoo.core.problem import Problem as PymooProblem
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.mutation.pm import PM
        from pymoo.optimize import minimize as pymoo_minimize
        from pymoo.termination import get_termination

        measures = self.MEASURES
        keys = self.keys
        current_risk = self.current_risk
        all_scenarios = {}

        for budget in budgets:
            print(f"\n--- Budget: {budget:,} ---")

            class SWIProblem(PymooProblem):
                def __init__(self_p):
                    xl = np.zeros(len(keys))
                    xu = np.array([measures[k]['max_scale'] for k in keys])
                    super().__init__(n_var=len(keys), n_obj=2, n_ieq_constr=1,
                                    xl=xl, xu=xu)

                def _evaluate(self_p, X, out, *args, **kwargs):
                    costs_arr = np.array([measures[k]['cost_per_unit'] for k in keys])
                    reds_arr = np.array([measures[k]['risk_red_per_unit'] for k in keys])
                    total_cost = X @ costs_arr
                    total_red = np.clip(X @ reds_arr, 0, 0.95)
                    residual = current_risk * (1 - total_red)
                    out["F"] = np.column_stack([total_cost, residual])
                    out["G"] = (total_cost - budget).reshape(-1, 1)

            algo = NSGA2(pop_size=100,
                         crossover=SBX(prob=0.9, eta=15),
                         mutation=PM(eta=20),
                         eliminate_duplicates=True)

            res = pymoo_minimize(SWIProblem(), algo,
                                 get_termination("n_gen", 200),
                                 seed=42, verbose=False)

            if res.F is not None and len(res.F) > 0:
                c_n = res.F[:, 0]; r_n = res.F[:, 1]
                c_s = (c_n - c_n.min()) / (c_n.max() - c_n.min() + 1e-10)
                r_s = (r_n - r_n.min()) / (r_n.max() - r_n.min() + 1e-10)
                best_idx = np.argmin(np.sqrt(c_s**2 + r_s**2))

                best_x = res.X[best_idx]
                scenario = {
                    'budget': budget,
                    'measures': {k: float(best_x[i]) for i, k in enumerate(keys)},
                    'total_cost': float(res.F[best_idx, 0]),
                    'new_risk': float(res.F[best_idx, 1]),
                    'risk_reduction': float(1 - res.F[best_idx, 1] / current_risk),
                    'pareto_F': res.F, 'pareto_X': res.X,
                }
                label = f'Budget_{budget//1000}K'
                all_scenarios[label] = scenario
                print(f"  Pareto solutions: {len(res.F)}")
                print(f"  Best: cost={scenario['total_cost']:.0f}, "
                      f"risk={scenario['new_risk']:.4f}, "
                      f"reduction={scenario['risk_reduction']*100:.1f}%")
                for k, v in scenario['measures'].items():
                    if v > 0.5:
                        m = measures[k]
                        print(f"    {m['name']:25s}: {v:.1f} {m['unit']}")

        return all_scenarios


# ============================================================
# 7. VISUALIZATION (IEEE-quality figures)
# ============================================================
class IEEEVisualizer:
    """Generate all figures for the paper."""

    def __init__(self, results, cities, criteria_labels, ahp_weights):
        self.results = results
        self.cities = cities
        self.labels = criteria_labels
        self.ahp_weights = ahp_weights

    # ---------- Question 1 ----------
    def fig_risk_heatmap(self):
        """Fig 1: Risk level heatmap."""
        fig, ax = plt.subplots(figsize=(12, 7))
        level_names = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        matrix = np.zeros((len(self.cities), 5))
        for i, c in enumerate(self.cities):
            lv = self.results[c]['risk_level']
            matrix[i, lv] = self.results[c]['risk_score']

        im = ax.imshow(matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        ax.set_xticks(range(5)); ax.set_xticklabels(level_names)
        ax.set_yticks(range(len(self.cities))); ax.set_yticklabels(self.cities)
        ax.set_xlabel('Risk Level'); ax.set_ylabel('City/Province')
        ax.set_title('Seawater Intrusion Risk Level Distribution', fontweight='bold')
        for i in range(len(self.cities)):
            for j in range(5):
                if matrix[i, j] > 0:
                    ax.text(j, i, f'{matrix[i,j]:.3f}', ha='center', va='center', fontsize=9)
        plt.colorbar(im, ax=ax, label='Risk Score')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question1' / 'Fig1_Risk_Heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig1_Risk_Heatmap.png")

    def fig_city_comparison(self):
        """Fig 2: City risk score bar chart."""
        scores = [self.results[c]['risk_score'] for c in self.cities]
        levels = [self.results[c]['risk_level'] for c in self.cities]
        cmap = {0:'#2ecc71', 1:'#82e0aa', 2:'#f4d03f', 3:'#e67e22', 4:'#e74c3c'}
        colors = [cmap[l] for l in levels]

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(self.cities, scores, color=colors, edgecolor='black', alpha=0.85)
        for bar, s in zip(bars, scores):
            ax.text(bar.get_x()+bar.get_width()/2, s+0.01, f'{s:.3f}',
                    ha='center', va='bottom', fontsize=10)
        for thr, lbl, clr in [(0.2,'VL','#2ecc71'),(0.4,'L','#82e0aa'),
                               (0.6,'M','#f4d03f'),(0.8,'H','#e67e22')]:
            ax.axhline(thr, color=clr, ls='--', alpha=0.5, lw=1)
        ax.set_ylabel('Risk Score'); ax.set_ylim(0, 1.05)
        ax.set_title('Seawater Intrusion Risk Score Comparison', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question1' / 'Fig2_City_Comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig2_City_Comparison.png")

    def fig_radar_chart(self):
        """Fig 3: Multi-city risk factor radar chart."""
        factors = self.labels
        n = len(factors)
        angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        colors = plt.cm.tab10(np.linspace(0, 1, len(self.cities)))
        for i, city in enumerate(self.cities):
            vals = list(self.results[city]['features_norm'].values())
            vals += vals[:1]
            ax.plot(angles, vals, 'o-', lw=2, label=city, color=colors[i], markersize=4)
            ax.fill(angles, vals, alpha=0.08, color=colors[i])
        ax.set_xticks(angles[:-1]); ax.set_xticklabels(factors, fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.set_title('Risk Factor Radar Chart (All Cities)', fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question1' / 'Fig3_Radar_Chart.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig3_Radar_Chart.png")

    def fig_spatial_distribution(self):
        """Fig 4: Spatial distribution map."""
        fig, ax = plt.subplots(figsize=(12, 10))
        cmap_d = {0:'#2ecc71', 1:'#82e0aa', 2:'#f4d03f', 3:'#e67e22', 4:'#e74c3c'}
        size_d = {0:120, 1:200, 2:300, 3:400, 4:500}
        for city in self.cities:
            if city in CITY_COORDS:
                lon, lat = CITY_COORDS[city]
                lv = self.results[city]['risk_level']
                sc = self.results[city]['risk_score']
                ax.scatter(lon, lat, s=size_d[lv], c=cmap_d[lv],
                           edgecolors='black', lw=1.5, alpha=0.7, zorder=5)
                ax.text(lon, lat+0.5, f'{city}\n{sc:.3f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')
        legend_els = [plt.scatter([],[], s=size_d[i], c=cmap_d[i], edgecolors='black',
                      label=RiskAssessmentModel.RISK_LEVELS[i]) for i in range(5)]
        ax.legend(handles=legend_els, title='Risk Level', loc='upper left')
        ax.set_xlabel('Longitude (°E)'); ax.set_ylabel('Latitude (°N)')
        ax.set_title('Spatial Distribution of Seawater Intrusion Risk', fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question1' / 'Fig4_Spatial_Distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig4_Spatial_Distribution.png")

    # ---------- Question 2 ----------
    def fig_correlation_heatmap(self, corr_matrix):
        """Fig 5: Full correlation heatmap."""
        fig, ax = plt.subplots(figsize=(9, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                    vmin=-1, vmax=1, center=0, mask=mask, ax=ax,
                    linewidths=0.5, square=True)
        ax.set_title('Factor Correlation Heatmap', fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question2' / 'Fig5_Correlation_Heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig5_Correlation_Heatmap.png")

    def fig_sensitivity_bar(self, sensitivities):
        """Fig 6: Sensitivity analysis bar chart."""
        names = [s['feature'] for s in sensitivities]
        vals = [s['rel_sensitivity'] for s in sensitivities]
        order = np.argsort(vals)[::-1]

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(names)))
        ax.barh([names[i] for i in order], [vals[i] for i in order],
                color=[colors[i] for i in order], edgecolor='black', alpha=0.8)
        for i, idx in enumerate(order):
            ax.text(vals[idx]+0.001, i, f'{vals[idx]:.4f}', va='center', fontsize=10)
        ax.set_xlabel('Relative Sensitivity'); ax.set_ylabel('Factor')
        ax.set_title('One-At-a-Time Sensitivity Analysis', fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question2' / 'Fig6_Sensitivity.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig6_Sensitivity.png")

    def fig_weight_comparison(self, ahp_w, dd_results):
        """Fig 7: AHP vs Data-driven weight comparison."""
        labels = self.labels
        x = np.arange(len(labels))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - 1.5*width, ahp_w, width, label='AHP', color='#3498db', edgecolor='black')
        # Normalize ML importances to sum to 1
        mdi = dd_results['mdi']; mdi = mdi / mdi.sum()
        perm = dd_results['permutation']; perm = np.clip(perm, 0, None); perm = perm / (perm.sum()+1e-10)
        gb = dd_results['gradient_boosting']; gb = gb / gb.sum()

        ax.bar(x - 0.5*width, mdi, width, label='RF (MDI)', color='#e74c3c', edgecolor='black')
        ax.bar(x + 0.5*width, perm, width, label='RF (Permutation)', color='#f39c12', edgecolor='black')
        ax.bar(x + 1.5*width, gb, width, label='Gradient Boosting', color='#2ecc71', edgecolor='black')

        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right')
        ax.set_ylabel('Normalized Weight / Importance')
        ax.set_title('AHP Weights vs Data-Driven Feature Importance', fontweight='bold')
        ax.legend(); ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question2' / 'Fig7_Weight_Comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig7_Weight_Comparison.png")

    def fig_contribution_pie(self):
        """Fig 8: Factor contribution pie chart."""
        fig, ax = plt.subplots(figsize=(9, 8))
        contributions = self.ahp_weights / self.ahp_weights.sum() * 100
        colors = ['#3498db', '#e74c3c', '#f39c12', '#2ecc71']
        wedges, texts, autotexts = ax.pie(
            contributions, labels=self.labels, autopct='%1.1f%%',
            colors=colors, startangle=90, textprops={'fontsize': 11})
        max_idx = np.argmax(contributions)
        wedges[max_idx].set_edgecolor('black'); wedges[max_idx].set_linewidth(2.5)
        ax.set_title('Factor Contribution to Risk Score', fontweight='bold')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question2' / 'Fig8_Contribution_Pie.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig8_Contribution_Pie.png")

    # ---------- Question 3 ----------
    def fig_pareto_front(self, scenarios):
        """Fig 9: Pareto front for different budgets."""
        fig, ax = plt.subplots(figsize=(10, 7))
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        for i, (name, sc) in enumerate(scenarios.items()):
            pf = sc['pareto_F']
            ax.scatter(pf[:, 0], pf[:, 1], s=20, alpha=0.4, color=colors[i % 3], label=name)
            ax.scatter(sc['total_cost'], sc['new_risk'], s=200, marker='*',
                       color=colors[i % 3], edgecolors='black', zorder=10)
        ax.set_xlabel('Total Cost (10K Yuan)'); ax.set_ylabel('Residual Risk Score')
        ax.set_title('Pareto Front: Cost vs Risk Trade-off', fontweight='bold')
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question3' / 'Fig9_Pareto_Front.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig9_Pareto_Front.png")

    def fig_scenario_comparison(self, scenarios, current_risk):
        """Fig 10: Scenario comparison grouped bar chart."""
        names = list(scenarios.keys())
        costs = [sc['total_cost'] for sc in scenarios.values()]
        reductions = [sc['risk_reduction']*100 for sc in scenarios.values()]
        new_risks = [sc['new_risk'] for sc in scenarios.values()]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        x = np.arange(len(names)); w = 0.35
        ax1.bar(x - w/2, costs, w, label='Total Cost', color='#3498db', edgecolor='black')
        ax1.bar(x + w/2, [sc['budget'] for sc in scenarios.values()], w,
                label='Budget', color='#bdc3c7', edgecolor='black')
        ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=15)
        ax1.set_ylabel('Cost (10K Yuan)'); ax1.legend(); ax1.grid(axis='y', alpha=0.3)
        ax1.set_title('Budget Utilization', fontweight='bold')

        colors = ['#e74c3c' if r > current_risk*0.5 else '#f39c12' if r > current_risk*0.3 else '#2ecc71'
                  for r in new_risks]
        ax2.bar(names, new_risks, color=colors, edgecolor='black', alpha=0.8)
        ax2.axhline(current_risk, color='red', ls='--', lw=2, label=f'Current Risk ({current_risk:.3f})')
        for i, (n, r) in enumerate(zip(names, new_risks)):
            ax2.text(i, r+0.01, f'{r:.3f}\n(-{reductions[i]:.1f}%)',
                     ha='center', va='bottom', fontsize=9)
        ax2.set_ylabel('Risk Score'); ax2.set_ylim(0, current_risk*1.3)
        ax2.set_title('Risk Reduction by Scenario', fontweight='bold')
        ax2.legend(); ax2.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question3' / 'Fig10_Scenario_Comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig10_Scenario_Comparison.png")

    def fig_measures_detail(self, scenarios):
        """Fig 11: Measure allocation for the standard scenario."""
        # Pick the middle budget scenario
        keys_list = list(scenarios.keys())
        mid_key = keys_list[len(keys_list)//2] if keys_list else keys_list[0]
        sc = scenarios[mid_key]
        measures = GovernanceOptimizer.MEASURES

        m_names = []; m_scales = []; m_costs = []
        for k, v in sc['measures'].items():
            if v > 0.5:
                m_names.append(measures[k]['name'])
                m_scales.append(v)
                m_costs.append(v * measures[k]['cost_per_unit'])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        ax1.barh(m_names, m_scales, color='#3498db', edgecolor='black', alpha=0.8)
        ax1.set_xlabel('Scale'); ax1.set_title(f'Measure Allocation ({mid_key})', fontweight='bold')
        ax1.grid(axis='x', alpha=0.3)

        ax2.barh(m_names, m_costs, color='#e74c3c', edgecolor='black', alpha=0.8)
        ax2.set_xlabel('Cost (10K Yuan)'); ax2.set_title('Measure Cost Breakdown', fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'Question3' / 'Fig11_Measures_Detail.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("  Saved Fig11_Measures_Detail.png")

    def generate_q1(self):
        print("\n--- Generating Question 1 Figures ---")
        self.fig_risk_heatmap()
        self.fig_city_comparison()
        self.fig_radar_chart()
        self.fig_spatial_distribution()

    def generate_q2(self, corr_matrix, sensitivities, dd_results):
        print("\n--- Generating Question 2 Figures ---")
        self.fig_correlation_heatmap(corr_matrix)
        self.fig_sensitivity_bar(sensitivities)
        self.fig_weight_comparison(self.ahp_weights, dd_results)
        self.fig_contribution_pie()

    def generate_q3(self, scenarios, current_risk):
        print("\n--- Generating Question 3 Figures ---")
        self.fig_pareto_front(scenarios)
        self.fig_scenario_comparison(scenarios, current_risk)
        self.fig_measures_detail(scenarios)


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 70)
    print("Seawater Intrusion Risk Assessment & Governance Optimization")
    print("IEEE Access — Full Pipeline")
    print("=" * 70)

    # 1. Load real data
    loader = RealDataLoader()
    city_features = loader.load_all()

    # 2. AHP weights
    ahp = AHPModel()
    ahp_weights, cr = ahp.run()

    # 3. Risk assessment
    risk_model = RiskAssessmentModel(ahp_weights, ahp.criteria)
    results = risk_model.assess(city_features)

    # 4. Data-driven validation
    risk_scores = risk_model.risk_scores
    validator = DataDrivenValidator(risk_model.X_norm, risk_scores, ahp.criteria_labels)
    dd_results = validator.run()

    # 5. Factor analysis
    analyzer = FactorAnalyzer(results, risk_model.X_raw, risk_model.X_norm,
                               risk_model.cities, ahp.criteria_labels)
    correlations = analyzer.correlation_analysis()
    sensitivities = analyzer.sensitivity_analysis(ahp_weights)
    corr_matrix = analyzer.full_correlation_matrix()

    # 6. NSGA-II optimization (for highest-risk city)
    highest_city = max(results, key=lambda c: results[c]['risk_score'])
    current_risk = results[highest_city]['risk_score']
    print(f"\nHighest risk city: {highest_city} (score={current_risk:.4f})")

    optimizer = GovernanceOptimizer(current_risk)
    scenarios = optimizer.optimize(budgets=[30000, 50000, 80000])

    # 7. Visualization
    viz = IEEEVisualizer(results, risk_model.cities, ahp.criteria_labels, ahp_weights)
    viz.generate_q1()
    viz.generate_q2(corr_matrix, sensitivities, dd_results)
    if scenarios:
        viz.generate_q3(scenarios, current_risk)

    print("\n" + "=" * 70)
    print("ALL DONE. Figures saved to:", RESULTS_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
