# Seawater Intrusion Risk Assessment and Multi-Objective Governance Optimization

An integrated "Assessment–Diagnosis–Optimization" framework for seawater intrusion (SWI) risk assessment across China's coastal regions, with international transferability validation.

## Paper

**Title**: An Integrated, Triple-Validated End-to-End Framework for Global Seawater Intrusion Risk Assessment and Multi-Objective Governance

## Key Features

- **7-indicator risk assessment system** using AHP with eigenvalue-based consistency verification (CR = 0.0164)
- **Triple-validated weighting**: AHP weights cross-validated against Random Forest MDI, Permutation Importance, and Gradient Boosting feature importance
- **9 heterogeneous datasets** across 8 Chinese coastal provinces/municipalities
- **NSGA-II multi-objective optimization** for governance planning with Pareto-optimal solutions
- **International transferability validation** on 4 global cities (Miami, Boston, Rotterdam, Jakarta)

## Project Structure

```
SWI-Risk-Assessment/
├── code/
│   ├── solution_ieee.py              # Main solution (AHP + NSGA-II + visualization)
│   ├── validation_international.py   # International city validation
│   └── tex_to_docx.py               # LaTeX to Word converter
├── paper/
│   ├── ieee_paper.tex                # IEEE Access LaTeX source
│   ├── ieee_paper.pdf                # Compiled PDF
│   └── ieee_paper.docx               # Word version
├── data/
│   ├── psmsl_china/                  # PSMSL tide gauge data (8 stations)
│   └── international/               # Validation city data
│       ├── miami/                    # RLR + SRTM DEM
│       ├── boston/                    # RLR + SRTM DEM
│       ├── rotterdam/               # RLR + SRTM DEM + GADM shapefile
│       ├── jakarta/                  # SRTM DEM
│       └── location_maps/           # City location images
├── results/
│   ├── Question1/                    # Risk assessment figures (Fig1-Fig4)
│   ├── Question2/                    # Factor analysis figures (Fig5-Fig8)
│   ├── Question3/                    # Optimization figures (Fig9-Fig11)
│   └── Validation/                   # International validation (FigV1-FigV5)
├── docs/
│   ├── Problem_C_Statement.pdf       # Competition problem statement
│   └── Solution_Flowchart.png        # Methodology flowchart
├── .gitignore
└── README.md
```

## Data Sources

| Data | Source | Coverage |
|------|--------|----------|
| Sea level records | [PSMSL](https://psmsl.org/) RLR dataset | 8 Chinese + 3 international stations |
| Storm surge | China Marine Disaster Bulletin, NOAA NHC, KNMI | 2015–2023 |
| Land subsidence | Literature compilation (37 sites), InSAR surveys | Multi-decadal |
| DEM | [SRTM](https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1) 1-arc-second | 30m resolution |
| Land use | ESA WorldCover / NLCD | 10m resolution |
| Infrastructure | POI databases, metropolitan population proxies | 24 categories |
| Administrative boundaries | [GADM](https://gadm.org/) v4.1 | National/provincial level |

### Large Files Not Included

The following files are too large for GitHub and should be downloaded separately if needed:

- **OpenStreetMap data** (~3.4 GB total): Download from [Geofabrik](https://download.geofabrik.de/)
  - `us-northeast-latest.osm.pbf` (Boston)
  - `zuid-holland-latest.osm.pbf` (Rotterdam)
  - Florida extract (Miami)
- **Indonesia shapefile** (224 MB): Download from [GADM](https://gadm.org/download_country.html)
- **USA shapefile** (49 MB × 2): Download from [GADM](https://gadm.org/download_country.html)

## Requirements

```
python >= 3.8
numpy
pandas
scipy
matplotlib
scikit-learn
pymoo
rasterio
python-docx
```

Install dependencies:
```bash
pip install numpy pandas scipy matplotlib scikit-learn pymoo rasterio python-docx
```

## Usage

### 1. Run Main Analysis (8 Chinese Cities)
```bash
cd code
python solution_ieee.py
```
Outputs 11 figures to `results/Question1/`, `Question2/`, `Question3/`.

### 2. Run International Validation (4 Global Cities)
```bash
cd code
python validation_international.py
```
Outputs 5 figures to `results/Validation/`.

### 3. Convert LaTeX to Word/PDF
```bash
cd code
python tex_to_docx.py
```

## Results Summary

### Risk Assessment (8 Chinese Cities)

| City | Risk Score | Level |
|------|-----------|-------|
| Fujian | 0.620 | **High** |
| Tianjin | 0.601 | **High** |
| Jiangsu | 0.560 | Medium |
| Shandong | 0.559 | Medium |
| Hebei | 0.538 | Medium |
| Zhejiang | 0.491 | Medium |
| Shanghai | 0.474 | Medium |
| Liaoning | 0.347 | Low |

### International Validation (4 Global Cities)

| City | Risk Score | Level | Literature Consensus |
|------|-----------|-------|---------------------|
| Miami | 0.717 | High | ✅ Consistent |
| Rotterdam | 0.607 | High | ✅ Consistent |
| Jakarta | 0.451 | Medium | ⚠️ Underestimated |
| Boston | 0.276 | Low | ✅ Consistent |

Framework accuracy: **75%** (3/4 cities correctly classified)

### NSGA-II Governance Optimization (Fujian)

| Scenario | Budget (10K CNY) | Risk Reduction |
|----------|-----------------|----------------|
| Conservative | 30,000 | 46.5% |
| Moderate | 50,000 | 59.4% |
| Aggressive | 80,000 | 64.5% |

## Citation

If you use this framework in your research, please cite:

```bibtex
@article{author2025swi,
  title={An Integrated Framework for Seawater Intrusion Risk Assessment and Multi-Objective Governance Optimization: A Multi-City Study of China's Coastal Regions},
  author={Author One and Author Two and Author Three},
  journal={IEEE Access},
  year={2025}
}
```

## License

This project is for academic research purposes. Please cite appropriately if you use this work.
