# Income versus consumption inequality and necessity burdens in South Korea, 2019-2026

Analysis code for the manuscript by Seongdae Kim.

Microdata: Statistics Korea Household Income and Expenditure Survey (quarterly, 2019Q1-2026Q2), obtained from MDIS (https://mdis.kostat.go.kr). The microdata are not redistributed here.

Run:
1. Merge the quarterly files into one parquet file with the original Korean column names.
2. `HIES_PARQUET=/path/file.parquet HIES_OUT=out python 01_analysis.py`
3. `HIES_OUT=out python 02_figures.py`

Requirements: numpy, pandas, pyarrow, statsmodels, scipy, scikit-learn, matplotlib.
