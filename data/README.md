# data/

Drop a real extract here as `raw.csv` and `src/data.py` will use it instead of
the synthetic generator. Required columns are listed in `src/config.py`
(`FEATURE_COLUMNS` plus `length_of_stay_days`).

Nothing in this directory is committed. `.gitignore` excludes `*.csv`
specifically so that a real extract cannot be added by accident.
