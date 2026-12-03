# Jazz Analytics Pipeline

Analytics project on how the Utah Jazz shoot, and how well shot distance, type, and action predict made buckets in a later season.

## Tech stack

- Python
- pandas
- SQLite
- statsmodels for logistic regression and inference
- scikit-learn for the held-out comparison, including the tree model
- Matplotlib and Seaborn for the charts
- Jupyter notebooks

## Layout of end-to-end pipeline

- `Data/Raw/` holds the original season files. The pipeline does not modify them.
- `Data/build_shot_database.py` cleans those files and writes `Data/Cleaned/jazz_shots.sqlite`. That database is rebuilt locally and is not stored in the repo.
- `Notebooks/` is the analysis, in order:
  1. `01_explore_shots.ipynb` summarizes 2022-23 and 2023-24.
  2. `02_fit_shot_model.ipynb` fits the logistic regression.
  3. `03_infer_shot_model.ipynb` reports the size and uncertainty of the associations.
  4. `04_check_shot_model.ipynb` checks overlap, unusual shots, and predicted versus actual make rates.
  5. `05_predict_heldout_season.ipynb` tests the model on 2024-25, including Jazz expected makes.
- `Slide Deck/Presentaion.qmd` is the Quarto slide deck. The numbers and conclusions come from the notebooks above.

Run the notebooks from this folder or from `Notebooks/`. They locate the database by searching upward from the working directory.
