# King County House Price Prediction

ENG 345 Machine Learning term project. [Necati Yiğit Erkan, 220102002064]

## Project description
This project predicts the sale price of a house from its size, quality, location and sale date. It is a supervised regression task on 21,613 house sales from King County, USA (May 2014 - May 2015).

The workflow covers the full machine learning pipeline:
1.Data cleaning: fixing a data entry error (33 bedrooms), removing houses with 0 bedrooms or 0 bathrooms, keeping only the latest sale of each house and correcting renovation years recorded after the sale. The cleaned data has 21,420 rows.
2.Feature engineering: house age (and age squared), renovation and basement flags, cyclical month encoding (sin/cos), months since the start of the data, and the haversine distance to downtown. The target is log(price), because the price distribution is strongly right-skewed.
3.Preprocessing pipeline: log transform and scaling of the area columns, scaling of the numeric columns and one-hot encoding of the zip code, all inside a scikit-learn Pipeline, so that nothing leaks from the validation folds.
4.Models: mean baseline, Linear Regression, Ridge (L2), Lasso (L1) and k-Nearest Neighbors regression. Hyperparameters (alpha for Ridge/Lasso, n_neighbors and weights for k-NN) are tuned with GridSearchCV and 5-fold cross-validation on the training set (80/20 train/test split).
5.Dimensionality reduction: PCA on the five area columns, compared with the raw columns.
6.Evaluation: a single final comparison on the held-out test set, residual analysis and an error map of the test houses.

Final model: Linear Regression. Ridge and Lasso give the same accuracy (within $10 MAE), so the simplest and easiest-to-explain model was chosen.

## Dataset
King County House Sales, May 2014 - May 2015, 21,613 sales, 21 columns.
Source: https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
The raw file `kc_house_data.csv` is included in `code/`.

## Repository structure,
kc-house-price-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── code/
│   ├── kc_house_data.csv                        raw data (Kaggle)
│   ├── Course_Project_data_cln.ipynb / .py      cleaning          -> kc_house_clean.csv
│   ├── Course_Project_feature_eng.ipynb / .py   feature engineering -> kc_house_features.csv
│   ├── Course_Project_pipeline_baseline.ipynb / .py   preprocessing pipeline, baseline, Linear Regression
│   ├── Course_Project_ridge_lasso_v2.ipynb / .py      Ridge and Lasso tuning
│   ├── Course_Project_knn_pca.ipynb / .py             k-NN tuning, PCA comparison
│   ├── Course_Project_residuals.ipynb / .py           test-set results, residual analysis, error map
│   └── (csv and png files produced by the code)
├── demo/
│   ├── save_model.py          trains and saves the final model, selects the sample houses
│   ├── demo_features.py       feature engineering functions used by the demo
│   ├── app.py                 Streamlit app
│   ├── kc_house_clean.csv     cleaned data (copy of the file in code/)
│   └── demo_screenshot.png
├── reports/
│   ├── progress_report.pdf
│   └── final_report.pdf
└── presentations/

All code and data files are kept together in code/, so that every notebook and script reads its input by file name. Each notebook (.ipynb) and its script (.py) contain the same code; the notebooks also show the outputs and the explanations.

## Setup
Python [x.y]
    pip install -r requirements.txt

## How to run
Run the scripts from inside the code/ folder, in this order (each step uses the csv file written by the step before it):
1. Course_Project_data_cln.py        -> kc_house_clean.csv
2. Course_Project_feature_eng.py     -> kc_house_features.csv
3. Course_Project_pipeline_baseline.py
4. Course_Project_ridge_lasso_v2.py
5. Course_Project_knn_pca.py
6. Course_Project_residuals.py       -> test_results.csv, error_map.png
The figures of each script open together at the end of that script; close them to continue. The notebooks can be run in the same order with Jupyter.
Each notebook (.ipynb) contains the same code with outputs and explanations.

## Demo

`demo/` contains a small Streamlit app (interface in Turkish) that runs the final Linear Regression model on five houses from the test set:

```
cd demo
python save_model.py
python -m streamlit run app.py
```

`save_model.py` has to be run only once. It trains the final model with the same train/test split as the project, prints the test MAE ($72,177) and writes `linreg_model.joblib`, `sample_houses.csv` and `train_houses.csv`. The app then opens in the browser and shows:

1. **Input:** the raw data of the selected house.
2. **Processing:** the engineered features computed from the raw data.
3. **Output:** the predicted price next to the real price, with the percentage error.
4. **What-if:** how the prediction changes when the living area or the grade is changed, or when the house is moved to another zip code (shown on a map). These houses are hypothetical, so they have no real price.

![Demo app](DEMO/demo_screenshot.png)

## Results
Cross-validation results are on the training set (5-fold); test results are on the held-out 20 % test set, which was used only once, after all tuning.
Model	CV MAE	Test MAE	Test RMSE	Test R² (log price)
Mean baseline	$221,126	$225,668	$396,445	0.000
Linear Regression (final)	$68,692	$72,177	$132,081	0.888
Ridge (alpha = 0.316)	$68,689	$72,186	$132,109	0.888
Lasso (alpha = 1.58e-5)	$68,682	$72,179	$132,054	0.888
k-NN (k = 7, distance weights)	$85,487	$89,037	$191,365	0.844

## Reports
reports/ENG345_220102002064_Progress_Report.pdf
reports/ENG345_220102002064_Final_Report.pdf
