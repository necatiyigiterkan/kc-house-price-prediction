# Converted from the notebook of the same name (.ipynb). Code cells are the same, except: last-line table outputs are wrapped in print(), and all plt.show() calls are replaced by one plt.show() at the end. Markdown cells are kept as comments.

# %% [markdown]
# # ENG 345 Term Project: Preprocessing Pipeline and Baseline
# ---
# This notebook continues from Course_Project_feature_eng.ipynb. It reads kc_house_features.csv, splits it into a training and a test set, builds one scikit-learn preprocessing pipeline that every model will share, and measures two reference models with 5-fold cross-validation. This is the Week 10 step of the proposal timeline (preprocessing pipeline and baseline model).
#
# **What is done here**
#
# | Step | What | Why |
# |---|---|---|
# | 1 | Separate inputs (X) and target (y = log_price) | Columns that are not real inputs are removed explicitly |
# | 2 | 80/20 train/test split | The test set is locked until the final comparison in Week 14 |
# | 3 | ColumnTransformer + Pipeline | Scaling and one-hot encoding are fitted on the training folds only |
# | 4 | Dollar-based scorers | The model predicts log price, but MAE and RMSE are reported in USD |
# | 5 | 5-fold CV of a mean baseline and Linear Regression | Reference numbers that Ridge, Lasso and k-NN must beat |
#
# **Rule for the test set.** Everything in this notebook (CV, comparisons, plots) uses the training set only. The test set is created here, but no model is scored on it until all models are tuned.

# %%
import numpy as np
import pandas as pd
pd.set_option('display.width', None)# use the full terminal width when printing tables
pd.set_option('display.max_columns', None)# print all columns, no '...' in the middle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))# run from the script's own folder, so csv files are found by name

RANDOM_STATE = 42# one seed for the split and the CV folds, so every run gives the same numbers

# %% [markdown]
# ---
# ## Part 1: Loading the Feature Dataset
# ---

# %%
DATA_PATH = 'kc_house_features.csv'# output of Course_Project_feature_eng.ipynb
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print(df.shape)# should be (21420, 28)
print("Missing values:", df.isnull().sum().sum())# should be 0

# %% [markdown]
# ---
# ## Part 2: Inputs and Target
# ---
# ### 1. Columns that are not model inputs
# kc_house_features.csv still holds some columns that must **not** go into X:
#
# | Column | Reason |
# |---|---|
# | price | It is the target in dollars; kept aside only to report MAE and RMSE in USD |
# | log_price | The target (y) |
# | yr_renovated | 0 means "never renovated", not year 0; replaced by is_renovated |
# | date | Already turned into house_age, month_sin, month_cos and months_since_start |
# | sale_month | Kept only for plots; the models use month_sin and month_cos |

# %%
TARGET = 'log_price'
NOT_INPUTS = ['price', 'log_price','yr_renovated','date','sale_month']# never used as model inputs
X = df.drop(columns=NOT_INPUTS)
y = df[TARGET]
print(X.shape)
print(list(X.columns))

# %% [markdown]
# ### 2. Why the area columns need a log transform
# Before grouping the columns, the distributions of the five area columns are checked. Each column is drawn twice: raw (top row) and after log1p = log(1 + x) (bottom row). A long tail to the right means a few very large houses or lots, which would dominate the scaled values and pull a linear model's fit towards them. The skewness value is written on each panel (0 = symmetric; above 1 = strongly right-skewed).

# %%
AREA_COLS = ['sqft_living', 'sqft_lot', 'sqft_basement', 'sqft_living15', 'sqft_lot15']

fig, axes = plt.subplots(2, len(AREA_COLS), figsize=(18, 6.5))
for j, col in enumerate(AREA_COLS):
    raw = X[col]
    logged = np.log1p(raw)# log(1 + x), defined also for sqft_basement = 0. Instead of using lamda, log1p used.
    axes[0, j].hist(raw, bins=60, color='tomato')
    axes[0, j].set_title(f"{col}\nskew = {raw.skew():.2f}")
    axes[0, j].set_xlabel('square feet')
    axes[1, j].hist(logged, bins=60, color='steelblue')
    axes[1, j].set_title(f"log1p({col})\nskew = {logged.skew():.2f}")
    axes[1, j].set_xlabel('log(1 + square feet)')
axes[0, 0].set_ylabel('Number of houses (raw)')
axes[1, 0].set_ylabel('Number of houses (log1p)')
plt.tight_layout()
plt.savefig('area_columns_skew.png', dpi=150)

# %% [markdown]
# All five raw columns have a long right tail: most houses sit at the left, and a small number of very large houses or lots stretch the axis. The lot columns are the most extreme (skew about 13 for sqft_lot and 9.5 for sqft_lot15), because a few rural properties have lots of several hundred thousand square feet. After log1p the living-area columns become nearly symmetric, and the lot columns drop to a skew of about 1.
#
# sqft_basement is different: about 60% of the houses have no basement, so both panels show a tall bar at 0 and a separate hump for the houses that have one. The log cannot remove that spike; it only makes the hump symmetric. This is why both has_basement (yes/no) and sqft_basement (how large) are kept.
#
# Price itself has the same right-skewed shape (skew 4.02, 0.43 after log), which is why the target is log_price. Using log area with log price also means a coefficient reads as "1% more living area goes with about b% higher price".

# %% [markdown]
# ### 3. Column Groups

# %% [markdown]
# Different columns need different preprocessing, so the inputs are split into four groups.
#
# | Group | Columns | Preprocessing | Why |
# |---|---|---|---|
# | Area | sqft_living, sqft_lot, sqft_basement, sqft_living15, sqft_lot15 | log1p, then StandardScaler | Strongly right-skewed. log1p (log(1+x)) is used because sqft_basement is 0 for houses without a basement.|
# | Numeric | bedrooms, bathrooms, floors, view, condition, grade, house_age, house_age_sq, months_since_start, dist_downtown_km, lat, long | StandardScaler | Different units and ranges; Ridge, Lasso and k-NN all need a common scale |
# | Binary / cyclic | waterfront, is_renovated, has_basement, month_sin, month_cos | none (passthrough) | Already between -1 and 1 |
# | Categorical | zipcode | OneHotEncoder | 70 zip codes are labels, not quantities; 98199 is not "bigger" than 98001 |
#
# The first makes sure every input column is in exactly one group, so no column is silently dropped or used twice.

# %%
NUM_COLS = ['bedrooms', 'bathrooms', 'floors', 'view', 'condition', 'grade',
            'house_age', 'house_age_sq', 'months_since_start', 'dist_downtown_km', 'lat', 'long']
PASS_COLS = ['waterfront', 'is_renovated', 'has_basement', 'month_sin', 'month_cos']
CAT_COLS = ['zipcode']

all_groups = AREA_COLS + NUM_COLS + PASS_COLS + CAT_COLS
assert len(all_groups) == len(set(all_groups))# no column is in two groups
assert set(all_groups) == set(X.columns)# every input column is in a group
print(f"{len(all_groups)} input columns, each in exactly one group.")

# %% [markdown]
# ---
# ## Part 3: Train/Test Split
# ---
# [1]https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
# [2]https://pandas.pydata.org/docs/reference/api/pandas.qcut.html
#
# 20% of the houses are held out as the test set. The split is **stratified** on price deciles: every tenth of the price range is represented with the same share in the training and test sets, so a few very expensive houses cannot end up mostly on one side by chance. The deciles are only used to decide the split and are not a feature.

# %%
price_bins = pd.qcut(y, q=10, labels=False)# decile (0-9) of each house's log price, used only for stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=price_bins)
print("Train:", X_train.shape, " Test:", X_test.shape)

split_check = pd.DataFrame({'train': np.exp(y_train).describe(), 'test': np.exp(y_test).describe()})# price in dollars on both sides
print(split_check.round(0).to_string())

# %% [markdown]
# The two sides have nearly the same price distribution. From here on, **X_test and y_test are not used** until the final model comparison.

# %% [markdown]
# ---
# ## Part 4: Preprocessing Pipeline
# ---
# [3]https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
# [4]https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
# [5]https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
#
# The preprocessing is put inside a Pipeline together with the model. When cross_validate or GridSearchCV fits the pipeline on four folds, the scaler means/standard deviations and the zip code list are learned from those four folds only and then applied to the fifth. Scaling the whole dataset first would let the validation fold leak into the training statistics.
#
# Two functions are defined so that every model (baseline, Ridge, Lasso, k-NN) gets exactly the same preprocessing:
# - build_preprocessor(...) returns the ColumnTransformer. area_step lets the PCA experiment add a step to the area group later; num_cols lets a run leave out some numeric columns (e.g. to test the model without lat and long for k-NN in Week 12)
# - make_model(regressor, ...) puts the preprocessor and a regressor into one Pipeline with the step names 'prep' and 'reg'. In GridSearchCV the hyperparameters are then written as 'reg__alpha', 'reg__n_neighbors', and so on.
#
# handle_unknown='ignore' in OneHotEncoder: if a zip code appears in a validation fold or in the demo but not in the training data, all its dummy columns are set to 0 instead of raising an error.

# %%
def build_preprocessor(num_cols=NUM_COLS, area_step=None):
    area_steps = [('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),# log(1+x) of each area column
                  ('scale', StandardScaler())]# mean 0, std 1, fitted on the training folds
    if area_step is not None:
        area_steps.append(('extra', area_step))# e.g. PCA in Week 12
    return ColumnTransformer([
        ('area', Pipeline(area_steps), AREA_COLS),
        ('num', StandardScaler(), list(num_cols)),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS),# one column per zip code
        ('pass', 'passthrough', PASS_COLS),# flags and sin/cos are used as they are
    ], remainder='drop')# columns not listed (e.g. lat/long when num_cols leaves them out) are dropped

def make_model(regressor, num_cols=NUM_COLS, area_step=None):
    return Pipeline([('prep', build_preprocessor(num_cols, area_step)),
                     ('reg', regressor)])

# %% [markdown]
# ### 1. What the preprocessor produces
# The preprocessor is fitted on the training set once here only to look at its output. The model evaluation in Part 6 refits it inside every fold.

# %%
prep = build_preprocessor().fit(X_train)# fitted on training rows only
X_train_prep = pd.DataFrame(prep.transform(X_train), columns=prep.get_feature_names_out(), index=X_train.index)
print("Shape after preprocessing:", X_train_prep.shape)
print("Zip code columns:", len(prep.named_transformers_['cat'].categories_[0]))
print(X_train_prep.filter(regex='^(area|num)__').agg(['mean', 'std']).T.round(3).head(8).to_string())# scaled columns: mean 0, std 1

# %% [markdown]
# ---
# ## Part 5: Metrics in Dollars
# ---
# [6]https://scikit-learn.org/stable/modules/generated/sklearn.metrics.make_scorer.html
# [7]https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics
#
# The models learn and predict log price. An MAE of 0.13 in log units is hard to read, so MAE and RMSE are converted back to dollars: both the true value and the prediction are passed through exp() before the error is computed. Since log_price = log(price), exp(y_true) gives back the exact sale price.
#
# R² is reported twice:
# - **R² (log)**: on the scale the model is trained on. This is the number in the proposal's success criterion (≥ 0.85 on log price).
# - **R² (USD)**: on dollars, for comparison. It is usually lower, because a few very expensive houses produce very large dollar errors.
#
# scikit-learn always maximises a score, so errors are wrapped with greater_is_better=False and come back negative; the sign is flipped when the results are shown.

# %%
def mae_usd(y_true_log, y_pred_log):
    return mean_absolute_error(np.exp(y_true_log), np.exp(y_pred_log))# average absolute error in dollars

def rmse_usd(y_true_log, y_pred_log):
    return np.sqrt(mean_squared_error(np.exp(y_true_log), np.exp(y_pred_log)))# root mean squared error in dollars

def r2_usd(y_true_log, y_pred_log):
    return r2_score(np.exp(y_true_log), np.exp(y_pred_log))# R² computed on dollars

SCORING = {
    'MAE_usd': make_scorer(mae_usd, greater_is_better=False),
    'RMSE_usd': make_scorer(rmse_usd, greater_is_better=False),
    'R2_log': 'r2',# built-in R², on log price
    'R2_usd': make_scorer(r2_usd),
}

# %% [markdown]
# ---
# ## Part 6: Cross-Validated Baseline
# ---
# [8]https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html
# [9]https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_validate.html
# [10]https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html
#
# The same 5 folds (shuffled, fixed seed) are used for every model in the project, so differences between models are not caused by different fold splits.
#
# Two reference models:
# - **Mean baseline** (DummyRegressor): predicts the mean log price of the training folds for every house, ignoring all features. Any useful model must beat it. Its R² is about 0 by definition.
# - **Linear Regression** (no regularisation): the simplest model that actually uses the features. Ridge and Lasso next week are compared with it to show what regularisation adds.

# %%
CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)# same folds for every model

def evaluate(name, model, X_data=X_train, y_data=y_train):
    scores = cross_validate(model, X_data, y_data, cv=CV, scoring=SCORING)
    row = {'model': name}
    for metric in SCORING:
        values = scores[f'test_{metric}']
        if metric.startswith(('MAE', 'RMSE')):
            values = -values# errors come back negative, flip the sign
        row[f'{metric} mean'] = values.mean()
        row[f'{metric} std'] = values.std()# spread across the 5 folds
    row['fit time (s)'] = scores['fit_time'].mean()
    return row

results = pd.DataFrame([
    evaluate('Mean baseline', make_model(DummyRegressor(strategy='mean'))),
    evaluate('Linear Regression', make_model(LinearRegression())),
]).set_index('model')

def show(table):
    out = table.copy()
    for col in out.columns:
        if 'usd' in col and 'R2' not in col:
            out[col] = out[col].round(0).astype(int)# dollars without decimals
        else:
            out[col] = out[col].round(3)
    return out

print(show(results))

# %% [markdown]
# ---
# ## Part 7: Out-of-Fold Predictions
# ---
# cross_val_predict gives each training house a prediction from the model that did **not** see it during fitting. Plotting these against the true prices shows where the linear model has trouble, still without touching the test set.

# %% [markdown]
# [11]https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html
#
# The CV table in Part 6 gives the average error, but not *where* the model makes its errors. cross_val_predict uses the same 5 folds as before, but returns the predictions instead of the scores: in each round the model is trained on four folds and predicts the houses of the fifth. After five rounds, every training house has one prediction from a model that never saw it during fitting (an out-of-fold prediction). The test set is still not used.
#
# Two plots are drawn from these predictions:
# - **Left:** predicted vs true price for every house. The red line is a perfect prediction; points above it are overpredicted, points below it underpredicted. Both axes are logarithmic because prices range from about $78k$ to $7.7M$.
# - **Right:** the houses are split into 10 equal-sized groups by true price (pd.qcut), and the median absolute **relative** error is shown for each group. A relative error (error / true price) is used because a $50k$ error is large for a $100k$ house but small for a $2M$ one. The median is used so that a few extreme errors do not dominate a group.

# %%
oof_log = cross_val_predict(make_model(LinearRegression()), X_train, y_train, cv=CV)# out-of-fold predictions, log scale
oof_usd, true_usd = np.exp(oof_log), np.exp(y_train)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(true_usd / 1000, oof_usd / 1000, s=3, alpha=0.3)
lims = [true_usd.min() / 1000, true_usd.max() / 1000]
axes[0].plot(lims, lims, color='red', linewidth=1, label='perfect prediction')
axes[0].set_xscale('log')
axes[0].set_yscale('log')# log axes, prices span two orders of magnitude
axes[0].set_xlabel('True price (thousand USD)')
axes[0].set_ylabel('Predicted price (thousand USD)')
axes[0].set_title('Linear Regression, out-of-fold predictions')
axes[0].legend()

rel_err = (oof_usd - true_usd) / true_usd# relative error of each house
price_dec = pd.qcut(true_usd, q=10)
rel_err.abs().groupby(price_dec, observed=True).median().mul(100).plot(kind='bar', ax=axes[1], color='steelblue')
axes[1].set_xticklabels([f"{int(iv.left/1000)}k–{int(iv.right/1000)}k" for iv in price_dec.cat.categories], rotation=45, ha='right')
axes[1].set_xlabel('True price decile (USD)')
axes[1].set_ylabel('Median absolute error (%)')
axes[1].set_title('Relative error by price range')
plt.tight_layout()
plt.savefig('linreg_oof_predictions.png', dpi=150)

# %% [markdown]
# The points follow the red line over the whole price range. This is a first look; the full residual analysis and the error map follow in Week 13, and it will be checked whether k-NN does better at the two ends of the price range.

# %% [markdown]
# ---
# ## Part 8: Saving the Results
# ---

# %%
all_results = results.copy()# only the two reference models
all_results.to_csv('baseline_cv_results.csv')# table for the progress report
print(show(all_results))

# %% [markdown]
# ### Summary
# | Item | Value |
# |---|---|
# | Data | 21,420 houses, 23 input columns → 92 columns after preprocessing |
# | Split | 17,136 train / 4,284 test, stratified on price deciles, seed 42; test set locked |
# | Preprocessing | area: log1p + scaling · numeric: scaling · zipcode: one-hot · flags and sin/cos: passthrough; all fitted inside the CV folds |
# | CV | 5-fold KFold, shuffled, seed 42, same folds for every model |
# | Metrics | MAE and RMSE in USD, R² on log price and on dollars |
# | Saved | baseline_cv_results.csv, area_columns_skew.png, linreg_oof_predictions.png |
#
# **Next step (Week 11): Ridge and Lasso.** Use make_model(Ridge()) and make_model(Lasso()) with GridSearchCV over 'reg__alpha', cv=CV and scoring=SCORING (refit on one of the metrics), and compare the results with the Linear Regression row above.

# %%
# Show all figures at once at the end, so the script runs without stopping at each plot
plt.show()
