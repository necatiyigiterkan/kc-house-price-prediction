# Converted from the notebook of the same name (.ipynb). Code cells are the same, except: last-line table outputs are wrapped in print(), and all plt.show() calls are replaced by one plt.show() at the end. Markdown cells are kept as comments.

# %% [markdown]
# # ENG 345 Term Project: Ridge and Lasso
# ---
# Week 11 step: tune Ridge and Lasso with GridSearchCV and compare their coefficients with Linear Regression. The data, split, preprocessing pipeline and 5 CV folds are the same as in Course_Project_pipeline_baseline.ipynb, so the results can be compared directly. The test set is still not used.

# %% [markdown]
# ---
# ## Background: Ridge and Lasso Regression
# ---
# [1]https://scikit-learn.org/stable/modules/linear_model.html#ridge-regression-and-classification
# [2]https://scikit-learn.org/stable/modules/linear_model.html#lasso
# [3]https://en.wikipedia.org/wiki/Ridge_regression
# [4]https://en.wikipedia.org/wiki/Lasso_(statistics)
# [5]https://www.ibm.com/think/topics/ridge-regression
# [6]https://www.ibm.com/think/topics/lasso-regression
#
# Ordinary Linear Regression chooses the coefficients w that minimise the squared error ‖Xw − y‖². Ridge and Lasso are the same linear model with one extra term in the loss: a **penalty on the size of the coefficients**. The hyperparameter α (alpha) sets how strong the penalty is. With α = 0 both are plain Linear Regression; the larger α, the more the coefficients are pulled towards 0.
#
# **Ridge regression (L2 penalty)** [1][3][5]
#
#   minimise ‖Xw − y‖² + α · Σ wⱼ²
#
# - The penalty is the sum of **squared** coefficients. All coefficients shrink towards 0, but none of them becomes exactly 0, so Ridge keeps every feature (it does not do feature selection) [5].
# - It was introduced into statistics by Hoerl and Kennard (1970) and is also known as Tikhonov regularisation [3].
# - Shrinking the coefficients adds a little bias to the model in exchange for lower variance, i.e. coefficients that change less from one training sample to another [5].
# - **Where it is effective:** when features are strongly correlated (multicollinearity) [3][5]. Ordinary least squares then gives large, unstable coefficients of opposite sign; Ridge spreads the weight over the correlated features, and "the larger the value of α, the greater the amount of shrinkage and thus the coefficients become more robust to collinearity" [1]. It also helps against overfitting when there are many features compared with the number of samples [5].
#
# **Lasso regression (L1 penalty)** [2][4][6]
#
#   minimise (1 / 2n) · ‖Xw − y‖² + α · Σ |wⱼ|
#
# - The penalty is the sum of the **absolute values** of the coefficients. Because of the shape of this penalty, many coefficients become **exactly 0**. Lasso therefore does regularisation and feature selection at the same time, which improves both prediction accuracy and interpretability [2][4].
# - It was popularised by Tibshirani (1996), after an earlier, independent use in geophysics (1986) [4].
# - **Where it is effective:** when only some of the features really matter (a sparse model), or when there are many features and a smaller, easier-to-explain model is wanted [2][6].
# - **Limitation:** from a group of highly correlated features, Lasso tends to keep one and drop the others, somewhat arbitrarily [4][6]. In that situation Ridge can predict better [6].
#
# **Why both are tried in this project.** The dataset has correlated features: sqft_living, sqft_living15, bathrooms and grade all describe the size and quality of the house, and lat, long, dist_downtown_km and the 70 zip code dummies all describe location. Ridge shows whether these correlations make the Linear Regression coefficients unstable, and Lasso shows which of the 92 columns after preprocessing could be removed.
#
# **Scaling matters.** The penalty treats all coefficients the same way, so the features must be on comparable scales; otherwise a feature measured in large units would be penalised less. This is why the pipeline standardises the numeric and area columns before the model.
#
# **Choosing α.** α cannot be learned from the training loss itself (α = 0 always fits the training data best), so it is chosen by cross-validation with GridSearchCV in Part 2.

# %% [markdown]
# ---
# ## Part 1: Setup (copied from the baseline notebook)
# ---
# The code cells in this part are copied **unchanged** from Course_Project_pipeline_baseline.ipynb (imports, data, inputs and target, column groups, split, preprocessing pipeline, dollar metrics, CV folds and evaluate()). The explanations are in that notebook. Cells that only draw or inspect (the skew plot, the preprocessor check, the out-of-fold plot) are left out; from the skew-plot cell only the AREA_COLS line is taken.
#
# The last cell of this part re-runs the two reference models (mean baseline and Linear Regression), exactly as in the baseline notebook, so that Ridge and Lasso can be added to the same table.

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

# %%
DATA_PATH = 'kc_house_features.csv'# output of Course_Project_feature_eng.ipynb
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print(df.shape)# should be (21420, 28)
print("Missing values:", df.isnull().sum().sum())# should be 0

# %%
TARGET = 'log_price'
NOT_INPUTS = ['price', 'log_price','yr_renovated','date','sale_month']# never used as model inputs
X = df.drop(columns=NOT_INPUTS)
y = df[TARGET]
print(X.shape)
print(list(X.columns))

# %%
AREA_COLS = ['sqft_living', 'sqft_lot', 'sqft_basement', 'sqft_living15', 'sqft_lot15']

# %%
NUM_COLS = ['bedrooms', 'bathrooms', 'floors', 'view', 'condition', 'grade',
            'house_age', 'house_age_sq', 'months_since_start', 'dist_downtown_km', 'lat', 'long']
PASS_COLS = ['waterfront', 'is_renovated', 'has_basement', 'month_sin', 'month_cos']
CAT_COLS = ['zipcode']

all_groups = AREA_COLS + NUM_COLS + PASS_COLS + CAT_COLS
assert len(all_groups) == len(set(all_groups))# no column is in two groups
assert set(all_groups) == set(X.columns)# every input column is in a group
print(f"{len(all_groups)} input columns, each in exactly one group.")

# %%
price_bins = pd.qcut(y, q=10, labels=False)# decile (0-9) of each house's log price, used only for stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=price_bins)
print("Train:", X_train.shape, " Test:", X_test.shape)

split_check = pd.DataFrame({'train': np.exp(y_train).describe(), 'test': np.exp(y_test).describe()})# price in dollars on both sides
print(split_check.round(0).to_string())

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
# ## Part 2: Tuning alpha with GridSearchCV
# ---
# [7]https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html
#
# For every alpha in the grid, GridSearchCV runs the same 5-fold CV on the whole pipeline and keeps the alpha with the lowest **MAE in dollars** (refit='MAE_usd'). The best pipeline is then refitted on the full training set (best_estimator_).
#
# - alpha is searched on a log scale (np.logspace), because its order of magnitude matters, not small differences.
# - Lasso divides the squared error by 2n and Ridge does not, so Lasso needs much smaller alpha values.
# - Lasso is solved iteratively (coordinate descent). With the default max_iter=1000 some small alphas stop before converging and scikit-learn prints a ConvergenceWarning; with max_iter=50000 all of them converge.

# %%
from sklearn.linear_model import Ridge, Lasso# Ridge = L2 penalty, Lasso = L1 penalty
from sklearn.model_selection import GridSearchCV

searches = {
    'Ridge': GridSearchCV(make_model(Ridge()),
                          {'reg__alpha': np.logspace(-3, 3, 25)},# 0.001 ... 1000
                          cv=CV, scoring=SCORING, refit='MAE_usd', n_jobs=-1),
    'Lasso': GridSearchCV(make_model(Lasso(max_iter=50000,precompute=True)),# enough iterations so that every alpha converges
                          {'reg__alpha': np.logspace(-6, -1, 26)},# 0.000001 ... 0.1
                          cv=CV, scoring=SCORING, refit='MAE_usd', n_jobs=-1),
}
for name, search in searches.items():
    search.fit(X_train, y_train)# training set only
    print(f"{name}: best alpha = {search.best_params_['reg__alpha']:.3g}, CV MAE = ${-search.best_score_:,.0f}")

# %% [markdown]
# ---
# ## Part 3: Validation Curves
# ---
# CV error for every alpha; the band is ± one standard deviation over the 5 folds, the dashed line is the chosen alpha.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, (name, search) in zip(axes, searches.items()):
    res = search.cv_results_
    alphas = res['param_reg__alpha'].astype(float)
    mae = -res['mean_test_MAE_usd'] / 1000# thousand USD
    std = res['std_test_MAE_usd'] / 1000
    ax.plot(alphas, mae, marker='o', ms=3)
    ax.fill_between(alphas, mae - std, mae + std, alpha=0.2)# ± 1 std over the folds
    ax.axvline(search.best_params_['reg__alpha'], color='black', linestyle='--', linewidth=1)
    ax.set_xscale('log')
    ax.set_xlabel('alpha (log scale)')
    ax.set_ylabel('CV MAE (thousand USD)')
    ax.set_title(f'{name}: CV error vs alpha')
plt.tight_layout()
plt.savefig('ridge_lasso_validation_curves.png', dpi=150)

# %% [markdown]
# Both curves are flat for small alpha and rise steeply once the penalty becomes strong (underfitting). The best alpha is small for both models and is not at the edge of the grid.

# %% [markdown]
# ---
# ## Part 4: Comparison with the Baseline Models
# ---
# The best Ridge and Lasso pipelines go through the same evaluate() function, and their rows are added to the results table of Part 1.

# %%
ridge_lasso = pd.DataFrame([
    evaluate('Ridge', searches['Ridge'].best_estimator_),# pipeline with the best alpha
    evaluate('Lasso', searches['Lasso'].best_estimator_),
]).set_index('model')

all_results = pd.concat([results, ridge_lasso])# baseline + LinReg (Part 1) + Ridge + Lasso
all_results.to_csv('ridge_lasso_cv_results.csv')# table for the progress report
print(show(all_results))

# %% [markdown]
# Linear Regression, Ridge and Lasso give practically the same result (MAE about \$68.7k, R² (log) 0.894). The differences are only a few dollars, far below the fold standard deviation (about \$1.4k). With 17,136 training rows and 92 columns, Linear Regression does not overfit, so regularisation has nothing to fix and the best alpha is small.

# %% [markdown]
# ---
# ## Part 5: Coefficient Comparison
# ---
# The target is log price, so a coefficient b means: one unit more of the feature changes the price by about (exp(b) − 1) × 100 %. For the scaled columns one unit is one standard deviation; for the 0/1 columns it is "yes vs no".
#
# The 70 zip code dummies are left out of the chart to keep it readable.

# %%
linreg = make_model(LinearRegression()).fit(X_train, y_train)# Linear Regression on the full training set
ridge = searches['Ridge'].best_estimator_
lasso = searches['Lasso'].best_estimator_

coefs = pd.DataFrame({
    'LinReg': linreg.named_steps['reg'].coef_,
    'Ridge': ridge.named_steps['reg'].coef_,
    'Lasso': lasso.named_steps['reg'].coef_,
}, index=ridge.named_steps['prep'].get_feature_names_out())# one row per column after preprocessing
coefs.index = coefs.index.str.split('__').str[1]# 'num__grade' -> 'grade'
is_zip = coefs.index.str.startswith('zipcode_')

print("Coefficients set to 0 by Lasso:", (coefs['Lasso'] == 0).sum(), "of", len(coefs))
print("  of which zip code dummies:", (coefs['Lasso'][is_zip] == 0).sum())
print("Coefficients set to 0 by Ridge:", (coefs['Ridge'] == 0).sum())# L2 shrinks but never removes

# %%
other = coefs[~is_zip].sort_values('Ridge')# the 22 non-zip features, sorted by the Ridge coefficient

ax = other.plot(kind='barh', figsize=(8, 8), width=0.8, color=['gray', 'tab:blue', 'tab:orange'])
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Coefficient (effect on log price)')
ax.set_title('Linear Regression vs Ridge vs Lasso (zip codes not shown)')
plt.tight_layout()
plt.savefig('coefficients_linreg_ridge_lasso.png', dpi=150)

# %% [markdown]
# ### Zip code effects
# The 10 cheapest and 10 most expensive zip codes according to Ridge, as a percentage price difference from the average zip code, with all other features held fixed. Ridge is used here because its penalty makes the zip code coefficients unique; in Linear Regression they are not (the 70 dummies always add up to 1, like the intercept).

# %%
zip_effect = (np.exp(coefs.loc[is_zip, 'Ridge']) - 1) * 100# Ridge zip coefficient -> % price difference vs the average zip code
zip_effect.index = zip_effect.index.str.replace('zipcode_', '')# 'zipcode_98039' -> '98039'
zip_effect = zip_effect.sort_values()
top_bottom = pd.concat([zip_effect.head(10), zip_effect.tail(10)])# 10 cheapest and 10 most expensive zip codes

ax = top_bottom.plot(kind='barh', figsize=(7, 7),
                     color=['tab:red'] * 10 + ['tab:green'] * 10)# red = cheaper, green = more expensive
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Price difference vs the average zip code (%)')
ax.set_ylabel('Zip code')
ax.set_title('Zip code effect (Ridge), other features held fixed')
plt.tight_layout()
plt.savefig('zipcode_effects_ridge.png', dpi=150)

# %% [markdown]
# **Observations**
# - At the tuned (small) alphas the three models have almost the same coefficients.
# - Largest effects: waterfront (+60%), has_basement (+22%), sqft_living (+20% per std), dist_downtown_km (−18% per std). house_age (−) and house_age_sq (+) together give the U shape found in feature engineering.
# - Lasso keeps all 22 non-zip features and sets only one zip code dummy to 0: every feature carries some information.
# - Zip codes: the most expensive is 98039 (+85%) and the cheapest 98168 (−34%) compared with the average zip code, for otherwise identical houses.
# - lat grows from LinReg to Ridge to Lasso: when the penalty shrinks the zip code dummies, part of the location information moves to the correlated columns lat, long and dist_downtown_km.
#
# ### Summary
# | Item | Value |
# |---|---|
# | Best alpha | Ridge 0.316, Lasso 1.58·10⁻⁵ (GridSearchCV, 5-fold CV, refit on MAE) |
# | CV result | LinReg, Ridge and Lasso: MAE ≈ \$68.7k, RMSE ≈ \$122k, R² (log) 0.894 |
# | Conclusion | Regularisation does not improve accuracy here, because the linear model does not overfit; the coefficients are stable |
# | Saved | ridge_lasso_cv_results.csv, ridge_lasso_validation_curves.png, coefficients_linreg_ridge_lasso.png, zipcode_effects_ridge.png |
#
# **Next step (Week 12):** k-NN regression and PCA.

# %%
# Show all figures at once at the end, so the script runs without stopping at each plot
plt.show()
