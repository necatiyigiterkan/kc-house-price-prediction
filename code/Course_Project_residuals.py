# Converted from the notebook of the same name (.ipynb). Code cells are the same, except: last-line table outputs are wrapped in print(), and all plt.show() calls are replaced by one plt.show() at the end. Markdown cells are kept as comments.

# %% [markdown]
# # ENG 345 Term Project: Final Test Comparison, Residual Analysis and Error Map
# ---
# Week 13 step (as planned in the progress report): the tuned models are trained on the whole training set and evaluated **once** on the locked test set. The errors (residuals) of the best model are then analysed against the predicted price and the key features, and shown on a map of King County. Data, split and preprocessing pipeline are the same as in the earlier notebooks.

# %% [markdown]
# ---
# ## Background
# ---
# [1]https://scikit-learn.org/stable/modules/cross_validation.html
# [2]https://en.wikipedia.org/wiki/Errors_and_residuals
# [3]https://scikit-learn.org/stable/auto_examples/model_selection/plot_cv_predict.html
# [4]https://en.wikipedia.org/wiki/Spatial_analysis
#
# **Why the test set is used only now** [1]. All choices (features, alpha, k, PCA) were made with 5-fold CV on the training set. The test set (20 %, 4,284 houses) was never seen, so its error is an honest estimate of how the models work on new houses. It is used once, after all choices are fixed; changing a model after looking at the test result would make the estimate optimistic.
#
# **Residual** [2]. residual = actual value − predicted value. Here it is computed on the log price (the target of the model):
# - residual > 0: the house sold for **more** than predicted (the model under-predicts);
# - residual < 0: it sold for **less** than predicted (the model over-predicts).
# - A log residual of 0.1 means the actual price is about e^0.1 − 1 ≈ 10.5 % above the prediction, so log residuals are **percentage errors**.
#
# A good model has residuals centred on 0 with no pattern [3]: if the residuals change with the predicted price or with a feature, the model misses something there.
#
# **Error map** [4]. Plotting each test house at its lat/long and colouring it by its residual shows whether the errors are random in space or whether whole areas are over- or under-predicted (spatial pattern).

# %% [markdown]
# ---
# ## Part 1: Setup (copied from the baseline notebook)
# ---
# The code cells in this part are copied **unchanged** from Course_Project_pipeline_baseline.ipynb, as in the earlier notebooks.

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
print(df.shape)
print("Missing values:", df.isnull().sum().sum())# should be 0

# %%
TARGET = 'log_price'
NOT_INPUTS = ['price', 'log_price','yr_renovated','date','sale_month']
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
                  ('scale', StandardScaler())]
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
    return r2_score(np.exp(y_true_log), np.exp(y_pred_log))

SCORING = {
    'MAE_usd': make_scorer(mae_usd, greater_is_better=False),
    'RMSE_usd': make_scorer(rmse_usd, greater_is_better=False),
    'R2_log': 'r2',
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
# ## Part 2: Final Comparison on the Test Set
# ---
# Each model gets its best settings from the earlier notebooks (Ridge/Lasso: Week 11, k-NN: Week 12), is fitted on all 17,136 training houses and predicts the 4,284 test houses. The CV MAE from the training set is shown next to the test MAE: if they are close, the CV estimate was reliable and the model does not overfit.

# %%
from sklearn.linear_model import Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor

final_models = {
    'Mean baseline': make_model(DummyRegressor(strategy='mean')),
    'Linear Regression': make_model(LinearRegression()),
    'Ridge': make_model(Ridge(alpha=0.316)),# best alpha from Week 11
    'Lasso': make_model(Lasso(alpha=1.58e-5, max_iter=50000, precompute=True)),# best alpha from Week 11
    'k-NN': make_model(KNeighborsRegressor(n_neighbors=7, weights='distance')),# best k-NN from Week 12
}
cv_mae = {'Mean baseline': 221126, 'Linear Regression': 68674, 'Ridge': 68670, 'Lasso': 68663, 'k-NN': 85466}# CV MAE (USD) from knn_pca_cv_results.csv

test_pred = {}# test predictions (log price) of each model, used again below
rows = []
for name, model in final_models.items():
    model.fit(X_train, y_train)# whole training set
    pred = model.predict(X_test)# first and only use of the test set
    test_pred[name] = pred
    rows.append({'model': name,
                 'CV MAE_usd': cv_mae[name],
                 'test MAE_usd': mae_usd(y_test, pred),
                 'test RMSE_usd': rmse_usd(y_test, pred),
                 'test R2_log': r2_score(y_test, pred),
                 'test R2_usd': r2_usd(y_test, pred)})
test_results = pd.DataFrame(rows).set_index('model')
test_results.to_csv('test_results.csv')# final table for the report
print(show(test_results))

# %% [markdown]
# **Result:** the ranking on the test set is the same as in CV. The three linear models are practically identical (within $10$) and clearly the best: test MAE $72.2k$, RMSE $132k$, R² (log) 0.888. k-NN is second (MAE $89.0k$, R² (log) 0.844) and the mean baseline is far behind.
# - Every test MAE is about \$3.5k–4.5k (5 %) higher than its CV MAE, **including the mean baseline**, which has no parameters to overfit. So the test set is simply a bit harder than the average CV fold; the tuned models do not overfit.
# - R² (log) 0.888 meets the proposal's target of R² (log) ≥ 0.85. **Linear Regression** is used as the final model in the rest of the notebook. Ridge and Lasso give the same accuracy (within $10$, far below the fold std of $1.4k$), so the simplest model is chosen: it has no hyperparameter to tune and its coefficients can be read directly. The penalties do not help here because the tuned alphas are very small (Ridge 0.316, Lasso 1.58e-5): with 17,136 training houses and 92 columns, plain least squares is already stable.

# %% [markdown]
# ---
# ## Part 3: Residual Analysis (Linear Regression, test set)
# ---

# %%
res = X_test.copy()
res['actual_log'] = y_test
res['pred_log'] = test_pred['Linear Regression']
res['residual'] = res['actual_log'] - res['pred_log']# log residual (> 0: under-predicted)
res['actual_usd'] = np.exp(res['actual_log'])
res['pred_usd'] = np.exp(res['pred_log'])
res['error_usd'] = res['actual_usd'] - res['pred_usd']# same sign as residual, in dollars
res['abs_pct_error'] = (res['error_usd'].abs() / res['actual_usd']) * 100# error as % of the real price

print(f"Mean residual (log): {res['residual'].mean():.4f}")# close to 0 means no overall bias
print(f"Std of residuals (log): {res['residual'].std():.3f}")
print(f"Median absolute % error: {res['abs_pct_error'].median():.1f} %")
print(f"Houses within 10 % / 20 % of the price: {(res['abs_pct_error'] < 10).mean():.0%} / {(res['abs_pct_error'] < 20).mean():.0%}")

# %% [markdown]
# ### Predicted vs actual, residuals vs predicted, distribution

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

ax = axes[0]# (a) predicted vs actual
ax.scatter(res['pred_log'], res['actual_log'], s=4, alpha=0.3)
lims = [res[['pred_log', 'actual_log']].min().min(), res[['pred_log', 'actual_log']].max().max()]
ax.plot(lims, lims, color='black', linewidth=1)# perfect prediction line
ax.set_xlabel('Predicted log price')
ax.set_ylabel('Actual log price')
ax.set_title('(a) Predicted vs actual')

ax = axes[1]# (b) residuals vs predicted
ax.scatter(res['pred_log'], res['residual'], s=4, alpha=0.3)
ax.axhline(0, color='black', linewidth=1)
bins = pd.qcut(res['pred_log'], 10)# 10 equal-size groups of predicted price
trend = res.groupby(bins, observed=True)[['pred_log', 'residual']].mean()
ax.plot(trend['pred_log'], trend['residual'], color='red', marker='o', label='mean per decile')
ax.set_xlabel('Predicted log price')
ax.set_ylabel('Residual (log)')
ax.set_title('(b) Residuals vs predicted')
ax.legend()

ax = axes[2]# (c) distribution of residuals
ax.hist(res['residual'], bins=60, density=True, alpha=0.7)
x = np.linspace(-1, 1, 200)
s = res['residual'].std()
ax.plot(x, np.exp(-x**2 / (2 * s**2)) / (s * np.sqrt(2 * np.pi)), color='black', label='normal, same std')
ax.set_xlim(-1, 1)
ax.set_xlabel('Residual (log)')
ax.set_title('(c) Distribution of residuals')
ax.legend()

plt.tight_layout()
plt.savefig('residuals_overview.png', dpi=150)

# %%
res['price_decile'] = pd.qcut(res['actual_usd'], 10, labels=range(1, 11))# 1 = cheapest 10 %, 10 = most expensive 10 %
by_decile = res.groupby('price_decile', observed=True).agg(
    price_range=('actual_usd', lambda p: f"${p.min()/1000:,.0f}k - ${p.max()/1000:,.0f}k"),
    mean_residual_log=('residual', 'mean'),
    MAE_usd=('error_usd', lambda e: e.abs().mean()),
    median_abs_pct=('abs_pct_error', 'median'))
print(by_decile.round(3).to_string())

# %% [markdown]
# - **(a)** The points follow the diagonal over the whole price range. The mean residual is −0.0006, so there is **no overall bias**. Half of the test houses are predicted within 10 % of their price (median error 9.4 %), 80 % within 20 %.
# - **(b)** Grouped by **predicted** price, the mean residual is flat at about 0 (only +0.03 at both ends), and the spread is about the same everywhere: the model is not biased for any range of predictions.
# - **(c)** The residuals are centred on 0 but more peaked than a normal curve, with **heavier tails**: most houses are predicted well, and a few have very large errors (see the table of largest errors below).
# - **By actual price decile (table):** the cheapest 10 % are over-predicted (mean residual −0.125) and the most expensive 10 % under-predicted (+0.115); they also have the largest % errors (14.8 % and 13.1 %). The model pulls extreme prices toward the average. Part of this is expected whenever residuals are grouped by the *actual* price (a house in the top decile is often there partly because of a positive "surprise"), which is why (b) shows no such pattern. In dollars the top decile is by far the worst (MAE \$231k), so expensive houses drive most of the RMSE.

# %% [markdown]
# ### Residuals vs key features
# Mean residual (with ± one standard deviation band) in groups of four important features. A flat line at 0 means the model handles that feature well.

# %%
features = {'grade': 'grade (construction quality)',
            'sqft_living': 'sqft_living (deciles)',
            'house_age': 'house_age (deciles)',
            'dist_downtown_km': 'dist_downtown_km (deciles)'}

fig, axes = plt.subplots(1, 4, figsize=(18, 4), sharey=True)
for ax, (col, label) in zip(axes, features.items()):
    groups = res[col] if col == 'grade' else pd.qcut(res[col], 10, duplicates='drop')# grade is already a small integer scale
    stats = res.groupby(groups, observed=True).agg(x=(col, 'median'), mean=('residual', 'mean'),
                                                    std=('residual', 'std'), n=('residual', 'size'))
    stats = stats[stats['n'] >= 10]# skip tiny groups (e.g. grade 3 or 13)
    ax.plot(stats['x'], stats['mean'], marker='o')
    ax.fill_between(stats['x'], stats['mean'] - stats['std'], stats['mean'] + stats['std'], alpha=0.2)
    ax.axhline(0, color='black', linewidth=1)
    ax.set_xlabel(label)
axes[0].set_ylabel('Residual (log)')
plt.suptitle('Linear Regression test residuals vs key features')
plt.tight_layout()
plt.savefig('residuals_vs_features.png', dpi=150)

# %% [markdown]
# - For all four features the mean residual stays within ± 0.04 of 0, so the log transform of the area columns, the house_age² term and the distance feature already capture their main (non-linear) effects. The only exception is grade 12 (+0.11), a small group of luxury houses that are under-predicted.
# - The spread (band) is larger for **low grades**, **small houses** and **very old houses**: these houses are harder to price, probably because their real condition varies more than the condition column shows.

# %% [markdown]
# ### Largest errors
# The 10 test houses with the largest absolute log residual.

# %%
cols = ['actual_usd', 'pred_usd', 'residual', 'abs_pct_error', 'sqft_living', 'grade', 'condition', 'house_age', 'view', 'waterfront', 'zipcode']
worst = res.reindex(res['residual'].abs().sort_values(ascending=False).index)[cols].head(10)
print(worst.round(2).to_string())

# %% [markdown]
# Two kinds of houses appear:
# - **Sold far below the prediction** (negative residual, e.g. a 2,370 sqft grade-9 house sold for $301k$  instead of $890k$ $): good size and grade on paper, but a low price. Likely causes are information that is not in the data, such as a sale between family members, a forced sale or a house in very bad shape.
# - **Sold far above the prediction** (positive residual, e.g. a 410 sqft grade-4 house sold for \$325k): very small or low-grade houses whose price comes mostly from the **land and location**, not the building (probably bought to be torn down and rebuilt).
#
# These are not data errors that should be removed, but they show the limit of any model that only sees these columns.

# %% [markdown]
# ---
# ## Part 4: Error Map
# ---
# Each test house is drawn at its lat/long and coloured by its Linear Regression residual (red: sold for more than predicted, blue: sold for less). The colour scale is cut at ± 0.4 (≈ ± 40 %) so that a few extreme houses do not hide the rest. The second map shows the **mean residual per zip code** (all test houses of the zip code), point size = number of test houses.

# %%
from matplotlib.colors import TwoSlopeNorm

norm = TwoSlopeNorm(vmin=-0.4, vcenter=0, vmax=0.4)# white = 0, same scale on both sides
fig, axes = plt.subplots(1, 2, figsize=(15, 7), sharex=True, sharey=True)

ax = axes[0]# (a) every test house
order = res['residual'].abs().sort_values().index# draw large errors last so they are on top
sc = ax.scatter(res.loc[order, 'long'], res.loc[order, 'lat'], c=res.loc[order, 'residual'],
                cmap='coolwarm', norm=norm, s=6)
ax.set_title('(a) Linear Regression residual of each test house')

ax = axes[1]# (b) mean residual per zip code
zip_res = res.groupby('zipcode').agg(lat=('lat', 'mean'), long=('long', 'mean'),
                                     mean_residual=('residual', 'mean'), n=('residual', 'size'))
ax.scatter(res['long'], res['lat'], s=1, color='lightgray')# all houses in the background
ax.scatter(zip_res['long'], zip_res['lat'], c=zip_res['mean_residual'], cmap='coolwarm', norm=norm,
           s=zip_res['n'] * 3, edgecolor='black', linewidth=0.5)
ax.set_title('(b) Mean residual per zip code (size = test houses)')

ax.plot(-122.33000, 47.60389, marker='*', color='black', markersize=14)# downtown Seattle (same point as in feature engineering)
for ax in axes:
    ax.set_xlabel('Longitude')
    ax.set_aspect(1 / np.cos(np.radians(47.5)))# so that 1 km looks the same in both directions
axes[0].set_ylabel('Latitude')
fig.colorbar(sc, ax=axes, shrink=0.7, label='Residual (log): actual - predicted')
plt.savefig('error_map.png', dpi=150, bbox_inches='tight')

print(f"Mean residual per zip code: min {zip_res['mean_residual'].min():.3f}, max {zip_res['mean_residual'].max():.3f}")

# %% [markdown]
# ### Are the errors random in space?
# If the errors were random in space, the residual of a house would have nothing to do with the residuals of the houses next to it. The check below finds, for each test house, its 7 nearest test houses on the map (haversine distance) and compares the house's residual with their mean residual.

# %%
from sklearn.neighbors import NearestNeighbors

coords = np.radians(res[['lat', 'long']].values)# haversine needs radians
nn = NearestNeighbors(n_neighbors=8, metric='haversine').fit(coords)
dist, idx = nn.kneighbors(coords)# the first neighbour is the house itself
neighbour_mean = res['residual'].values[idx[:, 1:]].mean(axis=1)# mean residual of the 7 nearest other test houses

r = np.corrcoef(res['residual'], neighbour_mean)[0, 1]
print(f"Median distance to the 7 nearest test houses: {np.median(dist[:, 1:]) * 6371:.2f} km")# Earth radius in km
print(f"Correlation between a house's residual and its neighbours' mean residual: {r:.3f}")

for name in ['Linear Regression', 'k-NN']:# same check for k-NN, which uses the neighbours directly
    e = (y_test - test_pred[name]).values
    print(f"{name}: correlation = {np.corrcoef(e, e[idx[:, 1:]].mean(axis=1))[0, 1]:.3f}")

# %% [markdown]
# - **(a)** All zip code means are between −0.05 and +0.08 (pale colours): no zip code is clearly over- or under-priced as a whole. This is expected, because the zip code dummies give every zip code its own correction.
# - **Spatial check:** the correlation is about 0.31 (moderate): a house's error is partly shared with houses about 0.5 km away. There is **very local** price information (water view, street, block) that zip code, lat/long and a straight-line distance to downtown cannot describe. k-NN shows the same correlation (0.32 vs 0.31 for Linear Regression), so simply averaging the neighbours' prices does not capture it either.

# %% [markdown]
# ---
# ## Part 5: Summary
# ---

# %%
summary = test_results[['CV MAE_usd', 'test MAE_usd', 'test RMSE_usd', 'test R2_log']]
print(show(summary))

# %% [markdown]
# | Item | Result |
# |---|---|
# | Final model | Linear Regression (simplest; Ridge and Lasso are equal within \$10, so their penalties add nothing) |
# | Test result (Linear Regression) | MAE \$72.2k, RMSE \$132k, R² (log) 0.888, median error 9.4 % |
# | Test vs CV | all models about 5 % worse on test, the baseline too, ranking unchanged: no overfitting |
# | Residuals | no overall bias, flat vs predicted price; heavy tails; cheapest and most expensive houses pulled toward the mean |
# | Features | no clear pattern vs grade, sqft_living, house_age, dist_downtown_km (only grade 12 under-predicted) |
# | Error map | zip code means close to 0, neighbour correlation 0.31 for Linear Regression and 0.32 for k-NN |
# | Saved | test_results.csv, residuals_overview.png, residuals_vs_features.png, error_map.png |
#
# **Next step (Week 14):** final report and presentation.

# %%
# Show all figures at once at the end, so the script runs without stopping at each plot
plt.show()
