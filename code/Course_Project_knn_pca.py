# Converted from the notebook of the same name (.ipynb). Code cells are the same, except: last-line table outputs are wrapped in print(), and all plt.show() calls are replaced by one plt.show() at the end. Markdown cells are kept as comments.

# %% [markdown]
# # ENG 345 Term Project: k-NN Regression and PCA
# ---
# Week 12 step (as planned in the progress report): tune **k-NN regression** with GridSearchCV over n_neighbors and weights, with and without lat/long, and apply **PCA to the area columns** (explained variance, models on raw vs PCA features). Data, split, preprocessing pipeline and the 5 CV folds are the same as in the earlier notebooks, so every number can be compared with the Ridge/Lasso results. The test set is still not used (final comparison in Week 13).

# %% [markdown]
# ---
# ## Background
# ---
# [1]https://scikit-learn.org/stable/modules/neighbors.html#nearest-neighbors-regression
# [2]https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsRegressor.html
# [3]https://scikit-learn.org/stable/modules/decomposition.html#pca
# [4]https://en.wikipedia.org/wiki/Curse_of_dimensionality
#
# **k-NN regression** [1][2]. To predict a house, k-NN finds the k training houses closest to it (Euclidean distance over all model columns) and averages their log prices. There is no training step and no coefficients; the model is the training data itself.
# - n_neighbors (k): small k follows the data closely ; large k averages over many houses .
# - weights='uniform': every neighbour counts equally. weights='distance': closer neighbours count more (weight = 1 / distance).
# - Distances only make sense when all columns are on comparable scales, so the same scaled pipeline is used. k-NN gives **every column the same importance** in the distance; with many columns that carry little information the neighbours become less meaningful (curse of dimensionality [4]).
# - Why it is tried: the linear models showed errors at both price extremes, which points to non-linear and local effects. k-NN is local by nature: similar houses close to each other should have similar prices.
#
# **PCA** [3]. Principal Component Analysis rotates correlated columns into new, uncorrelated columns (principal components) ordered by how much variance they explain. Keeping only the first components reduces the number of columns while losing as little information as possible. Here it is applied only to the 5 area columns, which are strongly correlated (e.g. sqft_lot and sqft_lot15). It is fitted inside the pipeline, so it learns from the training folds only.

# %% [markdown]
# ---
# ## Part 1: Setup (copied from the baseline notebook)
# ---
# The code cells in this part are copied **unchanged** from Course_Project_pipeline_baseline.ipynb, as in the Ridge/Lasso notebook. `build_preprocessor()` already has the two hooks this notebook needs: num_cols (to leave out lat/long) and area_step (to add PCA).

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
# The tuned Ridge and Lasso from Week 11 are added to the same table with their best alpha (Course_Project_ridge_lasso_v2.ipynb), so that k-NN can be compared with all earlier models.

# %%
from sklearn.linear_model import Ridge, Lasso

BEST_ALPHA = {'Ridge': 0.316, 'Lasso': 1.58e-5}# best alphas found by GridSearchCV in Week 11

results = pd.concat([results, pd.DataFrame([
    evaluate('Ridge', make_model(Ridge(alpha=BEST_ALPHA['Ridge']))),
    evaluate('Lasso', make_model(Lasso(alpha=BEST_ALPHA['Lasso'], max_iter=50000, precompute=True))),
]).set_index('model')])
print(show(results))

# %% [markdown]
# ---
# ## Part 2: k-NN with GridSearchCV
# ---
# Two searches over the same grid, refit on MAE in dollars as before:
# - **with lat/long**: all 92 model columns;
# - **without lat/long**: lat and long are left out (num_cols), so location comes only from the zip code dummies and dist_downtown_km. This shows how much k-NN gains from exact coordinates ("houses next to each other").

# %%
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV

NUM_COLS_NO_LATLONG = [c for c in NUM_COLS if c not in ('lat', 'long')]# same numeric columns without the coordinates

KNN_GRID = {'reg__n_neighbors': [1, 3, 5, 7, 10, 15, 20, 30, 50],
            'reg__weights': ['uniform', 'distance']}

knn_searches = {
    'k-NN': GridSearchCV(make_model(KNeighborsRegressor()), KNN_GRID,
                         cv=CV, scoring=SCORING, refit='MAE_usd', n_jobs=-1),
    'k-NN (no lat/long)': GridSearchCV(make_model(KNeighborsRegressor(), num_cols=NUM_COLS_NO_LATLONG), KNN_GRID,
                                       cv=CV, scoring=SCORING, refit='MAE_usd', n_jobs=-1),
}
for name, search in knn_searches.items():
    search.fit(X_train, y_train)# training set only
    print(f"{name}: best {search.best_params_}, CV MAE = ${-search.best_score_:,.0f}")# scikit-learn returns error as negative.

# %% [markdown]
# ### Validation curves
# CV MAE for every k; one line per weights option, the band is +- one standard deviation over the 5 folds.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, (name, search) in zip(axes, knn_searches.items()):
    res = pd.DataFrame(search.cv_results_)
    for w, part in res.groupby('param_reg__weights'):
        k = part['param_reg__n_neighbors'].astype(int)
        mae = -part['mean_test_MAE_usd'] / 1000# thousand USD
        std = part['std_test_MAE_usd'] / 1000
        ax.plot(k, mae, marker='o', ms=3, label=f'weights={w}')
        ax.fill_between(k, mae - std, mae + std, alpha=0.2)
    ax.axvline(search.best_params_['reg__n_neighbors'], color='black', linestyle='--', linewidth=1)# chosen k
    ax.set_xscale('log')
    ax.set_xlabel('n_neighbors (log scale)')
    ax.set_title(name)
    ax.legend()
axes[0].set_ylabel('CV MAE (thousand USD)')
plt.tight_layout()
plt.savefig('knn_validation_curves.png', dpi=150)

# %%
from sklearn.metrics.pairwise import haversine_distances

# (1) CV MAE with and without lat/long for every k (weights='distance')
mae_by_k = {}
for name, search in knn_searches.items():
    res = pd.DataFrame(search.cv_results_)
    res = res[res['param_reg__weights'] == 'distance']# only the 'distance' rows of the grid
    mae_by_k[name] = (-res['mean_test_MAE_usd']).values# errors come back negative, flip the sign
latlong_gap = pd.DataFrame(mae_by_k, index=pd.Index(res['param_reg__n_neighbors'].astype(int), name='k'))
latlong_gap['difference'] = latlong_gap['k-NN (no lat/long)'] - latlong_gap['k-NN']# extra error without coordinates
print("CV MAE (thousand USD), weights='distance'")
print((latlong_gap / 1000).round(1).to_string())

# (2) How far away on the map are the neighbours each model picks?
sample = X_train.sample(500, random_state=RANDOM_STATE)# 500 random training houses
coords_train = np.radians(X_train[['lat', 'long']].values)# haversine needs radians
coords_sample = np.radians(sample[['lat', 'long']].values)
print()
for name, search in knn_searches.items():
    model = search.best_estimator_# best pipeline (k = 7, distance)
    Z_train = model.named_steps['prep'].transform(X_train)# training houses in the model's feature space
    Z_sample = model.named_steps['prep'].transform(sample)
    _, idx = model.named_steps['reg'].kneighbors(Z_sample, n_neighbors=8)# 8 because the closest one is the house itself
    idx = idx[:, 1:]# drop the house itself, keep its 7 neighbours
    km = np.concatenate([haversine_distances(coords_sample[[i]], coords_train[idx[i]]).ravel() * 6371# Earth radius in km
                         for i in range(len(sample))])
    print(f"{name}: median distance to neighbours = {np.median(km):.2f} km, within 1 km: {(km < 1).mean():.0%}")

# %% [markdown]
# - Both searches choose **k = 7 with weights='distance'**: closer houses get more weight, and k is not at the edge of the grid.
# - k = 1 is clearly worse (one neighbour is too noisy); beyond k = 7 the error rises again because the neighbours are less similar.
# - 'distance' is better than 'uniform' for every k > 1 (for k = 1 the two options are the same).
# - Without lat/long the error is $6k–14k$ higher for every k ($8.2k$ at the best k): exact coordinates matter for k-NN, because they make houses on the same street real neighbours.

# %%
knn_results = pd.DataFrame([evaluate(name, search.best_estimator_)# best pipeline of each search
                            for name, search in knn_searches.items()]).set_index('model')
print(show(pd.concat([results, knn_results])))

# %% [markdown]
# **k-NN is worse than the linear models** (MAE $85.5k$ vs $68.7k$, R² (log) 0.843 vs 0.894), and it stays just below the proposal's target of R² (log) ≥ 0.85. Likely reasons:
# - k-NN gives every one of the 92 columns the same weight in the distance. The 70 zip code dummies, the month columns and weak features count as much as grade or sqft_living, while the linear models learn a weight per column (curse of dimensionality).
# - The RMSE is much higher ($168k$ vs $122k$): k-NN cannot predict beyond the prices of its neighbours, so the most expensive houses (few similar neighbours) get large errors.

# %% [markdown]
# ---
# ## Part 3: PCA on the Area Columns
# ---
# PCA is fitted on the 5 area columns of the training set, after the same log1p + scaling as in the pipeline.

# %%
from sklearn.decomposition import PCA

area_pca = Pipeline([('log1p', FunctionTransformer(np.log1p)),
                     ('scale', StandardScaler()),
                     ('pca', PCA())]).fit(X_train[AREA_COLS])# all 5 components, training set only
pca = area_pca.named_steps['pca']

evr = pd.DataFrame({'explained variance': pca.explained_variance_ratio_,
                    'cumulative': np.cumsum(pca.explained_variance_ratio_)},
                   index=[f'PC{i+1}' for i in range(len(AREA_COLS))])
print(evr.round(3).to_string())

loadings = pd.DataFrame(pca.components_, columns=AREA_COLS, index=evr.index)# weight of each area column in each component
print()
print(loadings.round(2).to_string())

# %%
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(evr.index, evr['explained variance'] * 100, label='per component')
ax.plot(evr.index, evr['cumulative'] * 100, marker='o', color='black', label='cumulative')
ax.axhline(90, color='gray', linestyle='--', linewidth=1)# common 90 % threshold
ax.set_ylabel('Explained variance (%)')
ax.set_title('PCA on the 5 area columns')
ax.legend()
plt.tight_layout()
plt.savefig('pca_explained_variance.png', dpi=150)

# %% [markdown]
# - PC1 (51 %) is the overall **size** of the house and lot: all columns have positive weights. PC2 separates **living area/basement from lot size** (large house on a small lot vs the opposite). PC3 is mainly the **basement**.
# - PC4 is the difference between the house's own living area and its neighbours' (sqft_living − sqft_living15), PC5 the same for lot size (sqft_lot15 − sqft_lot). They explain little variance (4.7 % and 1.6 %).
# - **4 components keep 98.4 %** of the variance (3 keep 93.8 %, just below the usual 90 % threshold).

# %% [markdown]
# ---
# ## Part 4: Raw vs PCA Features
# ---
# The area block of the pipeline is replaced by its first n principal components (area_step=PCA(n)), for n = 1 ... 5, and the models are evaluated with the same CV. n = 5 keeps all the information (only a rotation), so it should match the raw features. Linear Regression (the final model, chosen in Week 13) needs no tuning and k-NN uses the best settings from Part 2; all other columns are unchanged.

# %%
best_knn = knn_searches['k-NN'].best_params_
pca_models = {
    'Linear Regression': lambda n: make_model(LinearRegression(), area_step=PCA(n_components=n)),
    'k-NN': lambda n: make_model(KNeighborsRegressor(n_neighbors=best_knn['reg__n_neighbors'],
                                                     weights=best_knn['reg__weights']), area_step=PCA(n_components=n)),
}
pca_rows = []
for name, build in pca_models.items():
    for n in range(1, len(AREA_COLS) + 1):
        row = evaluate(f'{name} + PCA({n})', build(n))
        row['n_components'] = n
        pca_rows.append(row)
pca_results = pd.DataFrame(pca_rows).set_index('model')
print(show(pca_results.drop(columns='n_components')))

# %%
raw_mae = {'Linear Regression': results.loc['Linear Regression', 'MAE_usd mean'], 'k-NN': knn_results.loc['k-NN', 'MAE_usd mean']}# models on raw area columns

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, name in zip(axes, pca_models):
    part = pca_results[pca_results.index.str.startswith(name)]
    ax.errorbar(part['n_components'], part['MAE_usd mean'] / 1000, yerr=part['MAE_usd std'] / 1000,
                marker='o', capsize=3, label='PCA features')
    ax.axhline(raw_mae[name] / 1000, color='black', linestyle='--', linewidth=1, label='raw area columns')
    ax.set_xlabel('Number of area components kept')
    ax.set_ylabel('CV MAE (thousand USD)')
    ax.set_title(name)
    ax.legend()
plt.tight_layout()
plt.savefig('pca_raw_vs_components.png', dpi=150)

# %% [markdown]
# - **Linear Regression:** with 1–3 components the error is $2.7k–5.5k$ higher; with 4 components it is back to $68.8k$, only $137$ above the raw features (far below the fold std of $1.4k$). With 5 components it is exactly the raw result, as expected: PCA with all components is only a rotation of the 5 area columns, and Linear Regression finds the same predictions for any rotation of its inputs.
# - PC4 explains only 4.7 % of the variance but improves Linear Regression by \$2.5k: **low variance does not mean low importance for the target**. Whether a house is bigger than its neighbours' houses matters for its price.
# - **k-NN:** the number of components hardly matters (all within \$450), because the area block is only 5 of 92 columns in the distance.
# - **Conclusion:** PCA reduces the area block from 5 to 4 columns without losing accuracy, but it does not improve any model. With only 5 area columns and 17,136 training rows, dimensionality is not the problem for the linear models.

# %% [markdown]
# ---
# ## Part 5: Results Table
# ---

# %%
all_results = pd.concat([results, knn_results,
                         pca_results.loc[['Linear Regression + PCA(4)', 'k-NN + PCA(4)']].drop(columns='n_components')])
all_results.to_csv('knn_pca_cv_results.csv')# table for the final report
print(show(all_results))

# %% [markdown]
# ### Summary
# | Item | Value |
# |---|---|
# | Best k-NN | n_neighbors = 7, weights = 'distance' (GridSearchCV, 5-fold CV, refit on MAE), with and without lat/long |
# | k-NN CV result | MAE \$85.5k, RMSE \$168k, R² (log) 0.843; without lat/long MAE \$93.7k, R² (log) 0.808 |
# | PCA | 4 of 5 area components keep 98.4 % of the variance; Linear Regression + PCA(4) MAE \$68.8k (= raw), k-NN unchanged |
# | Best model so far | Linear Regression, Ridge and Lasso are equal (MAE ≈ \$68.7k, R² (log) 0.894) |
# | Saved | knn_pca_cv_results.csv, knn_validation_curves.png, pca_explained_variance.png, pca_raw_vs_components.png |
#
# **Next step (Week 13):** final comparison of the tuned models on the locked test set, residual analysis and error map.

# %%
# Show all figures at once at the end, so the script runs without stopping at each plot
plt.show()
