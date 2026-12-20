# Converted from the notebook of the same name (.ipynb). Code cells are the same, except: last-line table outputs are wrapped in print(), and all plt.show() calls are replaced by one plt.show() at the end. Markdown cells are kept as comments.

# %% [markdown]
# # ENG 345 Term Project: Feature Engineering
# ---
# This notebook continues from Course_Project_data_cln.ipynb (data cleaning). It reads the cleaned dataset kc_house_clean.csv, adds the features proposed in Section 4 of the proposal and saves the result as kc_house_features.csv for the modelling notebooks.
#
# **What the cleaning notebook already did:** removed the 0-bedroom / 0-bathroom rows, kept the last sale of each repeat-sold house, corrected the 33-bedroom record to 3, set yr_renovated to 0 for the 6 houses renovated after their sale, and dropped sqft_above. The cleaned data has 21,420 rows and 20 columns.
#
# **Features added here**
#
# | Feature | Source columns | Why |
# |---|---|---|
# | house_age, house_age_sq | date, yr_built | Age at the time of sale, plus a squared term for the U-shaped age–price relation |
# | is_renovated | yr_renovated | 0 in yr_renovated is not a real year, so a 0/1 flag is used instead |
# | has_basement | sqft_basement | Presence of a basement |
# | month_sin, month_cos | date | Seasonality, with December next to January |
# | months_since_start | date | Possible market trend over the 13 months |
# | dist_downtown_km | lat, long | Distance to downtown Seattle |
#
# **Leakage rule.** Every feature here is computed from the row's own columns only (row-wise), so computing them before the train/test split cannot leak information from the test set. For example; a houses age is computed using date and yr_built, and the result is irrelated with other houses ages. Even the test houses would be in the dataset, the result would be same. Anything that uses statistics of many rows (scaling, one-hot encoding of zipcode, PCA) is **not** done here; it will be fitted inside the scikit-learn pipeline on the training folds only. Price per square foot is not used because it is computed from the target.

# %%
import numpy as np
import pandas as pd
pd.set_option('display.width', None)# use the full terminal width when printing tables
pd.set_option('display.max_columns', None)# print all columns, no '...' in the middle
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))# run from the script's own folder, so csv files are found by name

# %% [markdown]
# ---
# ## Part 1: Loading the Cleaned Data
# ---

# %%
df = pd.read_csv('kc_house_clean.csv', parse_dates=['date'])# read the cleaned data; parse_dates turns the date text back into datetime
print(df.shape)# should be (21420, 20)
print(df['date'].dtype)# should be a datetime type, not object

# %%
print("Missing values:", df.isnull().sum().sum())# total number of missing cells, should be 0
print("Duplicate ids:", df['id'].duplicated().sum())# repeat sales were removed in cleaning, should be 0
print("Date range:", df['date'].min().date(), "to", df['date'].max().date())# first and last sale in the data

# %% [markdown]
# ---
# ## Part 2: Feature Engineering
# ---
# ### 1. Sale year and sale month
# Both are read from 'date'. They are not model features by themselves; they are the inputs of house age, the month encoding and the trend feature below.

# %%
df['sale_year'] = df['date'].dt.year
df['sale_month'] = df['date'].dt.month
print(df['sale_year'].value_counts().sort_index())# number of sales per year

# %% [markdown]
# ### 2. House age at the time of sale
# house_age = sale year − yr_built. The cleaning notebook found 12 houses built after their sale year (sold before construction was finished). Their age would be negative, so it is set to 0: at the time of sale they were new houses.

# %% [markdown]
# [1]https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.clip.html

# %%
df['house_age'] = df['sale_year'] - df['yr_built']
print("Negative ages before the fix:", (df['house_age'] < 0).sum())# should be the 12 pre-sale houses
df['house_age'] = df['house_age'].clip(lower=0)
print("Negative ages after the fix:", (df['house_age'] < 0).sum())# should be 0
print(df['house_age'].describe().round(1))# distribution of house age

# %% [markdown]
# #### 2.1 The age–price relation is U-shaped
# The median log price is plotted for age groups. A linear model fits a straight line, so it can only say "older is cheaper" or "older is more expensive". The cell also compares a straight-line fit with a quadratic fit of log price on age.

# %% [markdown]
# [2]https://numpy.org/doc/2.5/reference/generated/numpy.polyfit.html
# [3]https://numpy.org/doc/2.5/reference/generated/numpy.polyval.html

# %%
log_price = np.log(df['price'])# log of the target, used here only to look at the relation
age_bins = pd.cut(df['house_age'], bins=[-1, 5, 15, 30, 50, 70, 90, 120])# group ages into ranges
print(log_price.groupby(age_bins).median().round(3))# median log price in each age group

def r2_of_poly_fit(x, y, degree):
    coefs = np.polyfit(x, y, degree)# least-squares polynomial fit of y on x
    residuals = y - np.polyval(coefs, x)# what the fit cannot explain, evaluate polynomial at specific values.
    return 1 - residuals.var() / y.var()# share of the variance of y that the fit explains, how many of the variance of price explained?

print("\nR² of log price on age, straight line:", round(r2_of_poly_fit(df['house_age'], log_price, 1), 4))# linear term only
print("R² of log price on age, quadratic     :", round(r2_of_poly_fit(df['house_age'], log_price, 2), 4))# linear + squared term

plt.figure(figsize=(8, 4))
sns.boxplot(x=age_bins, y=log_price, color='steelblue')# log price distribution in each age group
plt.xlabel('House age at sale (years)')
plt.ylabel('log(price)')
plt.title('log(price) by house age')
plt.tight_layout()
plt.savefig('age_vs_log_price.png', dpi=150)

# %% [markdown]
# New houses and very old houses are the most expensive; houses aged about 30–70 years at the time of sale (built roughly 1945–1985) are the cheapest. On its own, the squared term raises the explained variance from about 0.6% to about 4.6%. 

# %%
df['house_age_sq'] = df['house_age'] ** 2# squared age, lets a linear model fit a U-shaped curve
print("Correlation between age and age²:", round(df['house_age'].corr(df['house_age_sq']), 3))# expected to be high

# %% [markdown]
# ### 3. is_renovated and has_basement flags
# - yr_renovated holds 0 for never-renovated houses. A linear model would read 0 as "renovated in year 0", so the raw column is replaced by a 0/1 flag. The 6 houses renovated after their sale were already set to 0 in the cleaning notebook.
# - has_basement marks whether the house has a basement. sqft_basement itself is kept, as decided in the cleaning notebook: the flag tells *whether* there is a basement, sqft_basement tells *how large* it is.

# %%
df['is_renovated'] = (df['yr_renovated'] > 0).astype(int)# 1 if the house was renovated before the sale, else 0
df['has_basement'] = (df['sqft_basement'] > 0).astype(int)# 1 if the house has any basement area, else 0
print(f"Renovated houses   : {df['is_renovated'].sum():5d} ({df['is_renovated'].mean():.1%})")
print(f"Houses with basement: {df['has_basement'].sum():5d} ({df['has_basement'].mean():.1%})")

# %%
flag_effect = pd.DataFrame({
    'median price, flag = 0': [df.loc[df[f] == 0, 'price'].median() for f in ['is_renovated', 'has_basement']],# typical price without the feature
    'median price, flag = 1': [df.loc[df[f] == 1, 'price'].median() for f in ['is_renovated', 'has_basement']],# typical price with the feature
}, index=['is_renovated', 'has_basement'])
print(flag_effect.round(0).to_string())# show the difference in dollars

# %% [markdown]
# Both flags go with a higher median price. 
#
# [3]https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html#trigonometric-features
#
# ### 4. Sale month (seasonality)
# If the month were given as a number from 1 to 12, the model would treat December (12) and January (1) as far apart, although they are neighbouring winter months. The month is therefore placed on a circle with two columns:
#
# $$\text{month\_sin} = \sin\left(\frac{2\pi \cdot \text{month}}{12}\right), \qquad \text{month\_cos} = \cos\left(\frac{2\pi \cdot \text{month}}{12}\right)$$
#
# One-hot encoding (11 dummy columns) would also work. The cyclic encoding is chosen because it needs only 2 columns and keeps neighbouring months close, which also matters for the distances k-NN computes.

# %%
df['month_sin'] = np.sin(2 * np.pi * df['sale_month'] / 12)# position of the month on a circle, sine part
df['month_cos'] = np.cos(2 * np.pi * df['sale_month'] / 12)# position of the month on a circle, cosine part
check = df.groupby('sale_month')[['month_sin', 'month_cos']].first().round(3)# one row per month to check the values
print(check.to_string())# December and January should have close values

# %% [markdown]
# #### 4.1 Trend over the 13 months
# The data runs from May 2014 to May 2015, so "May" contains sales from two different years. `months_since_start` counts the months since May 2014 (0 to 12). The start month is written as a fixed constant, not taken from the data, so that a new house in the demo gets the same value.

# %%
START_YEAR, START_MONTH = 2014, 5# first month of the dataset (May 2014), fixed constant
df['months_since_start'] = (df['sale_year'] - START_YEAR) * 12 + (df['sale_month'] - START_MONTH)# 0 for May 2014, 12 for May 2015
print(df['months_since_start'].value_counts().sort_index().to_string())# number of sales per month index

monthly = df.groupby('months_since_start')['price'].median()# median price of each sale month
plt.figure(figsize=(8, 4))
plt.plot(monthly.index, monthly.values / 1000, marker='o')# median price in thousand dollars per month
plt.xticks(range(13), pd.period_range('2014-05', '2015-05', freq='M').strftime('%b %y'), rotation=45)# month names on the x-axis
plt.ylabel('Median price (thousand USD)')
plt.title('Median sale price by month')
plt.tight_layout()
plt.savefig('median_price_by_month.png', dpi=150)

# %% [markdown]
# The monthly median price shows a seasonal pattern (higher in spring and early summer, lower in winter) rather than a clear rising trend: May 2014 and May 2015 are close.

# %% [markdown]
# ### 5. Distance to downtown Seattle
# [4]https://geohack.toolforge.org/geohack.php?pagename=Seattle&params=47_36_14_N_122_19_48_W_region:US-WA_type:city(737015)
# [5]https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.haversine_distances.html
# The reference point is downtown Seattle at latitude 47.60389, longitude -122.33000. The distance is computed with the haversine formula, which gives the distance along the Earth's surface in kilometres. Earth's radius is collected from [5].
#
# $$d = 2R \arcsin\sqrt{\sin^2\left(\frac{\Delta\varphi}{2}\right) + \cos\varphi_1 \cos\varphi_2 \sin^2\left(\frac{\Delta\lambda}{2}\right)}, \qquad R = 6371 \text{ km}$$

# %%
DOWNTOWN_LAT, DOWNTOWN_LON = 47.60389, -122.33000# downtown Seattle, reference point
EARTH_RADIUS_KM = 6371.0# mean Earth radius

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])# trigonometric functions need radians
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2# haversine of the central angle
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))# arc length on the sphere in km

df['dist_downtown_km'] = haversine_km(df['lat'], df['long'], DOWNTOWN_LAT, DOWNTOWN_LON)# distance of every house to downtown
print(df['dist_downtown_km'].describe().round(2))

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sc = axes[0].scatter(df['long'], df['lat'], c=df['dist_downtown_km'], s=2, cmap='viridis')# each house coloured by its distance
axes[0].scatter(DOWNTOWN_LON, DOWNTOWN_LAT, c='red', marker='*', s=200, label='Downtown Seattle')# reference point
axes[0].set_xlabel('Longitude')
axes[0].set_ylabel('Latitude')
axes[0].set_title('Distance to downtown (km)')
axes[0].legend()
fig.colorbar(sc, ax=axes[0])# colour scale
axes[1].scatter(df['dist_downtown_km'], np.log(df['price']), s=2, alpha=0.3)# log price against distance
axes[1].set_xlabel('Distance to downtown (km)')
axes[1].set_ylabel('log(price)')
axes[1].set_title('log(price) vs distance to downtown')
plt.tight_layout()
plt.savefig('distance_to_downtown.png', dpi=150)

# %% [markdown]
# The colours grow evenly outward from the star, which confirms the reference point and the formula. Distance captures only part of the location effect; the rest is left to zipcode (one-hot in the pipeline) and to lat/long, which are kept for now. Whether lat/long help is decided in the modelling notebooks.

# %% [markdown]
# ### 6. Leakage check
# No feature may be computed from price. The only price-based column that will be saved is log_price, which is the **target**, not an input.

# %%
new_features = ['house_age', 'house_age_sq', 'is_renovated', 'has_basement',
                'month_sin', 'month_cos', 'months_since_start', 'dist_downtown_km']# all features added in this notebook
source_columns = {'house_age': 'date, yr_built', 'house_age_sq': 'date, yr_built',
                  'is_renovated': 'yr_renovated', 'has_basement': 'sqft_basement',
                  'month_sin': 'date', 'month_cos': 'date', 'months_since_start': 'date',
                  'dist_downtown_km': 'lat, long'}# which raw columns each feature comes from
assert all('price' not in source_columns[f] for f in new_features)# stops the notebook if any feature uses the target
assert 'price_per_sqft' not in df.columns# price per square foot must not exist
print("No engineered feature uses price.")# printed only if both checks pass

# %% [markdown]
# ---
# ## Part 3: One Function for All Features
# ---
# The steps above are collected in one function. The modelling notebooks and the live demo can call it on raw rows (including a single new house typed in the demo), so the features are always computed in exactly the same way. The cell after it checks that the function gives the same result as the step-by-step cells.

# %%
def add_features(data):
    out = data.copy()# work on a copy so the input is not changed
    out['date'] = pd.to_datetime(out['date'])# make sure date is a datetime
    out['sale_year'] = out['date'].dt.year# sale year
    out['sale_month'] = out['date'].dt.month# sale month
    out['house_age'] = (out['sale_year'] - out['yr_built']).clip(lower=0)# age at sale, pre-sale houses set to 0
    out['house_age_sq'] = out['house_age'] ** 2# squared age for the U shape
    out['is_renovated'] = ((out['yr_renovated'] > 0) & (out['yr_renovated'] <= out['sale_year'])).astype(int)# renovated before or in the sale year
    out['has_basement'] = (out['sqft_basement'] > 0).astype(int)# basement flag
    out['month_sin'] = np.sin(2 * np.pi * out['sale_month'] / 12)# cyclic month, sine part
    out['month_cos'] = np.cos(2 * np.pi * out['sale_month'] / 12)# cyclic month, cosine part
    out['months_since_start'] = (out['sale_year'] - START_YEAR) * 12 + (out['sale_month'] - START_MONTH)# months since May 2014
    out['dist_downtown_km'] = haversine_km(out['lat'], out['long'], DOWNTOWN_LAT, DOWNTOWN_LON)# distance to downtown
    return out# data with the new columns

check_df = add_features(pd.read_csv('kc_house_clean.csv'))# run the function on a fresh copy of the cleaned file
pd.testing.assert_frame_equal(check_df[new_features], df[new_features])# stops the notebook if the two results differ
print("add_features() reproduces the step-by-step features.")# printed only if the check passes

# %% [markdown]
# The extra condition yr_renovated <= sale_year inside the function does nothing on the cleaned data (the cleaning notebook already fixed those 6 rows), but it protects the demo, where a user could enter a renovation year after the sale date.

# %% [markdown]
# ---
# ## Part 4: Final Dataset
# ---
# ### 1. Target and dropped columns
# - log_price is added as the target (the log transform was justified in the cleaning notebook). price is kept so that predictions can be converted back to dollars for MAE and RMSE.
# - Dropped: id (only an identifier),yr_built (replaced by house_age; with only two sale years they carry the same information) and sale_year (contained in months_since_start).
# - sale_month is kept only for plots; the models use month_sin and month_cos.

# %%
df['log_price'] = np.log(df['price'])# target of the models
drop_cols = ['id','yr_built', 'sale_year']# columns replaced by engineered features
df_fe = df.drop(columns=drop_cols)# final feature table
print(df_fe.shape)# rows x columns of the final table
print(list(df_fe.columns))# final column list

# %% [markdown]
# ### 2. Final checks

# %%
assert df_fe.isnull().sum().sum() == 0# no missing values
assert (df_fe['house_age'] >= 0).all()# no negative ages
assert df_fe['is_renovated'].isin([0, 1]).all() and df_fe['has_basement'].isin([0, 1]).all()# flags are binary
assert df_fe['month_sin'].between(-1, 1).all() and df_fe['month_cos'].between(-1, 1).all()# cyclic values stay in [-1, 1]
assert df_fe['months_since_start'].between(0, 12).all()# May 2014 to May 2015
assert df_fe['dist_downtown_km'].between(0, 150).all()# every house is inside King County
assert not set(drop_cols) & set(df_fe.columns)# the dropped columns are really gone
print("All final checks passed.")# printed only if every check passes

# %% [markdown]
# ### 3. Correlation of the new features with log price
# Pearson correlation only measures straight-line relations, so it understates `house_age` (U-shaped) and the month columns (seasonal). It is a quick first look, not a feature selection.

# %%
corr_new = df_fe[new_features].corrwith(df_fe['log_price']).sort_values()# correlation of each new feature with the target
print(corr_new.round(3).to_string())
plt.figure(figsize=(7, 4))
corr_new.plot(kind='barh', color=['tomato' if v < 0 else 'steelblue' for v in corr_new])# negative red, positive blue
plt.axvline(0, color='black', linewidth=0.8)# zero line
plt.xlabel('Pearson correlation with log(price)')
plt.title('Engineered features vs log(price)')
plt.tight_layout()
plt.savefig('engineered_features_corr.png', dpi=150)

# %% [markdown]
# ### 4. Saving the feature dataset

# %%
df_fe.to_csv('kc_house_features.csv', index=False)# save the final table for the modelling notebooks
print("Saved kc_house_features.csv:", df_fe.shape)# confirm the size of the saved table

# %% [markdown]
# ### Summary
# | Step | Result |
# |---|---|
# | Rows | 21,420 (no rows removed in this notebook) |
# | New features | `house_age`, `house_age_sq`, `is_renovated`, `has_basement`, `month_sin`, `month_cos`, `months_since_start`, `dist_downtown_km` |
# | Target | `log_price` (`price` kept for dollar metrics) |
# | Dropped | `id`, `yr_built`, `sale_year` |
# | Left for the pipeline | scaling, one-hot encoding of `zipcode`, PCA on the area columns (fitted on training folds only) |

# %%
# Show all figures at once at the end, so the script runs without stopping at each plot
plt.show()
