# Converted from the notebook of the same name (.ipynb). Code cells are the same, except: last-line table outputs are wrapped in print(), and all plt.show() calls are replaced by one plt.show() at the end. Markdown cells are kept as comments.

# %%
import numpy as np
import pandas as pd
pd.set_option('display.width', None)# use the full terminal width when printing tables
pd.set_option('display.max_columns', None)# print all columns, no '...' in the middle
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os; print(os.getcwd())

os.chdir(os.path.dirname(os.path.abspath(__file__)))# run from the script's own folder, so csv files are found by name
# %%

df = pd.read_csv('kc_house_data.csv')

# %% [markdown]
# [1] https://geodacenter.github.io/data-and-lab//KingCounty-HouseSales2015/

# %% [markdown]
# For column definitons, the [1] website was used.

# %% [markdown]
# ---
# ## Part 1: Data Exploration 
# ---

# %%
print(df.head(10))

# %%
print("DataFrame Info:")
print(df.info())
print("\nBasic Statistics:")
print(df.describe())

# %%
print("Missing values count:")
kayiplar = df.isnull().sum()
print(kayiplar)

# %%
print((df['bathrooms'] == 0).sum())
print((df['bedrooms'] == 0).sum())

# %%
df_idsiz = df.drop(columns = ['id'])
print(f"Number of duplicate rows: {df_idsiz.duplicated().sum()}")
print("\nDuplicate rows:")

# %% [markdown]
# When looking to the data excluding id, It has been seen that there is no repeating data with all same features except different id. So, there is no duplicates in the dataset.

# %%
print(df['id'].nunique())               
print(df['id'].duplicated().sum())      
print(df[df['id'].duplicated(keep=False)].sort_values(['id', 'date']))  

# %% [markdown]
# 177 sales are duplicate not considering the date and price. This data indicates that some of the houses was sold more than one time in the dataset period. These duplicate sales need to be handled, because; the same house can be in train and test data at the same time and could cause overfitting.

# %%
corr_num_cols = df.drop(columns=['date']).corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_num_cols, annot=True, cmap='coolwarm', fmt = ".2f",center=0, vmin=-1,vmax = 1,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Heatmap for Numeric Colons', fontsize=14, fontweight='bold')
plt.tight_layout()

# %%
def pearson_skewness(s):
    """Pearson's second (median) skewness coefficient: 3 * (mean - median) / std.
    The sign is kept: positive = right-skewed, negative = left-skewed."""
    return 3 * (s.mean() - s.median()) / s.std() #[2]

esik = 0.3 
price = df["price"]
log_price = np.log(price)

sonuclar = pd.DataFrame({
    "Pearson (median) skewness": [pearson_skewness(price), pearson_skewness(log_price)],
    "Pandas Skewness": [price.skew(), log_price.skew()],
}, index=["price", "log(price)"]).round(3)
sonuclar["Skewed? (|Pearson| > 0.3)"] = sonuclar["Pearson (median) skewness"].abs() > esik
print(sonuclar.to_string())

# Side-by-side histograms
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(price, bins=60, color="steelblue")
axes[0].set_title(f"price(Pearson skewness = {pearson_skewness(price):.2f})")
axes[0].set_xlabel("Price (USD)")
axes[0].set_ylabel("Number of houses")
axes[1].hist(log_price, bins=60, color="orange")
axes[1].set_title(f"log(price)(Pearson skewness = {pearson_skewness(log_price):.2f})")
axes[1].set_xlabel("log(Price)")
plt.tight_layout()
plt.savefig("price_vs_log_price_hist.png", dpi=150)

# %% [markdown]
# [2] Statistics for Machine Learning with Mathematica® Applications Mohamed M. Hammad syf.176

# %% [markdown]
# The sale price is strongly right-skewed. Pearson's median skewness coefficient, 3 × (mean − median) / std, is 0.74 for raw price and drops to 0.18 after a log transform, below the 0.3 threshold. The moment-based skewness (pandas .skew()) shows the same change, from 4.02 to 0.43.Therefore, model will use log(price) instead of price.

# %% [markdown]
# The skewness itself is not the problem; its effect on the models is:
#
# 1. **Expensive houses dominate the loss:** MSE squares the errors. A 10% error on a 5,000,000 house is 500,000, while the same 10% error on a 300,000 house is 30,000. After squaring, the first weighs about 280 times more, so the model fits a few luxury homes at the expense of the majority.
# 2. **Price behaves multiplicatively:** An extra bathroom raises the price of a cheap and an expensive house by roughly the same percentage, not the same dollar amount. The log turns this multiplicative relation into an additive one, which matches the assumption of linear regression.
# 3. **Error variance becomes stable:** On the raw scale, errors grow with price; on the log scale they stay roughly constant, as linear regression assumes.
# 4. **Predictions stay positive:** Back-transforming with exp() can never give a negative price.

# %% [markdown]
# ---
# ## Part 2: Data Cleaning  
# ---

# %% [markdown]
# ### 1. 0 bedroom / bathroom house records are cleaned.

# %%
print(df[df['bathrooms'] == 0].index)
print(list(df[df['bathrooms'] == 0].index))

# %%
df = df.drop(list(df[(df['bathrooms'] == 0) | (df['bedrooms'] == 0) ].index))

# %%
print((df['bathrooms'] == 0).sum())
print((df['bedrooms'] == 0).sum())
print(df.shape)
df = df.reset_index(drop=True)  # drop=True: do not keep the old index as a new 'index' column

# %% [markdown]
# ### 2. The last of the repeat sales are kept.

# %%
print(df['id'].duplicated().sum())    
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['date']).drop_duplicates(subset = ['id'] ,keep = 'last')

# %%
print(df['id'].duplicated().sum())

# %% [markdown]
# The last sale kept since the last sale reflects market conditions and houses final conditions more than sales occured before.

# %% [markdown]
# ### 3. The outlier values are handled.
#
# Outliers are handled in three steps instead of removing them blindly:
#
# 1. **Detect:** flag suspicious rows.
# 2. **Diagnose:** check whether a flagged row is consistent with its own other columns and with similar houses.
# 3. **Decide:** fix the value if the error and the correct value are clear, drop the row if only the error is clear, keep it if it is a real house.

# %% [markdown]
# #### 3.1 Why not a blanket IQR / Z-score filter?
# The cell below counts how many rows the 1.5 × IQR rule and the |z| > 3 rule would flag in each column.

# %%
check_cols = ['price', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_lot']  # columns to test with the two rules
rows = [] # one result row per column will be collected here
for col in check_cols:
    q1, q3 = df[col].quantile([0.25, 0.75])# first and third quantiles of the column
    iqr = q3 - q1
    iqr_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    z = (df[col] - df[col].mean()) / df[col].std()                         
    z_out = (z.abs() > 3).sum()# rows more than 3 std away from the mean
    rows.append({'column': col, 'Q1': q1, 'Q3': q3,
                 'upper IQR fence': q3 + 1.5 * iqr,
                 'IQR outliers': iqr_out, 'Z-score outliers': z_out})# store the result for this column
print(pd.DataFrame(rows).to_string(index=False))# show all results as one table

# %% [markdown]
# The IQR rule would remove every house with 6 or more bedrooms (the upper fence is 5.5), more than a thousand of the most expensive houses and about 2,400 houses with large lots. These are real houses, not errors, and removing them would leave the model unable to price large or expensive homes. The Z-score rule assumes a normal distribution, but price column is strongly right-skewed. Therefore these rules are used only to describe the data, not to delete rows. The skewness of price is handled by the log transform instead.

# %% [markdown]
# #### 3.2 Detection with a physical rule: living area per bedroom
# A bedroom needs a minimum area. A house with less than 200 sqft of living area per bedroom is flagged as suspicious.

# %%
df['sqft_per_bedroom'] = df['sqft_living'] / df['bedrooms']# living area per bedroom (no division by zero: 0-bedroom rows were removed)
print(df['sqft_per_bedroom'].describe().round(1))# overall distribution of the ratio
flagged = df[df['sqft_per_bedroom'] < 200]# rows below the physical threshold
print(f"\nFlagged rows: {len(flagged)}")# how many rows were flagged
print(flagged[['id', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_per_bedroom',
         'floors', 'grade', 'sqft_living15', 'sqft_lot', 'zipcode', 'price']])# show the columns needed for the diagnosis

# %% [markdown]
# #### 3.3 Diagnosis of the flagged rows
# Each flagged house is compared with (a) houses that have the same number of bedrooms and (b) houses that have the same living area.

# %%
emsal = df.groupby('bedrooms')[['sqft_living', 'bathrooms', 'grade']].median()# typical size, bathrooms and grade for each bedroom count
emsal['count'] = df['bedrooms'].value_counts().sort_index()# number of houses in each bedroom group
print("Median values by number of bedrooms:")
print(emsal.to_string())

# %%
similar_size = df[df['sqft_living'].between(1500, 1750)]# houses with about the same living area as the 33-bedroom house (1,620 sqft)
print("Bedroom counts of houses with 1,500-1,750 sqft living area:")
print(similar_size['bedrooms'].value_counts().sort_index())# which bedroom counts are typical for this size

raw_ids = pd.read_csv('kc_house_data.csv', usecols=['id'])['id']# re-read only the id column of the raw file
print("\nSales of the 33-bedroom house in the raw data:",
      (raw_ids == 2402100895).sum())# was this house sold more than once? (a second sale could show the true value)

# %% [markdown]
# **33-bedroom house (id 2402100895):** 1,620 sqft gives only about 49 sqft per bedroom, which is physically impossible. Every other column describes an ordinary 3-bedroom house: 2 bathrooms, grade 7. The median living area of 3-bedroom houses is 1,680 sqft, and most houses of 1,500–1,750 sqft have 3 bedrooms. The house was sold only once, so there is no second record to compare with. **Decision: corrected to 3 bedrooms.**
#
# **3-bedroom house with 490 sqft (id 1437500015):** about 163 sqft per bedroom is very small, but all of its columns are consistently low: 0.75 bathrooms, grade 5 and a price of 150,000. This looks like a small cabin rather than an error. **Decision: kept.**

# %%
df.loc[df['id'] == 2402100895, 'bedrooms'] = 3# fix the typing error: 33 -> 3
df['sqft_per_bedroom'] = df['sqft_living'] / df['bedrooms']# recompute the ratio after the fix
print("Max bedrooms after the fix:", df['bedrooms'].max())

# %% [markdown]
# #### 3.4 Houses with 9 or more bedrooms
# After the fix, the largest bedroom counts are 9, 10 and 11. They are checked with the same ratio.

# %%
many_rooms = df[df['bedrooms'] >= 9]# houses with 9 or more bedrooms
print(many_rooms[['id', 'bedrooms', 'bathrooms', 'sqft_living', 'sqft_per_bedroom',
            'floors', 'grade', 'price']].sort_values('bedrooms'))# show them sorted by bedroom count

# %% [markdown]
# All of them have at least about 270 sqft per bedroom, 2 or more bathrooms and living areas of 2,800 sqft or more, so all of their columns are large together. This is consistent with real large houses. **Decision: kept.**

# %%
df = df.drop(columns=['sqft_per_bedroom'])# the ratio was only a diagnostic tool, so it is removed from the data.

# %% [markdown]
# ### 4. Consistency between columns is checked.

# %%
sale_year = df['date'].dt.year# year of each sale (date was converted to datetime in step 2)
# dt works like str

built_after_sale = df['yr_built'] > sale_year# house built after it was sold
print("Built after the sale year:", built_after_sale.sum())
renov_before_built = (df['yr_renovated'] > 0) & (df['yr_renovated'] < df['yr_built'])# renovated before it was built (impossible)
print("Renovated before it was built:", renov_before_built.sum())
renov_after_sale = df['yr_renovated'] > sale_year# renovation happened after the sale
print("Renovated after the sale year:", renov_after_sale.sum())
print(df.loc[renov_after_sale, ['id', 'date', 'yr_built', 'yr_renovated']])# show the rows renovated after the sale

# %% [markdown]
# - **Built after the sale year:** these houses were sold before construction was finished (pre-sale of new buildings). This is a real situation, so the rows are kept. When house age is computed later, negative values should be set to 0.
# - **Renovated before built:** none.
# - **Renovated after the sale year:** the renovation happened after the sale, so it could not affect the sale price. Using it would give the model information from the future. For these rows `yr_renovated` is set to 0 (not renovated at the time of sale).

# %%
df.loc[renov_after_sale, 'yr_renovated'] = 0# the renovation did not exist at the time of sale
print("Renovated after the sale year (after fix):",
      (df['yr_renovated'] > df['date'].dt.year).sum())# should now be 0

# %%
bigger_than_lot = df['sqft_living'] > df['sqft_lot']# living area larger than the land area
print("Living area > lot area:", bigger_than_lot.sum())
print("\nFloors of these houses:")
print(df.loc[bigger_than_lot, 'floors'].value_counts().sort_index())# are they multi-floor buildings?

# %% [markdown]
# A living area larger than the lot is possible for multi-storey houses and townhouses, since living area is summed over all floors. Almost all of these houses (777 of 788) have 2 or more floors, so the rows are kept.

# %% [markdown]
# ### 5. Redundant columns are removed.

# %%
same = (df['sqft_above'] + df['sqft_basement'] == df['sqft_living']).mean() * 100# share of rows where above + basement = living
print(f"sqft_living = sqft_above + sqft_basement in {same:.1f}% of rows")

# %% [markdown]
# sqft_living is exactly the sum of sqft_above and sqft_basement. Keeping all three makes the columns perfectly collinear, which makes linear regression coefficients unstable and meaningless. sqft_above is dropped because its information is fully contained in the other two columns. sqft_basement is kept because it carries the basement information. 

# %%
df = df.drop(columns=['sqft_above'])# remove the redundant column
df = df.reset_index(drop=True)# renumber rows 0..n-1 after the sorting and dropping above
print(df.shape)

# %% [markdown]
# ### 6. Saving Cleaned Dataset

# %%
df.to_csv('kc_house_clean.csv', index=False)# save the cleaned data for the modelling notebooks

# %%
# Show all figures at once at the end, so the script runs without stopping at each plot
plt.show()
