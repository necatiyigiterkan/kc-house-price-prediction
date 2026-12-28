# Run this file ONCE before the demo: python save_model.py
# Input : kc_house_clean.csv
# Output: linreg_model.joblib (trained model), sample_houses.csv (5 test houses), train_houses.csv (for the map and the zip code medians)
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from demo_features import add_features

os.chdir(os.path.dirname(os.path.abspath(__file__)))# work in the folder of this file
RANDOM_STATE = 42# same seed as in the project, so the split is the same

# ---------------------------------------------------------------------
# 1. Data and train/test split (same as Course_Project_residuals.py)
# ---------------------------------------------------------------------
AREA_COLS = ['sqft_living', 'sqft_lot', 'sqft_basement', 'sqft_living15', 'sqft_lot15']
NUM_COLS = ['bedrooms', 'bathrooms', 'floors', 'view', 'condition', 'grade',
            'house_age', 'house_age_sq', 'months_since_start', 'dist_downtown_km', 'lat', 'long']
PASS_COLS = ['waterfront', 'is_renovated', 'has_basement', 'month_sin', 'month_cos']
CAT_COLS = ['zipcode']

raw = pd.read_csv('kc_house_clean.csv')# cleaned houses, before feature engineering
X = add_features(raw)[AREA_COLS + NUM_COLS + PASS_COLS + CAT_COLS]# model inputs
y = np.log(raw['price'])# target: log price

price_bins = pd.qcut(y, q=10, labels=False)# price deciles, used only for stratification
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=price_bins)

# ---------------------------------------------------------------------
# 2. Train the final model and save it
# ---------------------------------------------------------------------
preprocessor = ColumnTransformer([
    ('area', Pipeline([('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                       ('scale', StandardScaler())]), AREA_COLS),# log(1+x), then scaling
    ('num', StandardScaler(), NUM_COLS),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS),# one column per zip code
    ('pass', 'passthrough', PASS_COLS),# flags and sin/cos are used as they are
])
model = Pipeline([('prep', preprocessor), ('reg', LinearRegression())])
model.fit(X_train, y_train)# only the training houses are used
joblib.dump(model, 'linreg_model.joblib')# preprocessing + coefficients in one file

pred_usd = np.exp(model.predict(X_test))# log price -> dollars
print(f"Test MAE: ${mean_absolute_error(np.exp(y_test), pred_usd):,.0f}")# must match the final report

# ---------------------------------------------------------------------
# 3. Choose 5 sample houses from the TEST set (never seen in training)
# ---------------------------------------------------------------------
test = raw.loc[X_test.index]# raw rows of the test houses
pct_error = (pred_usd - test['price']).abs() / test['price']# error as a share of the real price
regular = test[test['waterfront'] == 0]
waterfront = test[test['waterfront'] == 1]

def closest(houses, price):
    return (houses['price'] - price).abs().idxmin()# index of the house whose price is closest to the given price

samples = {
    'Orta fiyatlı ev': closest(regular, test['price'].median()),
    'Ucuz ev': closest(regular, test['price'].quantile(0.10)),# 10 % of the test houses are cheaper
    'Pahalı ev': closest(regular, test['price'].quantile(0.90)),# 10 % of the test houses are more expensive
    'Waterfront ev': closest(waterfront, waterfront['price'].median()),
    'En kötü tahmin edilen ev': pct_error.idxmax(),# largest percentage error in the test set
}
sample_houses = raw.loc[list(samples.values())].drop(columns='id')
sample_houses.insert(0, 'label', list(samples.keys()))# name shown in the app
sample_houses.to_csv('sample_houses.csv', index=False)
print(sample_houses[['label', 'price', 'sqft_living', 'grade', 'zipcode']].to_string(index=False))

# ---------------------------------------------------------------------
# 4. Training houses for the map, the zip code medians and the slider limits
# ---------------------------------------------------------------------
raw.loc[X_train.index].drop(columns='id').to_csv('train_houses.csv', index=False)
print("Saved: linreg_model.joblib, sample_houses.csv, train_houses.csv")
