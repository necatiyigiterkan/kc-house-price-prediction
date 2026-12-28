# Feature engineering for the demo.
# haversine_km() and add_features() are copied unchanged from Course_Project_feature_eng.py,
# so the demo computes the features in exactly the same way as the project.
import numpy as np
import pandas as pd

START_YEAR, START_MONTH = 2014, 5# first month of the dataset (May 2014)
DOWNTOWN_LAT, DOWNTOWN_LON = 47.60389, -122.33000# downtown reference point
EARTH_RADIUS_KM = 6371.0# mean Earth radius

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])# trigonometric functions need radians
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2# haversine of the central angle
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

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
    return out
