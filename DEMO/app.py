# Live demo of the final model. Start it with: streamlit run app.py
# (run save_model.py once before)
import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from demo_features import DOWNTOWN_LAT, DOWNTOWN_LON, add_features, haversine_km

os.chdir(os.path.dirname(os.path.abspath(__file__)))# work in the folder of this file

GRAY, BLUE, ORANGE = '#8a8a8a', '#257de0', '#f47230'# real price, prediction, what-if prediction
NEW_FEATURES = ['house_age', 'house_age_sq', 'is_renovated', 'has_basement',
                'month_sin', 'month_cos', 'months_since_start', 'dist_downtown_km']
LOCATION_COLS = ['lat', 'long', 'sqft_living15', 'sqft_lot15', 'waterfront', 'view']# columns that depend on where the house stands

# ---------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------
@st.cache_resource# load the files only once, not after every click
def load_files():
    model = joblib.load('linreg_model.joblib')
    samples = pd.read_csv('sample_houses.csv')
    train = pd.read_csv('train_houses.csv')
    zip_table = train.groupby('zipcode')[LOCATION_COLS].median()# typical location values of each zip code
    zip_table['km'] = haversine_km(zip_table['lat'], zip_table['long'], DOWNTOWN_LAT, DOWNTOWN_LON)
    return model, samples, train, zip_table.sort_values('km')

def predict_log_price(house):
    features = add_features(house)# raw columns -> engineered features
    return model.predict(features[model.feature_names_in_])[0]# log, scaling and one-hot are inside the saved pipeline

def predict_price(house):
    return np.exp(predict_log_price(house))# log price -> dollars

def usd(value):
    return f"${value:,.0f}"

def draw_bars(names, prices, colors):
    fig, ax = plt.subplots(figsize=(7, 1.9))
    bars = ax.barh(names, prices, color=colors, height=0.6)
    ax.bar_label(bars, labels=[usd(p) for p in prices], padding=5, fontsize=12)# price at the end of each bar
    ax.invert_yaxis()# first bar on top
    ax.set_xlim(0, max(prices) * 1.2)# space for the labels
    ax.xaxis.set_visible(False)# the labels already show the values
    ax.tick_params(axis='y', length=0, labelsize=12)
    ax.spines[['top', 'right', 'bottom']].set_visible(False)
    st.pyplot(fig)
    plt.close(fig)

def draw_map(old, new):
    fig, ax = plt.subplots(figsize=(8, 5))
    points = ax.scatter(train['long'], train['lat'], c=train['price'], s=2, cmap='Blues', vmin=0, vmax=1_000_000)# training houses
    fig.colorbar(points, ax=ax, extend='max', format=lambda v, _: f"{v / 1000:.0f}k", label='Fiyat (USD)')
    ax.scatter(old['long'], old['lat'], s=130, marker='o', color=BLUE, edgecolor='black', label='Şimdiki yeri')
    ax.scatter(new['long'], new['lat'], s=130, marker='s', color=ORANGE, edgecolor='black', label='Yeni yeri')
    ax.set_aspect(1 / np.cos(np.radians(DOWNTOWN_LAT)))# 1 degree of longitude is shorter than 1 degree of latitude
    ax.set_xlabel('Boylam (long)')
    ax.set_ylabel('Enlem (lat)')
    ax.legend(loc='upper right')
    st.pyplot(fig)
    plt.close(fig)

def show_change(old_price, new_price):
    st.metric('Yeni tahmin', usd(new_price), f"{(new_price / old_price - 1) * 100:+.1f}%", delta_color='off')# change compared with the first prediction
    draw_bars(['İlk tahmin', 'Yeni tahmin'], [old_price, new_price], [BLUE, ORANGE])

# ---------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------
st.set_page_config(page_title='Ev Fiyatı Tahmini', layout='wide')
model, samples, train, zip_table = load_files()

st.title('King County Ev Fiyatı Tahmini')
st.write('Final model: Linear Regression. Örnek evler test setinden, yani model eğitimde bu evleri görmedi.')

# --- 1. Input ---
st.header('1. Girdi: evin ham bilgileri')
label = st.selectbox('Örnek ev seç', samples['label'])
row = samples[samples['label'] == label]# selected house, one-row table
actual_price = row['price'].iloc[0]# real price, only used for the comparison
house = row.drop(columns=['label', 'price'])# the model never gets the price
st.dataframe(house[['bedrooms', 'bathrooms', 'floors', 'sqft_living', 'sqft_lot', 'sqft_basement', 'grade', 'condition', 'view']], hide_index=True)
st.dataframe(house[['date', 'yr_built', 'yr_renovated', 'waterfront', 'zipcode', 'lat', 'long', 'sqft_living15', 'sqft_lot15']], hide_index=True)

# --- 2. Processing ---
st.header('2. İşleme: hesaplanan yeni feature\'lar')
features = add_features(house)
st.dataframe(features[NEW_FEATURES].round(3), hide_index=True)
n_columns = model['prep'].transform(features[model.feature_names_in_]).shape[1]# columns after log, scaling and one-hot
st.write(f'Log dönüşümü, scaling ve one-hot encoding kayıtlı pipeline\'ın içinde yapılıyor. Sonuçta modele {n_columns} sütun giriyor.')

# --- 3. Output ---
st.header('3. Çıktı: tahmin ve gerçek fiyat')
log_price = predict_log_price(house)
price = np.exp(log_price)
error = (price - actual_price) / actual_price * 100# > 0: predicted too high
left, right = st.columns([1, 2])
with left:
    st.metric('Yüzde hata', f"%{abs(error):.1f} {'yüksek' if error > 0 else 'düşük'}")
    st.write(f'Modelin çıktısı log fiyat: {log_price:.3f}')
    st.write(f'exp({log_price:.3f}) ile dolara çevriliyor.')
with right:
    draw_bars(['Gerçek fiyat', 'Tahmin'], [actual_price, price], [GRAY, BLUE])

# --- 4. What-if ---
st.header('4. Ya farklı olsaydı?')
st.write('Buradaki evler varsayımsal, gerçek fiyatları yok. Yeni tahmin, modelin ilk tahminiyle karşılaştırılıyor.')
tab_change, tab_move = st.tabs(['Özelliği değiştir', 'Evi taşı'])

with tab_change:
    left, right = st.columns([1, 2])
    with left:
        above_min = (train['sqft_living'] - train['sqft_basement']).min()# smallest above-ground area in the training set
        low = int(house['sqft_basement'].iloc[0] + above_min)# the house cannot be smaller than its basement
        high = int(round(train['sqft_living'].quantile(0.99), -1))# 99 % of the training houses are below this value
        sqft = st.slider('Yaşam alanı (sqft_living)', low, high, int(house['sqft_living'].iloc[0]), step=10, key=f'sqft {label}')
        grade = st.slider('Yapı kalitesi (grade)', int(train['grade'].min()), int(train['grade'].max()), int(house['grade'].iloc[0]), key=f'grade {label}')
    changed = house.assign(sqft_living=sqft, grade=grade)# same house, only these two values are new
    with right:
        show_change(price, predict_price(changed))

with tab_move:
    left, right = st.columns([1, 1])
    with left:
        other_zips = zip_table.drop(index=house['zipcode'].iloc[0])# every zip code except the current one
        new_zip = st.selectbox('Yeni zip kodu (merkeze uzaklığa göre sıralı)', other_zips.index, index=len(other_zips) - 1,# start with the farthest one
                               format_func=lambda z: f"{z} (merkeze {zip_table.loc[z, 'km']:.0f} km)", key=f'zip {label}')
        moved = house.assign(zipcode=new_zip, **zip_table.loc[new_zip, LOCATION_COLS])# same house, typical location values of the new zip code
        show_change(price, predict_price(moved))
    with right:
        draw_map(house, moved)
    st.write('Konuma bağlı sütunlar birlikte değişiyor. Yeni değerler, seçilen zip kodundaki evlerin medyanı:')
    comparison = pd.concat([add_features(house), add_features(moved)])[['zipcode', 'dist_downtown_km'] + LOCATION_COLS].round(3)
    comparison.insert(0, 'ev', ['şimdiki', 'yeni'])
    st.dataframe(comparison, hide_index=True)
