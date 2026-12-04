import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Baca Dataset Hasil Agregasi
folder_skrip = os.path.dirname(os.path.abspath(__file__))
file_input = os.path.join(folder_skrip, 'dataset_harian_per_sku.xlsx')

print(f"Membaca dataset: {file_input} ...")
df = pd.read_excel(file_input)
df['Tanggal'] = pd.to_datetime(df['Tanggal'])

# Daftar 7 SKU Utama Produk Botol & Sachet Maxim
daftar_sku = [
    'Maxim_Dabomatic_30ml',
    'Maxim_RollOn_20ml',
    'Maxim_Facial_35ml',
    'Maxim_RollOn_30ml',
    'Maxim_Sensitive_20ml',
    'Maxim_Sensitive_30ml',
    'Maxim_Wipes_10pct'
]

hasil_evaluasi = []
daftar_prediksi = []

print("\n" + "="*75)
print("MEMULAI PROSES FORECASTING (TRAIN 80% : TEST 20%)")
print("="*75)

for sku in daftar_sku:
    data_sku = df[df['SKU_Bersih'] == sku].sort_values('Tanggal').copy().reset_index(drop=True)
    
    # 2. Feature Engineering
    # A. Fitur Kalender & Tren
    data_sku['bulan'] = data_sku['Tanggal'].dt.month
    data_sku['hari'] = data_sku['Tanggal'].dt.day
    data_sku['hari_dalam_minggu'] = data_sku['Tanggal'].dt.dayofweek
    data_sku['is_weekend'] = (data_sku['hari_dalam_minggu'] >= 5).astype(int)
    
    # B. Fitur Promo Shopee (Tanggal Kembar & Gajian / Payday)
    data_sku['is_promo'] = ((data_sku['bulan'] == data_sku['hari']) | (data_sku['hari'].between(25, 28))).astype(int)
    
    # C. Fitur Lag & Moving Average (Mencegah Data Leakage menggunakan shift)
    data_sku['lag_1'] = data_sku['Jumlah'].shift(1)
    data_sku['lag_7'] = data_sku['Jumlah'].shift(7)
    data_sku['rolling_mean_7'] = data_sku['Jumlah'].shift(1).rolling(window=7).mean()
    
    # Hapus 7 baris pertama yang bernilai NaN akibat pembentukan lag 7
    data_sku = data_sku.dropna().reset_index(drop=True)
    
    fitur = ['bulan', 'hari', 'hari_dalam_minggu', 'is_weekend', 'is_promo', 'lag_1', 'lag_7', 'rolling_mean_7']
    target = 'Jumlah'
    
    # 3. Train-Test Split Kronologis 80:20 (Berdasarkan Waktu)
    titik_pisah = int(len(data_sku) * 0.8)
    data_train = data_sku.iloc[:titik_pisah]
    data_test = data_sku.iloc[titik_pisah:]
    
    X_train, y_train = data_train[fitur], data_train[target]
    X_test, y_test = data_test[fitur], data_test[target]
    
    # 4. Pelatihan Model 1: Regresi Linear
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    pred_lr = np.maximum(0, lr.predict(X_test))  # Penjualan tidak boleh bernilai negatif
    
    # 5. Pelatihan Model 2: Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = np.maximum(0, rf.predict(X_test))
    
    # 6. Perhitungan Metrik Evaluasi (MAE, RMSE, MAPE)
    def hitung_mape(aktual, prediksi):
        mask = aktual > 0
        if np.sum(mask) == 0:
            return 0.0
        return np.mean(np.abs((aktual[mask] - prediksi[mask]) / aktual[mask])) * 100

    mae_lr = mean_absolute_error(y_test, pred_lr)
    rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
    mape_lr = hitung_mape(y_test.values, pred_lr)
    
    mae_rf = mean_absolute_error(y_test, pred_rf)
    rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
    mape_rf = hitung_mape(y_test.values, pred_rf)
    
    hasil_evaluasi.append({
        'SKU': sku,
        'Model': 'Regresi Linear',
        'MAE': round(mae_lr, 2),
        'RMSE': round(rmse_lr, 2),
        'MAPE (%)': round(mape_lr, 2)
    })
    
    hasil_evaluasi.append({
        'SKU': sku,
        'Model': 'Random Forest',
        'MAE': round(mae_rf, 2),
        'RMSE': round(rmse_rf, 2),
        'MAPE (%)': round(mape_rf, 2)
    })
    
    # Simpan rincian data aktual vs prediksi untuk grafik/tabel skripsi
    df_pred_temp = pd.DataFrame({
        'Tanggal': data_test['Tanggal'].values,
        'SKU': sku,
        'Aktual': y_test.values,
        'Prediksi_LR': np.round(pred_lr, 2),
        'Prediksi_RF': np.round(pred_rf, 2)
    })
    daftar_prediksi.append(df_pred_temp)

# 7. Tampilkan Hasil Perbandingan ke Terminal
df_eval = pd.DataFrame(hasil_evaluasi)
print("\nHASIL EVALUASI PERBANDINGAN MODEL (DATA TESTING 20%):")
print(df_eval.to_string(index=False))

# 8. Simpan Seluruh Output ke File Excel
file_output = os.path.join(folder_skrip, 'hasil_forecasting_sku.xlsx')
with pd.ExcelWriter(file_output, engine='openpyxl') as writer:
    df_eval.to_excel(writer, sheet_name='Perbandingan_Performa', index=False)
    pd.concat(daftar_prediksi, ignore_index=True).to_excel(writer, sheet_name='Detail_Prediksi_Testing', index=False)

print("\n" + "="*75)
print(f"Hasil lengkap dan rincian prediksi berhasil disimpan ke:")
print(f"{file_output}")
print("="*75)