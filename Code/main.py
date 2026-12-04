import os
import holidays
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)

print("=" * 65)
print("SISTEM PERAMALAN PENJUALAN TOKO ONLINE MAXIM ANTIPERSPIRANT")
print("=" * 65)

# 1. Load Dataset
nama_file = "Data_Skripsi.xlsx"
df = pd.read_excel(nama_file)
total_awal = len(df)
print(f"1. Memuat file '{nama_file}' (Total baris awal: {total_awal})")

# 2. Mencegah data duplikat secara otomatis
jumlah_duplikat = df.duplicated().sum()
if jumlah_duplikat > 0:
    print(f"[PERINGATAN] Ditemukan {jumlah_duplikat} baris data duplikat!")
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    print(
        f"[BERES] {jumlah_duplikat} baris duplikat berhasil dihapus secara"
        " otomatis."
    )
else:
    print("[AMAN] Tidak ada data duplikat.")

# 3. Mencegah data kosong (missing/NaN)
missing_krusial = (
    df["Waktu Pembayaran Dilakukan"].isna() | df["Jumlah"].isna()
).sum()
if missing_krusial > 0:
    print(
        f"[PERINGATAN] Ditemukan {missing_krusial} baris tanggal/jumlah yang"
        " kosong! Menghapus baris..."
    )
    df = df.dropna(subset=["Waktu Pembayaran Dilakukan", "Jumlah"]).reset_index(
        drop=True
    )

# Isi diskon yang kosong dengan angka 0
if "Total Diskon" in df.columns:
    df["Total Diskon"] = df["Total Diskon"].fillna(0)
if "Diskon Dari Penjual" in df.columns:
    df["Diskon Dari Penjual"] = df["Diskon Dari Penjual"].fillna(0)

# 4. Waktu & Standarisasi Harga
df["Waktu Pembayaran Dilakukan"] = pd.to_datetime(
    df["Waktu Pembayaran Dilakukan"]
)
df["Tanggal"] = df["Waktu Pembayaran Dilakukan"].dt.date

tgl_awal = pd.to_datetime("2024-01-01").date()
tgl_akhir = pd.to_datetime("2025-01-01").date()
df = df[
    (df["Tanggal"] >= tgl_awal) & (df["Tanggal"] <= tgl_akhir)
].reset_index(drop=True)

# Koreksi desimal pemisah ribuan
if "Harga Awal" in df.columns:
    df["Harga Awal"] = df["Harga Awal"].apply(
        lambda x: x * 1000 if 0 < x < 1000 else x
    )
if "Harga Setelah Diskon" in df.columns:
    df["Harga Setelah Diskon"] = df["Harga Setelah Diskon"].apply(
        lambda x: x * 1000 if 0 < x < 1000 else x
    )

print(f"2. Data transaksi bersih yang siap diagregasi: {len(df)} baris\n")

# 5. Agregasi Penjualan Harian
daily_demand = df.groupby("Tanggal")["Jumlah"].sum().reset_index()
daily_demand.rename(
    columns={"Jumlah": "Jumlah_Penjualan_Harian"}, inplace=True
)
daily_demand["Tanggal"] = pd.to_datetime(daily_demand["Tanggal"])
daily_demand = daily_demand.sort_values(by="Tanggal").reset_index(drop=True)
print(f"3. Hasil agregasi harian: {len(daily_demand)} hari")

# 6. Feature Engineering

# Fitur Temporal
daily_demand["tahun"] = daily_demand["Tanggal"].dt.year
daily_demand["bulan"] = daily_demand["Tanggal"].dt.month
daily_demand["hari"] = daily_demand["Tanggal"].dt.day
daily_demand["hari_dalam_minggu"] = daily_demand["Tanggal"].dt.dayofweek
daily_demand["minggu_dalam_tahun"] = (
    daily_demand["Tanggal"].dt.strftime("%W").astype(int)
)
daily_demand["kuartal"] = daily_demand["Tanggal"].dt.quarter

# Fitur Kalender & Event
daily_demand["is_weekend"] = daily_demand["hari_dalam_minggu"].apply(
    lambda x: 1 if x >= 5 else 0
)
id_holidays = holidays.Indonesia(years=[2024, 2025])
daily_demand["is_holiday"] = daily_demand["Tanggal"].apply(
    lambda x: 1 if x in id_holidays else 0
)
daily_demand["is_promo"] = daily_demand.apply(
    lambda r: 1 if (r["hari"] == r["bulan"] or r["hari"] == 25) else 0, axis=1
)

# Fitur Lag & Rolling
daily_demand["lag_1"] = daily_demand["Jumlah_Penjualan_Harian"].shift(1)
daily_demand["lag_7"] = daily_demand["Jumlah_Penjualan_Harian"].shift(7)
daily_demand["lag_30"] = daily_demand["Jumlah_Penjualan_Harian"].shift(30)
daily_demand["rolling_mean_3"] = (
    daily_demand["Jumlah_Penjualan_Harian"].shift(1).rolling(window=3).mean()
)
daily_demand["rolling_std_7"] = (
    daily_demand["Jumlah_Penjualan_Harian"].shift(1).rolling(window=7).std()
)

# Pangkas baris kosong akibat lag 30
df_clean = daily_demand.dropna().reset_index(drop=True)
df_clean.to_excel("dataset_siap_model.xlsx", index=False)
print(
    f"4. Rekayasa fitur selesai. Dataset siap model: {len(df_clean)} hari"
    " (tersimpan di 'dataset_siap_model.xlsx')\n"
)

# 7. Pembagian Data (80 Data latih : 20 Data uji)
feature_cols = [
    c
    for c in df_clean.columns
    if c not in ["Tanggal", "Jumlah_Penjualan_Harian"]
]
X = df_clean[feature_cols]
y = df_clean["Jumlah_Penjualan_Harian"]

split_idx = int(len(df_clean) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
print(
    f"5. Pembagian data deret waktu: {len(X_train)} hari Latih (Train) &"
    f" {len(X_test)} hari Uji (Test)"
)

# 8. Model Training & Prediksi

# Regresi Linear
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

# Random Forest
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# 9. Evaluasi Kinerja Model
mae_lr = mean_absolute_error(y_test, pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
mape_lr = mean_absolute_percentage_error(y_test, pred_lr) * 100

mae_rf = mean_absolute_error(y_test, pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
mape_rf = mean_absolute_percentage_error(y_test, pred_rf) * 100

print("\n" + "=" * 50)
print("HASIL EVALUASI KINERJA MODEL (DATA UJI)")
print("=" * 50)
print(f"Regresi Linear -> MAE: {mae_lr:.2f} | RMSE: {rmse_lr:.2f} | MAPE: {mape_lr:.2f}%")
print(f"Random Forest  -> MAE: {mae_rf:.2f} | RMSE: {rmse_rf:.2f} | MAPE: {mape_rf:.2f}%")
print("=" * 50)

# Simpan hasil perbandingan ke Excel
df_hasil = pd.DataFrame({
    "Tanggal": df_clean["Tanggal"].iloc[split_idx:].dt.strftime("%Y-%m-%d"),
    "Aktual": y_test.values,
    "Prediksi_Linear_Regression": np.round(pred_lr, 1),
    "Prediksi_Random_Forest": np.round(pred_rf, 1),
})
df_hasil.to_excel("hasil_evaluasi_prediksi.xlsx", index=False)
print("Hasil prediksi harian tersimpan di 'hasil_evaluasi_prediksi.xlsx'\n")

# 10. Menampilkan & Menyimpan Grafik Prediksi vs Aktual
plt.figure(figsize=(12, 6))
plt.plot(
    df_hasil["Tanggal"],
    df_hasil["Aktual"],
    label="Aktual (Penjualan Nyata)",
    color="black",
    linewidth=2,
)
plt.plot(
    df_hasil["Tanggal"],
    df_hasil["Prediksi_Linear_Regression"],
    label="Prediksi Regresi Linear",
    color="blue",
    linestyle="--",
)
plt.plot(
    df_hasil["Tanggal"],
    df_hasil["Prediksi_Random_Forest"],
    label="Prediksi Random Forest",
    color="green",
    linestyle="-.",
)
plt.title(
    "Perbandingan Penjualan Aktual vs Prediksi Model (Data Uji)", fontsize=14
)
plt.xlabel("Tanggal", fontsize=12)
plt.ylabel("Jumlah Penjualan (Unit)", fontsize=12)
plt.xticks(df_hasil["Tanggal"][::15], rotation=0)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Disimpan ke file gambar bersih (resolusi tinggi 300 dpi) buat disisipkan ke Word
plt.savefig("grafik_perbandingan_prediksi.png", dpi=300)
plt.show()
print("Grafik evaluasi berhasil disimpan sebagai 'grafik_perbandingan_prediksi.png'")