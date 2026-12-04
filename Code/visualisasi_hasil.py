import os
import matplotlib.pyplot as plt
import pandas as pd

# 1. Kunci direktori file hasil prediksi
try:
    folder_skrip = os.path.dirname(os.path.abspath(__file__))
except NameError:
    folder_skrip = os.getcwd()

file_hasil = os.path.join(folder_skrip, 'hasil_forecasting_sku.xlsx')

print("Membaca file hasil prediksi...")
df_pred = pd.read_excel(file_hasil, sheet_name='Detail_Prediksi_Testing')
df_pred['Tanggal'] = pd.to_datetime(df_pred['Tanggal'])

# Folder penyimpanan grafik untuk Bab 4
folder_grafik = os.path.join(folder_skrip, 'grafik_skripsi')
os.makedirs(folder_grafik, exist_ok=True)

# 2. Gambar grafik perbandingan untuk 7 SKU
daftar_sku = df_pred['SKU'].unique()

print("\nMembuat grafik aktual vs prediksi...")
for sku in daftar_sku:
    sub = df_pred[df_pred['SKU'] == sku].sort_values('Tanggal')
    
    plt.figure(figsize=(12, 5))
    plt.plot(sub['Tanggal'], sub['Aktual'], label='Data Aktual (Riil)', color='black', linewidth=2, marker='o', markersize=3)
    plt.plot(sub['Tanggal'], sub['Prediksi_LR'], label='Prediksi Regresi Linear', color='#1f77b4', linestyle='--', linewidth=1.8)
    plt.plot(sub['Tanggal'], sub['Prediksi_RF'], label='Prediksi Random Forest', color='#2ca02c', linestyle=':', linewidth=2)
    
    nama_produk = sku.replace('_', ' ')
    plt.title(f'Grafik Peramalan Penjualan: {nama_produk}', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Tanggal Pengujian (Data Testing 20%)', fontsize=10)
    plt.ylabel('Unit Terjual', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='upper right', frameon=True)
    plt.tight_layout()
    
    output_gambar = os.path.join(folder_grafik, f'grafik_{sku}.png')
    plt.savefig(output_gambar, dpi=300)
    plt.close()
    print(f"- Grafik tersimpan: {output_gambar}")

print("\n" + "="*60)
print(f"SELESAI! 7 file gambar sudah siap di folder: grafik_skripsi")
print("="*60)