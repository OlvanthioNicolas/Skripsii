import os
import pandas as pd

# 1. Kunci direktori file
try:
    folder_skrip = os.path.dirname(os.path.abspath(__file__))
except NameError:
    folder_skrip = os.getcwd()

file_input = os.path.join(folder_skrip, 'Data_Skripsi.xlsx')

print("Membaca file Data_Skripsi.xlsx...")
df = pd.read_excel(file_input)

# 2. Standarisasi Tanggal Transaksi
df['Tanggal'] = pd.to_datetime(df['Waktu Pembayaran Dilakukan']).dt.date
df['Tanggal'] = pd.to_datetime(df['Tanggal'])

# Pastikan kolom Jumlah berupa angka
df['Jumlah'] = pd.to_numeric(df['Jumlah'], errors='coerce').fillna(0).astype(int)

# 3. Klasifikasi SKU Komprehensif (Mengecek SKU Induk, Ref SKU, dan Nama Produk)
def klasifikasi_sku(row):
    teks = f"{str(row.get('SKU Induk', ''))} {str(row.get('Nomor Referensi SKU', ''))} {str(row.get('Nama Produk', ''))}".lower()
    
    if 'dab30' in teks or 'dabomatic' in teks:
        return 'Maxim_Dabomatic_30ml'
    elif 'fc30' in teks or 'facial' in teks or '20% 35ml' in teks:
        return 'Maxim_Facial_35ml'
    elif 'stv30' in teks:
        return 'Maxim_Sensitive_30ml'
    elif 'stv20' in teks or 'sensitive' in teks:
        return 'Maxim_Sensitive_20ml'
    elif 'ro30' in teks or '15% 30ml' in teks or 'isi 30ml' in teks:
        return 'Maxim_RollOn_30ml'
    elif 'ro20' in teks or '15% 20ml' in teks or 'isi 20ml' in teks:
        return 'Maxim_RollOn_20ml'
    elif 'wp10%' in teks or 'sachet' in teks or 'wipes' in teks:
        return 'Maxim_Wipes_10pct'
    else:
        return 'Maxim_Lainnya'

df['SKU_Bersih'] = df.apply(klasifikasi_sku, axis=1)

# 4. Agregasi Penjualan Harian per SKU
total_unit_mentah = df['Jumlah'].sum()
agregasi = df.groupby(['Tanggal', 'SKU_Bersih'])['Jumlah'].sum().reset_index()

# 5. Zero-Sales Imputation (Kisi Lengkap Kalender 367 Hari x Seluruh SKU)
tanggal_awal = df['Tanggal'].min()
tanggal_akhir = df['Tanggal'].max()
rentang_tanggal = pd.date_range(start=tanggal_awal, end=tanggal_akhir, freq='D')
daftar_sku = sorted(df['SKU_Bersih'].unique())

grid_lengkap = pd.MultiIndex.from_product(
    [rentang_tanggal, daftar_sku],
    names=['Tanggal', 'SKU_Bersih']
).to_frame().reset_index(drop=True)

df_final = pd.merge(grid_lengkap, agregasi, on=['Tanggal', 'SKU_Bersih'], how='left')
df_final['Jumlah'] = df_final['Jumlah'].fillna(0).astype(int)

# 6. Tampilkan Ringkasan Evaluasi Data
print("\n" + "="*65)
print(f"RENTANG DATA : {tanggal_awal.strftime('%d-%m-%Y')} s/d {tanggal_akhir.strftime('%d-%m-%Y')} ({len(rentang_tanggal)} Hari)")
print("="*65)

ringkasan = df_final.groupby('SKU_Bersih')['Jumlah'].agg(['sum', 'mean', 'max']).reset_index()
ringkasan.columns = ['Varian Produk', 'Total Unit', 'Rata-rata/Hari', 'Penjualan Puncak']
ringkasan['Rata-rata/Hari'] = ringkasan['Rata-rata/Hari'].round(2)
print(ringkasan.to_string(index=False))

total_unit_final = df_final['Jumlah'].sum()
print("\n" + "-"*65)
print(f"Total Unit Data Mentah  : {total_unit_mentah} unit")
print(f"Total Unit Hasil Olahan : {total_unit_final} unit")

if total_unit_mentah == total_unit_final:
    print("STATUS DATA: VALID (Tidak ada 1 unit pun yang hilang atau tercecer)")
else:
    print("STATUS DATA: SELISIH (Periksa kembali baris data)")
print("-"*65)

# 7. Simpan Output Bersih
file_output = os.path.join(folder_skrip, 'dataset_harian_per_sku.xlsx')
df_final.to_excel(file_output, index=False)
print(f"\nFile berhasil disimpan: {file_output}\n")