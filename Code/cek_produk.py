import os
import pandas as pd

folder_skrip = os.path.dirname(os.path.abspath(__file__))
file_target = os.path.join(folder_skrip, 'Data_Skripsi.xlsx')

print(f"Membaca file mentah: {file_target} ...")
df = pd.read_excel(file_target)

print("\n" + "="*50)
print("DAFTAR KOLOM DI DATA_SKRIPSI.XLSX:")
print("="*50)
for col in df.columns:
    print(f"- {col}")

print("\n" + "="*50)
print("CEK ISI KOLOM VARIAN / PRODUK / SKU:")
print("="*50)

# Cek kolom yang mengandung nama, produk, variasi, atau sku
kata_kunci = ['variasi', 'sku', 'produk', 'nama', 'barang']
kolom_produk = [c for c in df.columns if any(k in str(c).lower() for k in kata_kunci)]

if kolom_produk:
    for c in kolom_produk:
        print(f"\n--- Isi Kolom: '{c}' ---")
        print(df[c].value_counts().head(10))
else:
    print("Kolom varian tidak terdeteksi otomatis. Silakan cek daftar kolom di atas.")