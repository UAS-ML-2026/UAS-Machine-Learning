# UAS-Machine-Learning
# Code — UAS Machine Learning (Echa & Zazi)

Repositori kode untuk 3 tugas UAS Machine Learning:
1. `task1_fraud/` — Deteksi Fraud Pembayaran (Klasifikasi)
2. `task2_retail/` — Prediksi Penjualan Ritel Desember (Forecasting/Regresi)
3. `task3_segmentation/` — Segmentasi 500.000 Pelanggan (Clustering)

## Random Seed Global
- `SEED = 42` (didefinisikan terpusat di `code/config.py`)

## Struktur Path Data (Lokal, Tidak Di-commit ke GitHub)
- `data/fraud/` — hasil ekstrak `Fraud_Mahasiswa.zip`
- `data/ritel/` — hasil ekstrak `Ritel_Mahasiswa.zip`
- `data/segmentasi/` — hasil ekstrak `Segmentasi_Mahasiswa.zip`

## Cara Reproduksi (Akan Diperbarui Setelah Semua Tugas Selesai)
```bash
pip install -r code/requirements.txt
python code/run_all.py --data-dir ./data --out-dir .
```