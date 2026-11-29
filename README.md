# Pengelompokan Lagu Spotify Berdasarkan Fitur Audio untuk Pembentukan Playlist Otomatis

Proyek tim mata kuliah Data Mining. Penelitian ini mengelompokkan lagu Spotify berdasarkan 10 fitur audio
dan membandingkan empat algoritma *clustering*: **K-Means** (pembanding dasar), **Hierarchical Clustering**,
**DBSCAN**, dan **Gaussian Mixture Model (GMM)**. Algoritma terbaik ditafsirkan menjadi profil *playlist* otomatis.

## Ringkasan Hasil

| Algoritma | Parameter terbaik | Silhouette |
|---|---|---|
| K-Means | K = 6 | 0,1430 |
| Hierarchical (ward) | K = 2 | 0,1748 |
| GMM (kovarians full) | K = 10 | 0,0085 |
| DBSCAN | eps = 1,4; MinPts = 20 (2 klaster + 25,47% noise) | 0,1205 |

Pada perbandingan di K = 2, 6, dan 10, **K-Means** menempati peringkat pertama pada ketiga metrik
(Silhouette, Davies-Bouldin, Calinski-Harabasz) dan dipilih sebagai algoritma terbaik.

## Struktur Folder

| Folder | Isi |
|---|---|
| `1. Dataset` | Dataset asli (Spotify Tracks Dataset, Kaggle) |
| `2. Data Preprocessing` | Pembersihan, eksplorasi data, transformasi dan *scaling*, pengambilan sampel 10.000 lagu |
| `3. Modelling` | Kode dan hasil tiap algoritma (K-Means, Hierarchical, GMM, DBSCAN) |
| `4. Evaluasi (Penentuan K Terbaik dari Semua Algoritma)` | Perbandingan antar algoritma dan penetapan algoritma terbaik |
| `5. Interpretasi` | Profil, nama, dan daftar lagu tiap klaster dari algoritma terbaik |

Setiap folder berisi skrip beserta salinan file masukan yang dibutuhkan, sehingga skrip dapat dijalankan
langsung di dalam foldernya masing-masing.

## Instalasi

```bash
pip install -r requirements.txt
```

## Urutan Menjalankan

Jalankan perintah berikut dari dalam folder yang bersangkutan.

**1. Preprocessing** (`2. Data Preprocessing`)

```bash
# 1. Preprocessing 1: pembersihan data
python pembersihan_dasar.py --input spotify-tracks-dataset.csv --output-dir "Hasil Preprocessing 1"

# 2. Eksplorasi Data: tabel ringkasan, histogram, korelasi
python eda.py --input dataset_bersih_20.csv --output-dir "Hasil Eksplorasi Data"

# 3. Preprocessing 2: transformasi Yeo-Johnson dan z-score (menyimpan pipeline .joblib)
python transformasi_scaling.py --input dataset_fitur_10.csv --output-dir "Hasil Preprocessing 2"

# 4. Sampel 10.000 lagu (seed 42)
python buat_sampel_10ribu.py --final dataset_final_model.csv --bersih dataset_bersih_20.csv --output dataset_final_10ribu.csv
```

**2. Pemodelan** (`3. Modelling`, masing-masing di dalam foldernya)

```bash
python kmeans.py
python hierarchical.py
python gmm.py --input dataset_final_10ribu.csv --output-dir hasil_gmm
python dbscan.py
```

**3. Evaluasi** (`4. Evaluasi (...)`): salin `*_evaluasi.csv` dan `*_label.csv` dari tiap algoritma, lalu

```bash
python perbandingan.py
```

**4. Interpretasi** (`5. Interpretasi`): salin `algoritma_terbaik_label.csv` dan `algoritma_terbaik_profil.csv` hasil evaluasi, lalu

```bash
python interpretasi.py
```

**5. Menyimpan model K-Means terbaik** (`3. Modelling/K-Means`): untuk prototipe prediksi lagu baru

```bash
python simpan_kmeans_final.py --input dataset_final_10ribu.csv --label algoritma_terbaik_label.csv --output hasil_kmeans/kmeans_final.joblib
```

## Pengaturan Eksperimen

- Data: sampel acak 10.000 lagu dari 89.740 lagu hasil pembersihan, 10 fitur audio terstandarisasi.
- *Random seed* 42, jarak Euclidean, pustaka scikit-learn.
- Rentang K = 2 sampai 10 untuk K-Means, Hierarchical, dan GMM.
- Metrik evaluasi: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index.

## Prediksi Lagu Baru

Lagu baru berisi 10 fitur audio mentah diproses dengan pipeline yang sama (hanya `transform`), lalu ditempatkan
ke klaster dengan pusat terdekat:

```python
import joblib, pandas as pd

pipe = joblib.load("2. Data Preprocessing/3. Preprocessing 2/Hasil Preprocessing 2/pipeline_transformasi_scaling.joblib")
km = joblib.load("3. Modelling/K-Means/hasil_kmeans/kmeans_final.joblib")

baru = pd.DataFrame([{
    "danceability": 0.58, "energy": 0.67, "loudness": -7.2, "speechiness": 0.05,
    "acousticness": 0.19, "instrumentalness": 0.0, "liveness": 0.13,
    "valence": 0.47, "tempo": 122, "duration_ms": 213000,
}])
x = pipe.transform(baru[pipe.fitur_urut])
x = x[pipe.fitur_urut]              # wajib: samakan urutan kolom dengan saat pelatihan
klaster = int(km.predict(x)[0])     # klaster terdekat
jarak = km.transform(x)[0]          # jarak Euclidean ke 6 pusat klaster
```

## Prototipe

- Aplikasi: https://spotifytrackcluster.streamlit.app/
- Kode dashboard: https://github.com/ShinRyuji31/SpotifyTrackClustering

## Dataset

Yashdev01. (2022). *Spotify Tracks Dataset*. Kaggle. https://www.kaggle.com/datasets/yashdev01/spotify-tracks-dataset
