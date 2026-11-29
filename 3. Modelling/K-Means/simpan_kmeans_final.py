"""
Simpan model K-Means terbaik (K=6) sebagai file .joblib untuk prototipe.

Input : dataset_final_10ribu.csv        (track_id + 10 fitur z-score; data latih K-Means)
        algoritma_terbaik_label.csv     (opsional, untuk memastikan hasil identik dengan analisis)
Output: kmeans_final.joblib             (objek sklearn KMeans, K=6, sudah di-fit)

Pengaturan sama dengan kmeans.py: n_clusters=6, init=k-means++, n_init=10, random_state=42.

Cara pakai:
    python simpan_kmeans_final.py --input dataset_final_10ribu.csv \
        --label algoritma_terbaik_label.csv --output kmeans_final.joblib

Pemakaian di prototipe (lagu baru berisi 10 fitur MENTAH):
    import joblib, pandas as pd
    pipe = joblib.load("pipeline_transformasi_scaling.joblib")   # dari transformasi_scaling.py
    km   = joblib.load("kmeans_final.joblib")
    baru = pd.DataFrame([{...10 fitur mentah...}])
    x    = pipe.transform(baru[pipe.fitur_urut])   # Yeo-Johnson + z-score (hanya transform)
    x    = x[pipe.fitur_urut]                      # WAJIB: kembalikan urutan kolom seperti saat pelatihan
    klaster = int(km.predict(x)[0])                # klaster terdekat
    jarak   = km.transform(x)[0]                   # jarak Euclidean ke 6 pusat klaster
"""
import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SEED, K, INIT, N_INIT = 42, 6, "k-means++", 10
ID_COL = "track_id"


def main():
    p = argparse.ArgumentParser(description="Simpan model K-Means terbaik (K=6)")
    p.add_argument("--input", default="dataset_final_10ribu.csv")
    p.add_argument("--label", default="algoritma_terbaik_label.csv")
    p.add_argument("--output", default="kmeans_final.joblib")
    a = p.parse_args()

    df = pd.read_csv(a.input)
    assert ID_COL in df.columns, f"Kolom {ID_COL} tidak ditemukan"
    X = df.drop(columns=[ID_COL])
    assert X.shape[1] == 10, f"Diharapkan 10 fitur, ditemukan {X.shape[1]}"
    assert not X.isna().any().any(), "Ada nilai kosong pada fitur"

    model = KMeans(n_clusters=K, init=INIT, n_init=N_INIT, random_state=SEED).fit(X)
    label = model.labels_

    # pemeriksaan 1: hasil identik dengan label analisis (jika file label tersedia)
    if os.path.exists(a.label):
        ref = pd.read_csv(a.label)
        assert (ref[ID_COL].values == df[ID_COL].values).all(), "Urutan track_id berbeda"
        assert (ref["label"].values == label).all(), "Label model berbeda dari hasil analisis"
        print("[LOLOS] Label model identik dengan hasil analisis")

    # pemeriksaan 2: predict pada data latih = label latih; pusat klaster berjumlah 6 x 10
    assert (model.predict(X) == label).all()
    assert model.cluster_centers_.shape == (K, 10)
    print("[LOLOS] predict konsisten; pusat klaster 6 x 10")

    joblib.dump(model, a.output)
    # pemeriksaan 3: file dapat dimuat ulang dan memberi hasil sama
    assert (joblib.load(a.output).predict(X) == label).all()
    print("[LOLOS] File dapat dimuat ulang")

    print("Ukuran klaster:", np.bincount(label).tolist())
    print("Kolom fitur  :", list(X.columns))
    print("Tersimpan di :", a.output)


if __name__ == "__main__":
    main()
