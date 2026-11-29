"""Gaussian Mixture Model (GMM) untuk klasterisasi lagu Spotify.

Input : dataset_final_10ribu.csv (kolom: track_id + 10 fitur, sudah transformasi + scaling)
Output: folder hasil_gmm/ berisi 7 file:
  1. gmm_evaluasi.csv              satu baris per percobaan (K=2-10 x 4 tipe kovarians)
                                   (kolom bic dan aic = tambahan di kanan)
  2. gmm_label.csv                 track_id, label (model terbaik = BIC terkecil)
  3. gmm_probabilitas.csv          track_id + peluang tiap klaster
  4. gmm_model_terbaik.joblib      model terbaik (bisa dipakai untuk memprediksi lagu baru)
  5. gmm_bic_aic.png               grafik pemilihan parameter
  6. gmm_evaluasi.png              grafik 3 metrik terhadap K
  7. gmm_visualisasi_klaster.png   scatter PCA 2D model terbaik

Pemakaian:
python gmm.py --input dataset_final_10ribu.csv --output-dir hasil_gmm
"""
import argparse
import os
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture

# ---- Pengaturan bersama (harus sama dengan anggota lain) ----
SEED = 42
RENTANG_K = range(2, 11)
FITUR = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
# Aturan memilih model terbaik (disepakati): alat khas GMM, yaitu BIC terkecil.
# Tiga metrik (Silhouette, Davies-Bouldin, Calinski-Harabasz) hanya untuk
# membandingkan antar algoritma, bukan untuk memilih K.
# ---- Pengaturan khas GMM ----
TIPE_KOVARIANS = ["full", "tied", "diag", "spherical"]
N_INIT = 3
MAX_ITER = 500

WARNA_KOV = {"full": "#0072B2", "tied": "#D55E00", "diag": "#009E73",
             "spherical": "#CC79A7"}
PALET_KLASTER = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
                 "#56B4E9", "#F0E442", "#999999", "#8C564B", "#000000"]
KOLOM_EVALUASI = ["algoritma", "parameter", "jumlah_klaster", "silhouette",
                  "davies_bouldin", "calinski_harabasz", "waktu_detik",
                  "bic", "aic"]


def muat_data(path):
    df = pd.read_csv(path)
    assert list(df.columns) == ["track_id"] + FITUR, \
        "Kolom input harus: track_id + 10 fitur (urutan sama dengan dataset final)"
    assert df["track_id"].is_unique, "track_id tidak unik"
    assert df[FITUR].notna().all().all(), "Ada nilai kosong pada fitur"
    return df["track_id"].to_numpy(), df[FITUR].to_numpy()


def hitung_metrik(X, label):
    if len(np.unique(label)) < 2:
        return np.nan, np.nan, np.nan
    return (silhouette_score(X, label),
            davies_bouldin_score(X, label),
            calinski_harabasz_score(X, label))


def jalankan_percobaan(X):
    """Latih GMM untuk semua kombinasi K x tipe kovarians. Kembalikan tabel + model."""
    baris, model = [], {}
    belum_konvergen = 0
    total = len(RENTANG_K) * len(TIPE_KOVARIANS)
    for kov in TIPE_KOVARIANS:
        for k in RENTANG_K:
            mulai = time.perf_counter()
            gmm = GaussianMixture(n_components=k, covariance_type=kov,
                                  n_init=N_INIT, max_iter=MAX_ITER,
                                  random_state=SEED)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gmm.fit(X)
            label = gmm.predict(X)
            waktu = time.perf_counter() - mulai
            belum_konvergen += int(not gmm.converged_)
            sil, dbi, chi = hitung_metrik(X, label)
            baris.append({
                "algoritma": "GMM",
                "parameter": f"K={k}, kovarians={kov}",
                "jumlah_klaster": int(len(np.unique(label))),
                "silhouette": sil, "davies_bouldin": dbi,
                "calinski_harabasz": chi, "waktu_detik": round(waktu, 3),
                "bic": gmm.bic(X), "aic": gmm.aic(X),
                "_k": k, "_kov": kov,
            })
            model[(k, kov)] = gmm
            print(f"  [{len(baris):>2}/{total}] K={k:<2} kovarians={kov:<9} "
                  f"BIC={gmm.bic(X):>11.1f}  silhouette={sil:.3f}")
    return pd.DataFrame(baris), model, belum_konvergen


def gambar_bic_aic(tabel, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, kolom in zip(axes, ["bic", "aic"]):
        for kov in TIPE_KOVARIANS:
            d = tabel[tabel["_kov"] == kov]
            ax.plot(d["_k"], d[kolom], marker="o", ms=4, lw=1.8,
                    color=WARNA_KOV[kov], label=kov)
        b = tabel.loc[tabel[kolom].idxmin()]
        ax.scatter([b["_k"]], [b[kolom]], s=140, facecolors="none",
                   edgecolors="black", lw=1.8, zorder=5,
                   label="terbaik menurut metrik ini")
        ax.set_xlabel("Jumlah komponen (K)")
        ax.set_ylabel(kolom.upper() + "  (makin kecil makin baik)")
        ax.set_title(kolom.upper())
        ax.set_xticks(list(RENTANG_K))
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=9,
               title="Tipe kovarians", frameon=False)
    fig.suptitle("GMM: pemilihan parameter (BIC dan AIC terhadap K)")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gambar_evaluasi(tabel, path):
    info = [("silhouette", "Silhouette (makin tinggi makin baik)"),
            ("davies_bouldin", "Davies-Bouldin (makin rendah makin baik)"),
            ("calinski_harabasz", "Calinski-Harabasz (makin tinggi makin baik)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (kolom, judul) in zip(axes, info):
        for kov in TIPE_KOVARIANS:
            d = tabel[tabel["_kov"] == kov]
            ax.plot(d["_k"], d[kolom], marker="o", ms=4, lw=1.8,
                    color=WARNA_KOV[kov], label=kov)
        ax.set_xlabel("Jumlah komponen (K)")
        ax.set_title(judul, fontsize=10)
        ax.set_xticks(list(RENTANG_K))
        ax.grid(alpha=0.3)
    axes[0].legend(title="Tipe kovarians", fontsize=7)
    fig.suptitle("GMM: evaluasi klaster terhadap K")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gambar_visualisasi(X, label, judul, path):
    pca = PCA(n_components=2, random_state=SEED)
    z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for c in np.unique(label):
        m = label == c
        ax.scatter(z[m, 0], z[m, 1], s=7, alpha=0.55,
                   color=PALET_KLASTER[c % len(PALET_KLASTER)],
                   label=f"Klaster {c} (n={m.sum()})")
    ax.set_xlabel(f"PCA 1 ({pca.explained_variance_ratio_[0]:.1%} variansi)")
    ax.set_ylabel(f"PCA 2 ({pca.explained_variance_ratio_[1]:.1%} variansi)")
    ax.set_title(judul)
    ax.legend(markerscale=2.5, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def verifikasi(out, n, tabel, model_terbaik, X):
    nama = ["gmm_evaluasi.csv", "gmm_label.csv", "gmm_probabilitas.csv",
            "gmm_model_terbaik.joblib", "gmm_bic_aic.png", "gmm_evaluasi.png",
            "gmm_visualisasi_klaster.png"]
    assert sorted(os.listdir(out)) == sorted(nama), "Jumlah/nama file output tidak sesuai"
    ev = pd.read_csv(os.path.join(out, "gmm_evaluasi.csv"))
    assert list(ev.columns) == KOLOM_EVALUASI
    assert len(ev) == len(RENTANG_K) * len(TIPE_KOVARIANS)
    lb = pd.read_csv(os.path.join(out, "gmm_label.csv"))
    assert list(lb.columns) == ["track_id", "label"] and len(lb) == n
    pr = pd.read_csv(os.path.join(out, "gmm_probabilitas.csv"))
    assert len(pr) == n and (pr["track_id"] == lb["track_id"]).all()
    p = pr.drop(columns="track_id").to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6), "Peluang tiap lagu harus berjumlah 1"
    assert (p.argmax(axis=1) == lb["label"].to_numpy()).all()
    muat = joblib.load(os.path.join(out, "gmm_model_terbaik.joblib"))
    assert (muat.predict(X) == lb["label"].to_numpy()).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="dataset_final_10ribu.csv")
    ap.add_argument("--output-dir", default="hasil_gmm")
    a = ap.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    out = a.output_dir

    track_id, X = muat_data(a.input)
    print(f"Data: {X.shape[0]} lagu, {X.shape[1]} fitur. Mulai {len(RENTANG_K) * len(TIPE_KOVARIANS)} percobaan...")
    tabel, model, belum_konvergen = jalankan_percobaan(X)

    terbaik = tabel.loc[tabel["bic"].idxmin()]  # model terbaik = BIC terkecil
    gmm = model[(terbaik["_k"], terbaik["_kov"])]
    label = gmm.predict(X)
    proba = gmm.predict_proba(X)

    tabel[KOLOM_EVALUASI].to_csv(os.path.join(out, "gmm_evaluasi.csv"), index=False)
    pd.DataFrame({"track_id": track_id, "label": label}).to_csv(
        os.path.join(out, "gmm_label.csv"), index=False)
    pr = pd.DataFrame(proba, columns=[f"klaster_{i}" for i in range(proba.shape[1])])
    pr.insert(0, "track_id", track_id)
    pr.to_csv(os.path.join(out, "gmm_probabilitas.csv"), index=False)
    joblib.dump(gmm, os.path.join(out, "gmm_model_terbaik.joblib"))

    gambar_bic_aic(tabel, os.path.join(out, "gmm_bic_aic.png"))
    gambar_evaluasi(tabel, os.path.join(out, "gmm_evaluasi.png"))
    gambar_visualisasi(
        X, label,
        f"GMM model terbaik: K={terbaik['_k']}, kovarians={terbaik['_kov']} (BIC terkecil)",
        os.path.join(out, "gmm_visualisasi_klaster.png"))

    verifikasi(out, len(track_id), tabel, gmm, X)

    aic_terbaik = tabel.loc[tabel["aic"].idxmin()]
    print("\n5 percobaan dengan BIC terkecil:")
    print(tabel.nsmallest(5, "bic")[
        ["parameter", "jumlah_klaster", "bic", "aic", "silhouette",
         "davies_bouldin", "calinski_harabasz"]].to_string(index=False))
    print(f"\nModel terbaik (BIC terkecil): {terbaik['parameter']}")
    print(f"  silhouette={terbaik['silhouette']:.4f}  davies_bouldin={terbaik['davies_bouldin']:.4f}  "
          f"calinski_harabasz={terbaik['calinski_harabasz']:.1f}")
    print(f"Sebagai informasi, terbaik menurut AIC: {aic_terbaik['parameter']}")
    print(f"Tipe kovarians untuk perbandingan antar algoritma: {terbaik['_kov']}")
    print(f"Ukuran tiap klaster  : {np.bincount(label).tolist()}")
    if belum_konvergen:
        print(f"Catatan: {belum_konvergen} percobaan belum konvergen dalam {MAX_ITER} iterasi.")
    print(f"Selesai. 7 file tersimpan di '{out}'.")


if __name__ == "__main__":
    main()
