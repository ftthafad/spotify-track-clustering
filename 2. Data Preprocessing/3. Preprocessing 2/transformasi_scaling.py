"""
Transformasi + scaling dataset fitur Spotify Tracks.
Input : dataset_fitur_10.csv (hasil pembersihan_dasar.py; 10 fitur model)

Langkah:
  1. Transformasi Yeo-Johnson untuk 5 fitur yang miring (|skewness| >= 1):
     loudness, speechiness, instrumentalness, liveness, duration_ms
  2. Scaling StandardScaler (z-score) untuk SEMUA 10 fitur
  Outlier TIDAK dibuang (belum ada keputusan tim); transformasi sudah
  mengecilkan pengaruh nilai ekstrem.

Output utama (2 file):
  1. dataset_final_model.csv        : 10 fitur, sudah ditransformasi dan di-scaling
  2. distribusi_setelah_transformasi.png : histogram + skewness sebelum -> sesudah
Output teknis (1 file, WAJIB untuk memproses lagu baru):
  3. pipeline_transformasi_scaling.joblib : objek yang sudah di-fit pada data latih

Urutan baris sama dengan dataset_fitur_10.csv / dataset_bersih_20.csv, sehingga
label cluster bisa langsung digabung kembali.

Cara pakai:
    python transformasi_scaling.py --input dataset_fitur_10.csv --output-dir hasil_final

Memproses lagu baru (memakai parameter dari data latih, bukan dihitung ulang):
    import joblib, pandas as pd
    pipe = joblib.load("pipeline_transformasi_scaling.joblib")
    baru = pd.DataFrame([{...10 fitur...}])
    X_baru = pipe.transform(baru[pipe.fitur_urut])
"""
import argparse
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

FITUR_MODEL = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
]
FITUR_TRANSFORMASI = ["loudness", "speechiness", "instrumentalness", "liveness", "duration_ms"]
AMBANG_SKEW = 1.0


def bangun_pipeline() -> Pipeline:
    """Yeo-Johnson (5 fitur miring) lalu StandardScaler (10 fitur)."""
    transform = ColumnTransformer(
        [("yeo_johnson", PowerTransformer(method="yeo-johnson", standardize=False),
          FITUR_TRANSFORMASI)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    pipe = Pipeline([("transformasi", transform), ("scaling", StandardScaler())])
    pipe.set_output(transform="pandas")
    return pipe


def gambar_setelah(sebelum: pd.Series, sesudah_df: pd.DataFrame, path: str):
    warna_ok, warna_miring = "#4C72B0", "#C44E52"
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, col in zip(axes.ravel(), FITUR_MODEL):
        s_sebelum, s_sesudah = sebelum[col], sesudah_df[col].skew()
        masih = abs(s_sesudah) >= AMBANG_SKEW
        ax.hist(sesudah_df[col], bins=50, color=warna_miring if masih else warna_ok,
                edgecolor="white")
        ditransformasi = "ditransformasi + scaling" if col in FITUR_TRANSFORMASI else "scaling saja"
        status = "MASIH MIRING" if masih else "sudah baik"
        ax.set_title(f"{col} ({ditransformasi})\nskewness {s_sebelum:.2f} -> {s_sesudah:.2f}\n{status}",
                     fontsize=10, color=warna_miring if masih else "black")
    fig.suptitle(f"Distribusi fitur SETELAH transformasi dan scaling  |  batas skewness = "
                 f"{AMBANG_SKEW:.1f}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def verifikasi(asli: pd.DataFrame, final: pd.DataFrame, pipe: Pipeline):
    """Pemeriksaan otomatis; berhenti dengan error jika ada yang salah."""
    assert list(final.columns) == FITUR_MODEL, "Urutan kolom berubah"
    assert final.shape == asli.shape, "Ukuran data berubah"
    assert np.isfinite(final.values).all(), "Ada NaN/inf setelah proses"
    assert np.allclose(final.mean(), 0, atol=1e-6), "Rata-rata tiap fitur harus ~0"
    assert np.allclose(final.std(ddof=0), 1, atol=1e-6), "Simpangan baku tiap fitur harus ~1"
    # transformasi harus mengecilkan kemiringan untuk 5 fitur terpilih
    for c in FITUR_TRANSFORMASI:
        assert abs(final[c].skew()) < abs(asli[c].skew()), f"Skewness {c} tidak membaik"
    # uji ulang pipeline pada 200 baris pertama: hasil harus identik
    ulang = pipe.transform(asli.head(200))[FITUR_MODEL]
    assert np.allclose(ulang.values, final.head(200).values, atol=1e-9), \
        "Pipeline tidak konsisten saat dipakai ulang"


def main():
    p = argparse.ArgumentParser(description="Transformasi + scaling dataset fitur")
    p.add_argument("--input", default="dataset_fitur_10.csv")
    p.add_argument("--output-dir", default="hasil_final")
    a = p.parse_args()

    asli = pd.read_csv(a.input)
    hilang = [c for c in FITUR_MODEL if c not in asli.columns]
    assert not hilang, f"Kolom fitur tidak ditemukan di input: {hilang}"
    asli = asli[FITUR_MODEL]

    pipe = bangun_pipeline()
    final = pipe.fit_transform(asli)[FITUR_MODEL]  # pastikan urutan kolom tetap
    pipe.fitur_urut = FITUR_MODEL                   # dipakai saat memproses lagu baru

    verifikasi(asli, final, pipe)

    os.makedirs(a.output_dir, exist_ok=True)
    final.to_csv(os.path.join(a.output_dir, "dataset_final_model.csv"), index=False)
    gambar_setelah(asli.skew(), final, os.path.join(a.output_dir, "distribusi_setelah_transformasi.png"))
    joblib.dump(pipe, os.path.join(a.output_dir, "pipeline_transformasi_scaling.joblib"))

    tabel = pd.DataFrame({"skewness_sebelum": asli.skew(), "skewness_sesudah": final.skew()}).round(2)
    tabel["ditransformasi"] = ["ya" if c in FITUR_TRANSFORMASI else "tidak" for c in tabel.index]
    print("=== SKEWNESS SEBELUM -> SESUDAH ===")
    print(tabel.to_string())
    masih = tabel.index[tabel["skewness_sesudah"].abs() >= AMBANG_SKEW].tolist()
    if masih:
        print(f"\nCatatan: masih di atas batas {AMBANG_SKEW}: {masih} "
              f"(biasanya karena banyak nilai 0 yang tidak bisa diratakan transformasi).")
    print(f"\nDataset final: {final.shape[0]:,} baris x {final.shape[1]} fitur")
    print("Semua pemeriksaan otomatis lolos. Output di:", a.output_dir)
    for f in sorted(os.listdir(a.output_dir)):
        print(" -", f)


if __name__ == "__main__":
    main()
