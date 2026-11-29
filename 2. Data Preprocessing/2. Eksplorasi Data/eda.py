"""
EDA ringkas dataset Spotify Tracks.
Input : dataset_bersih_20.csv (hasil pembersihan_dasar.py)

Output (3 file, di folder --output-dir):
  1. 01_tabel_ringkasan_fitur.csv : mean, std, min, median, max, skewness, % outlier tiap fitur
  2. 02_histogram_fitur.png       : distribusi 10 fitur + skewness + status perlu transformasi
  3. 03_korelasi_heatmap.png      : korelasi Pearson antar 10 fitur

Cara pakai:
    python eda_ringkas.py --input dataset_bersih_20.csv --output-dir hasil_eda
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # aman dijalankan tanpa layar
import matplotlib.pyplot as plt
import pandas as pd

FITUR_MODEL = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
]
AMBANG_SKEW = 1.0       # |skewness| minimal agar dianggap miring


def persen_outlier_iqr(s: pd.Series) -> float:
    """Persen data di luar [Q1 - 1.5*IQR, Q3 + 1.5*IQR]."""
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    n = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
    return 100 * n / len(s)


def tabel_ringkasan(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FITUR_MODEL]
    t = pd.DataFrame({
        "mean": x.mean(),
        "std": x.std(),
        "min": x.min(),
        "median": x.median(),
        "max": x.max(),
        "skewness": x.skew(),
        "persen_outlier": x.apply(persen_outlier_iqr),
    })
    t.index.name = "fitur"
    return t.round(4)


def gambar_histogram(df: pd.DataFrame, tabel: pd.DataFrame, path: str):
    """Histogram tiap fitur, dengan nilai skewness dan status transformasi.

    Biru  = skewness di bawah batas  -> tidak perlu transformasi
    Merah = |skewness| >= batas      -> perlu transformasi
    """
    warna_ok, warna_miring = "#4C72B0", "#C44E52"
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, col in zip(axes.ravel(), FITUR_MODEL):
        skew = tabel.loc[col, "skewness"]
        perlu = abs(skew) >= AMBANG_SKEW
        ax.hist(df[col], bins=50, color=warna_miring if perlu else warna_ok,
                edgecolor="white")
        status = "PERLU TRANSFORMASI" if perlu else "tidak perlu transformasi"
        ax.set_title(f"{col}\nskewness = {skew:.2f}\n{status}",
                     fontsize=11, color=warna_miring if perlu else "black")
    fig.suptitle(
        f"Distribusi 10 fitur model  |  batas skewness = {AMBANG_SKEW:.1f} "
        f"(|skewness| >= {AMBANG_SKEW:.1f} berarti perlu transformasi)",
        fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def gambar_korelasi(df: pd.DataFrame, path: str) -> pd.DataFrame:
    corr = df[FITUR_MODEL].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FITUR_MODEL)))
    ax.set_yticks(range(len(FITUR_MODEL)))
    ax.set_xticklabels(FITUR_MODEL, rotation=45, ha="right")
    ax.set_yticklabels(FITUR_MODEL)
    for i in range(len(FITUR_MODEL)):
        for j in range(len(FITUR_MODEL)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax)
    ax.set_title("Korelasi Pearson antar fitur")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return corr


def main():
    p = argparse.ArgumentParser(description="EDA ringkas dataset Spotify Tracks")
    p.add_argument("--input", default="dataset_bersih_20.csv")
    p.add_argument("--output-dir", default="hasil_eda")
    a = p.parse_args()

    df = pd.read_csv(a.input)
    hilang = [c for c in FITUR_MODEL + ["track_id", "track_genre", "time_signature",
                                        "mode", "explicit", "key"] if c not in df.columns]
    assert not hilang, f"Kolom tidak ditemukan di input: {hilang}"

    os.makedirs(a.output_dir, exist_ok=True)
    o = lambda n: os.path.join(a.output_dir, n)

    tabel = tabel_ringkasan(df)
    tabel.to_csv(o("01_tabel_ringkasan_fitur.csv"))
    gambar_histogram(df, tabel, o("02_histogram_fitur.png"))
    gambar_korelasi(df, o("03_korelasi_heatmap.png"))

    # pemeriksaan otomatis
    hasil = sorted(os.listdir(a.output_dir))
    assert len(tabel) == 10, "Tabel ringkasan harus berisi 10 fitur"
    assert len(hasil) == 3, f"Output harus 3 file, dapat {len(hasil)}: {hasil}"

    print("=== RINGKASAN FITUR ===")
    print(tabel.to_string())
    print(f"\nFitur dengan |skewness| >= {AMBANG_SKEW}: "
          f"{tabel.index[tabel['skewness'].abs() >= AMBANG_SKEW].tolist()}")
    print("\nOutput tersimpan di:", a.output_dir)
    for h in hasil:
        print(" -", h)


if __name__ == "__main__":
    main()
