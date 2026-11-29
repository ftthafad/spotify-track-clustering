"""
Pembersihan dasar dataset Spotify Tracks.

Menghasilkan 2 file:
  1. dataset_bersih_20.csv : 20 variabel (22 kolom asli dikurangi 2 kolom 'Unnamed')
  2. dataset_fitur_10.csv  : 10 variabel fitur audio untuk dimasukkan ke model

Langkah:
  1. Baca CSV
  2. Hapus kolom 'Unnamed' (nomor indeks)
  3. Hapus baris kosong (missing value)
  4. Hapus duplikat berdasarkan track_id (pertahankan kemunculan pertama)
  5. Simpan dataset bersih (20 variabel)
  6. Ambil 10 fitur audio, simpan sebagai dataset fitur (10 variabel)

Catatan: kedua file memiliki urutan baris yang sama, sehingga label cluster
dari dataset fitur bisa langsung digabung kembali ke dataset bersih.

Cara pakai:
    python pembersihan_dasar.py --input spotify-tracks-dataset.csv --output-dir .
"""
import argparse
import os

import pandas as pd

# 10 variabel yang dimasukkan ke model
FITUR_MODEL = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
]

# 10 variabel yang disimpan tetapi tidak dimasukkan ke model
NON_MODEL = [
    "track_id",
    "artists",
    "album_name",
    "track_name",
    "track_genre",
    "popularity",
    "explicit",
    "key",
    "mode",
    "time_signature",
]


def bersihkan(df: pd.DataFrame):
    """Mengembalikan (dataset_bersih, dataset_fitur, ringkasan)."""
    ringkasan = {"baris_awal": len(df), "kolom_awal": df.shape[1]}

    # 1. Hapus kolom 'Unnamed' (hanya nomor indeks)
    kolom_unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.drop(columns=kolom_unnamed)
    ringkasan["kolom_dihapus"] = kolom_unnamed

    # 2. Hapus baris kosong
    sebelum = len(df)
    df = df.dropna()
    ringkasan["baris_kosong_dihapus"] = sebelum - len(df)

    # 3. Hapus duplikat berdasarkan track_id
    sebelum = len(df)
    df = df.drop_duplicates(subset="track_id", keep="first")
    ringkasan["duplikat_dihapus"] = sebelum - len(df)

    df = df.reset_index(drop=True)

    # 4. Dataset fitur (10 variabel)
    fitur = df[FITUR_MODEL].copy()

    ringkasan["baris_akhir"] = len(df)
    ringkasan["kolom_bersih"] = df.shape[1]
    ringkasan["kolom_fitur"] = fitur.shape[1]
    return df, fitur, ringkasan


def verifikasi(bersih: pd.DataFrame, fitur: pd.DataFrame):
    """Pemeriksaan otomatis; berhenti dengan error jika ada yang salah."""
    assert bersih.shape[1] == 20, f"Dataset bersih harus 20 kolom, dapat {bersih.shape[1]}"
    assert fitur.shape[1] == 10, f"Dataset fitur harus 10 kolom, dapat {fitur.shape[1]}"
    assert len(bersih) == len(fitur), "Jumlah baris kedua dataset harus sama"
    assert bersih.isna().sum().sum() == 0, "Masih ada missing value di dataset bersih"
    assert not bersih["track_id"].duplicated().any(), "Masih ada track_id duplikat"
    assert set(FITUR_MODEL + NON_MODEL) == set(bersih.columns), "Daftar kolom tidak cocok"
    assert (bersih[FITUR_MODEL].values == fitur.values).all(), "Isi fitur tidak sama dengan dataset bersih"


def main():
    parser = argparse.ArgumentParser(description="Pembersihan dasar dataset Spotify Tracks")
    parser.add_argument("--input", default="spotify-tracks-dataset.csv", help="Path CSV asli")
    parser.add_argument("--output-dir", default=".", help="Folder untuk menyimpan hasil")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    bersih, fitur, r = bersihkan(df)
    verifikasi(bersih, fitur)

    os.makedirs(args.output_dir, exist_ok=True)
    path_bersih = os.path.join(args.output_dir, "dataset_bersih_20.csv")
    path_fitur = os.path.join(args.output_dir, "dataset_fitur_10.csv")
    bersih.to_csv(path_bersih, index=False)
    fitur.to_csv(path_fitur, index=False)

    print("=== RINGKASAN PEMBERSIHAN ===")
    print(f"Data awal            : {r['baris_awal']:,} baris x {r['kolom_awal']} kolom")
    print(f"Kolom dihapus        : {r['kolom_dihapus']}")
    print(f"Baris kosong dihapus : {r['baris_kosong_dihapus']:,}")
    print(f"Duplikat dihapus     : {r['duplikat_dihapus']:,}")
    print(f"Data akhir           : {r['baris_akhir']:,} baris")
    print(f"Dataset bersih       : {r['kolom_bersih']} variabel -> {path_bersih}")
    print(f"Dataset fitur        : {r['kolom_fitur']} variabel -> {path_fitur}")
    print("Semua pemeriksaan otomatis lolos.")


if __name__ == "__main__":
    main()
