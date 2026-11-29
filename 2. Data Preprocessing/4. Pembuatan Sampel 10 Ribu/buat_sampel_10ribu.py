"""Membuat dataset_final_10ribu.csv: sampel acak 10.000 baris dari dataset final.

Kolom hasil: track_id + 10 fitur (sudah transformasi + scaling).
Urutan baris dataset_final_untuk_model.csv sama dengan dataset_bersih_20.csv,
sehingga track_id diambil dari dataset_bersih_20.csv berdasarkan posisi baris.

Pemakaian (taruh 3 file di folder yang sama, lalu jalankan):
python buat_sampel_10ribu.py

Input : dataset_final_model.csv (atau dataset_final_untuk_model.csv) dan
        dataset_bersih_20.csv (hanya untuk mengambil track_id)
Output: dataset_final_10ribu.csv
"""
import argparse
import os
import numpy as np
import pandas as pd

SEED = 42
N_SAMPEL = 10_000
FITUR = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=None)
    ap.add_argument("--bersih", default="dataset_bersih_20.csv")
    ap.add_argument("--output", default="dataset_final_10ribu.csv")
    a = ap.parse_args()
    if a.final is None:
        a.final = next((f for f in ("dataset_final_model.csv",
                                    "dataset_final_untuk_model.csv")
                        if os.path.exists(f)), "dataset_final_model.csv")

    final = pd.read_csv(a.final)
    bersih = pd.read_csv(a.bersih, usecols=["track_id"])
    assert list(final.columns) == FITUR, "Kolom dataset final tidak sesuai"
    assert len(final) == len(bersih), "Jumlah baris final dan bersih berbeda"
    assert bersih["track_id"].is_unique, "track_id tidak unik"

    final.insert(0, "track_id", bersih["track_id"].values)
    sampel = final.sample(n=N_SAMPEL, random_state=SEED).sort_index()
    sampel.to_csv(a.output, index=False)

    # verifikasi
    cek = pd.read_csv(a.output)
    assert cek.shape == (N_SAMPEL, 11)
    assert list(cek.columns) == ["track_id"] + FITUR
    assert cek["track_id"].is_unique and cek.notna().all().all()
    assert cek[FITUR].equals(final.loc[sampel.index, FITUR].reset_index(drop=True)) or \
        np.allclose(cek[FITUR].values, final.loc[sampel.index, FITUR].values)
    print(f"OK: {a.output} -> {cek.shape[0]} baris, {cek.shape[1]} kolom")
    sel = (cek[FITUR].mean() - final[FITUR].mean()).abs().max()
    rasio = (cek[FITUR].std() / final[FITUR].std())
    print(f"Selisih mean maks vs data penuh : {sel:.3f}")
    print(f"Rasio std sampel/penuh          : {rasio.min():.3f} - {rasio.max():.3f}")


if __name__ == "__main__":
    main()
