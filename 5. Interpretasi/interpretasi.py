"""Interpretasi klaster algoritma terbaik (Data Mining - klaster lagu Spotify).
Jalankan: python interpretasi.py

Letakkan di satu folder bersama:
  algoritma_terbaik_label.csv    (dari perbandingan.py: track_id, label)
  algoritma_terbaik_profil.csv   (dari perbandingan.py; dipakai untuk pengecekan silang)
  dataset_final_10ribu.csv       (track_id + 10 fitur terstandarisasi)
  dataset_bersih_20.csv          (data bersih sebelum transformasi; sumber nilai asli)

Langkah:
  1. Ciri menonjol  : fitur dengan |z| >= 0,5 (|z| >= 1 = kuat), z = rata-rata klaster
                      pada data terstandarisasi (0 = rata-rata semua lagu).
  2. Penamaan       : otomatis dari 3 ciri teratas; bisa diganti lewat NAMA_MANUAL.
  3. Nilai asli     : rata-rata fitur klaster pada skala sebelum transformasi.
  4. Uji kewajaran  : nama unik, tiap klaster punya ciri menonjol, jarak antar profil.
  5. Catatan batas  : tingkat tumpang tindih klaster (Silhouette).

Output (folder hasil_interpretasi/): interpretasi_klaster.csv, interpretasi_nilai_asli.csv,
  interpretasi_heatmap.png, interpretasi_ringkasan.txt, interpretasi_daftar_lagu.csv,
  lagu_per_klaster/klaster_0.csv ... klaster_{K-1}.csv (metadata + fitur asli tiap lagu)
"""
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from sklearn.metrics import silhouette_score

DIR = Path(__file__).resolve().parent
OUT = DIR / "hasil_interpretasi"
DPI = 300
ID_COL = "track_id"
FITUR = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
META = ["artists", "track_name", "album_name", "track_genre", "popularity"]
AMBANG_MENONJOL = 0.5
AMBANG_KUAT = 1.0
JUMLAH_CIRI_NAMA = 3
AMBANG_JARAK_MIRIP = 1.0  # jarak Euclid profil z antar dua klaster; di bawah ini dianggap mirip

# Kata deskriptif tiap (fitur, arah): (z positif, z negatif)
KATA = {
    "danceability": ("Mudah diajak berdansa", "Kurang danceable"),
    "energy": ("Energik", "Tenang"),
    "loudness": ("Keras", "Pelan"),
    "speechiness": ("Banyak ucapan/rap", "Minim ucapan"),
    "acousticness": ("Akustik", "Elektronik"),
    "instrumentalness": ("Instrumental", "Bervokal"),
    "liveness": ("Nuansa live", "Rekaman studio"),
    "valence": ("Ceria", "Murung"),
    "tempo": ("Tempo cepat", "Tempo lambat"),
    "duration_ms": ("Durasi panjang", "Durasi pendek"),
}

# Opsional: ganti nama otomatis dengan nama sendiri, mis. {0: "Rap & Dance", 2: "Akustik Tenang"}
NAMA_MANUAL = {}


def muat():
    final = pd.read_csv(DIR / "dataset_final_10ribu.csv")
    assert list(final.columns) == [ID_COL] + FITUR, "Kolom dataset_final_10ribu.csv tak sesuai"
    lab = pd.read_csv(DIR / "algoritma_terbaik_label.csv")
    assert list(lab.columns) == [ID_COL, "label"], "Kolom algoritma_terbaik_label.csv salah"
    assert (lab[ID_COL].values == final[ID_COL].values).all(), "Urutan track_id label != dataset"
    assert (lab["label"] >= 0).all(), "Ada label noise (-1); file ini untuk algoritma tanpa noise"

    bersih = pd.read_csv(DIR / "dataset_bersih_20.csv", usecols=[ID_COL] + META + FITUR)
    asli = final[[ID_COL]].merge(bersih, on=ID_COL, how="left")
    assert asli[FITUR].notna().all().all(), "Ada track_id yang tidak ditemukan di dataset_bersih_20.csv"
    assert (asli[ID_COL].values == final[ID_COL].values).all()
    return final, lab["label"].to_numpy(), asli


def profil_z(final, labels):
    return final[FITUR].groupby(labels).mean()


def ciri_menonjol(zrow):
    """Daftar (fitur, z) dengan |z| >= ambang, urut dari |z| terbesar."""
    pilih = [(f, float(zrow[f])) for f in FITUR if abs(zrow[f]) >= AMBANG_MENONJOL]
    return sorted(pilih, key=lambda t: -abs(t[1]))


def format_ciri(ciri):
    if not ciri:
        return "(tidak ada ciri menonjol)"
    return "; ".join(f"{f} {z:+.2f}" + (" (kuat)" if abs(z) >= AMBANG_KUAT else "")
                     for f, z in ciri)


def beri_nama(klaster, ciri):
    if klaster in NAMA_MANUAL:
        return NAMA_MANUAL[klaster]
    if not ciri:
        return "Campuran / netral"
    kata = [KATA[f][0 if z > 0 else 1] for f, z in ciri[:JUMLAH_CIRI_NAMA]]
    return " · ".join(kata)


def gambar_heatmap(Z, nama, ukuran, ciri_per_klaster):
    plt.figure(figsize=(12, 0.75 * len(Z) + 2.8))
    ax = plt.gca()
    vmax = float(np.abs(Z.values).max())
    im = ax.imshow(Z.values, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, label="Rata-rata z-score (0 = rata-rata semua lagu)")
    ax.set_xticks(range(len(FITUR)))
    ax.set_xticklabels(FITUR, rotation=45, ha="right")
    ax.set_yticks(range(len(Z)))
    ax.set_yticklabels([f"K{k}: {nama[k]} (n={ukuran[k]})" for k in Z.index], fontsize=8)
    for i, k in enumerate(Z.index):
        menonjol = {f for f, _ in ciri_per_klaster[k]}
        for j, f in enumerate(FITUR):
            v = Z.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * vmax else "black")
            if f in menonjol:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                       edgecolor="black", lw=2))
    plt.title("Profil klaster (kotak tebal = ciri menonjol, |z| ≥ 0,5)")
    plt.tight_layout()
    plt.savefig(OUT / "interpretasi_heatmap.png", dpi=DPI)
    plt.close()


def main():
    OUT.mkdir(exist_ok=True)
    final, labels, asli = muat()
    n = len(final)
    Z = profil_z(final, labels)
    ukuran = pd.Series(labels).value_counts().sort_index()
    K = len(Z)

    # pengecekan silang dengan profil dari perbandingan.py (jika ada)
    f_profil = DIR / "algoritma_terbaik_profil.csv"
    if f_profil.exists():
        p = pd.read_csv(f_profil, index_col="klaster")
        assert np.allclose(p[FITUR].values, Z.values, atol=1e-3), \
            "Profil dari algoritma_terbaik_profil.csv tidak cocok dengan hitung ulang"
        assert (p["jumlah_lagu"].values == ukuran.values).all()
        print("Cek silang dengan algoritma_terbaik_profil.csv: cocok")
    else:
        print("PERINGATAN: algoritma_terbaik_profil.csv tidak ada; cek silang dilewati")

    # langkah 1 & 2
    ciri = {k: ciri_menonjol(Z.loc[k]) for k in Z.index}
    nama = {k: beri_nama(k, ciri[k]) for k in Z.index}
    tabel = pd.DataFrame({
        "klaster": Z.index,
        "nama_playlist": [nama[k] for k in Z.index],
        "ciri_menonjol": [format_ciri(ciri[k]) for k in Z.index],
        "jumlah_lagu": ukuran.values,
        "persen_lagu": (100 * ukuran.values / n).round(2),
    })
    tabel.to_csv(OUT / "interpretasi_klaster.csv", index=False)

    # langkah 3: nilai asli
    nilai_asli = asli[FITUR].groupby(labels).mean()
    nilai_asli.insert(0, "jumlah_lagu", ukuran.values)
    nilai_asli["duration_menit"] = nilai_asli["duration_ms"] / 60000
    nilai_asli.index.name = "klaster"
    nilai_asli.to_csv(OUT / "interpretasi_nilai_asli.csv", float_format="%.4f")

    gambar_heatmap(Z, nama, ukuran, ciri)

    # daftar lagu: semua lagu + per klaster (metadata + fitur asli)
    daftar = asli[[ID_COL] + META + FITUR].copy()
    daftar.insert(1, "klaster", labels)
    daftar.insert(2, "nama_playlist", [nama[k] for k in labels])
    daftar = daftar.sort_values(["klaster", "popularity"], ascending=[True, False])
    daftar.to_csv(OUT / "interpretasi_daftar_lagu.csv", index=False, encoding="utf-8-sig")
    (OUT / "lagu_per_klaster").mkdir(exist_ok=True)
    for k in Z.index:
        daftar[daftar["klaster"] == k].to_csv(
            OUT / "lagu_per_klaster" / f"klaster_{k}.csv", index=False, encoding="utf-8-sig")

    # langkah 4: uji kewajaran
    uji = []
    nama_ganda = [v for v in set(nama.values()) if list(nama.values()).count(v) > 1]
    uji.append(("Semua nama klaster berbeda", not nama_ganda,
                "" if not nama_ganda else f"nama ganda: {nama_ganda}"))
    tanpa_ciri = [k for k in Z.index if not ciri[k]]
    uji.append(("Tiap klaster punya minimal satu ciri menonjol", not tanpa_ciri,
                "" if not tanpa_ciri else f"tanpa ciri: {tanpa_ciri}"))
    jarak = {(a, b): float(np.linalg.norm(Z.loc[a].values - Z.loc[b].values))
             for a, b in combinations(Z.index, 2)}
    mirip = {p: d for p, d in jarak.items() if d < AMBANG_JARAK_MIRIP}
    uji.append((f"Tidak ada pasangan klaster dengan jarak profil < {AMBANG_JARAK_MIRIP}",
                not mirip,
                "" if not mirip else "pasangan mirip: " + ", ".join(
                    f"K{a}-K{b} ({d:.2f})" for (a, b), d in mirip.items())))
    terdekat = min(jarak, key=jarak.get)

    # langkah 5: catatan batas
    sil = float(silhouette_score(final[FITUR], labels))

    # ringkasan teks
    baris = [f"INTERPRETASI KLASTER (K={K}, {n} lagu)", "=" * 60, ""]
    for k in Z.index:
        a = nilai_asli.loc[k]
        baris += [
            f"Klaster {k}: {nama[k]}",
            f"  Ukuran      : {ukuran[k]} lagu ({100 * ukuran[k] / n:.1f}%)",
            f"  Ciri        : {format_ciri(ciri[k])}",
            f"  Nilai asli  : energy={a['energy']:.2f}, danceability={a['danceability']:.2f}, "
            f"valence={a['valence']:.2f}, acousticness={a['acousticness']:.2f}, "
            f"tempo={a['tempo']:.0f} BPM, durasi={a['duration_menit']:.1f} menit",
            "",
        ]
    baris += ["UJI KEWAJARAN", "-" * 60]
    for judul, lolos, ket in uji:
        baris.append(f"[{'LOLOS' if lolos else 'PERLU DICEK'}] {judul}" + (f" - {ket}" if ket else ""))
    baris.append(f"Pasangan klaster paling mirip: K{terdekat[0]} dan K{terdekat[1]} "
                 f"(jarak profil {jarak[terdekat]:.2f})")
    baris += ["", "CATATAN BATAS", "-" * 60,
              f"Silhouette klaster ini {sil:.3f}: klaster saling tumpang tindih pada ruang fitur,",
              "sehingga satu lagu bisa cocok di lebih dari satu playlist. Nama klaster menggambarkan",
              "kecenderungan rata-rata, bukan batas tegas. Nilai z = selisih terhadap rata-rata semua",
              "lagu dalam satuan simpangan baku (data sudah Yeo-Johnson + z-score)."]
    (OUT / "interpretasi_ringkasan.txt").write_text("\n".join(baris) + "\n", encoding="utf-8")

    print("\n".join(baris))

    # verifikasi output
    wajib = ["interpretasi_klaster.csv", "interpretasi_nilai_asli.csv",
             "interpretasi_heatmap.png", "interpretasi_ringkasan.txt",
             "interpretasi_daftar_lagu.csv"] + [f"lagu_per_klaster/klaster_{k}.csv" for k in Z.index]
    hilang = [f for f in wajib if not (OUT / f).exists()]
    assert not hilang, f"Output belum terbentuk: {hilang}"
    assert tabel["jumlah_lagu"].sum() == n and len(tabel) == K
    assert len(daftar) == n and daftar[ID_COL].is_unique
    for k in Z.index:
        assert len(pd.read_csv(OUT / "lagu_per_klaster" / f"klaster_{k}.csv")) == ukuran[k]
    print(f"\nSelesai. Output tersimpan di: {OUT}")


if __name__ == "__main__":
    main()
