"""Perbandingan 4 algoritma clustering lagu Spotify (Data Mining).
Jalankan: python perbandingan.py

Letakkan di satu folder bersama:
  dataset_final_10ribu.csv
  kmeans_evaluasi.csv, kmeans_label.csv
  hierarchical_evaluasi.csv, hierarchical_label.csv
  gmm_evaluasi.csv, gmm_label.csv
  dbscan_evaluasi.csv, dbscan_label.csv

Logika:
  1. K yang dibandingkan = K terbaik tiap algoritma (dibaca otomatis dari file label),
     misalnya {2, 6, 10}.
  2. K-Means, GMM (kovarians full), Hierarchical (ward) dibandingkan pada SETIAP K tsb:
     peringkat per metrik (Silhouette naik, DB turun, CH naik) -> rata-rata per K
     -> rata-rata antar K -> algoritma terbaik.
  3. DBSCAN dilaporkan terpisah (jumlah klaster tidak bisa diatur; noise = klaster -1).

Output (folder hasil/): perbandingan_per_k.csv, perbandingan_peringkat.csv,
  perbandingan_dbscan.csv, perbandingan_metrik.png, perbandingan_peringkat.png,
  perbandingan_pca.png, algoritma_terbaik_label.csv, algoritma_terbaik_profil.csv,
  algoritma_terbaik_pca.png, algoritma_terbaik_profil.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

SEED = 42
DPI = 300
DIR = Path(__file__).resolve().parent
OUT = DIR / "hasil"
ID_COL = "track_id"
DATA = "dataset_final_10ribu.csv"
ALGO = ["K-Means", "GMM", "Hierarchical"]  # DBSCAN dipisah
FILE_PREFIX = {"K-Means": "kmeans", "GMM": "gmm", "Hierarchical": "hierarchical",
               "DBSCAN": "dbscan"}
METRIK = [("silhouette", "Silhouette", True),
          ("davies_bouldin", "Davies-Bouldin", False),
          ("calinski_harabasz", "Calinski-Harabasz", True)]  # (kolom, judul, makin besar makin baik)
WARNA = {"K-Means": "tab:blue", "GMM": "tab:orange", "Hierarchical": "tab:green",
         "DBSCAN": "tab:red"}


# ---------------------------------------------------------------- muat data
def muat_data():
    df = pd.read_csv(DIR / DATA)
    ids = df[ID_COL]
    X = df.drop(columns=[ID_COL])
    assert X.shape == (10000, 10), f"Bentuk data tak terduga: {X.shape}"
    return ids, X


def muat_label(algo, ids):
    lab = pd.read_csv(DIR / f"{FILE_PREFIX[algo]}_label.csv")
    assert list(lab.columns) == [ID_COL, "label"], f"Kolom label {algo} salah"
    assert (lab[ID_COL].values == ids.values).all(), f"Urutan track_id {algo} beda dari dataset"
    return lab["label"].to_numpy()


def muat_evaluasi(algo):
    """Evaluasi K=2..10 untuk satu algoritma (GMM: full, Hierarchical: ward)."""
    ev = pd.read_csv(DIR / f"{FILE_PREFIX[algo]}_evaluasi.csv")
    if algo == "GMM":
        ev = ev[ev["parameter"].str.contains("kovarians=full")]
    elif algo == "Hierarchical":
        ev = ev[ev["parameter"].str.contains("linkage=ward")]
    ev = ev.sort_values("jumlah_klaster").reset_index(drop=True)
    assert len(ev) == 9 and list(ev["jumlah_klaster"]) == list(range(2, 11)), \
        f"Evaluasi {algo} harus berisi K=2..10 (satu baris per K)"
    return ev


def hitung_metrik(X, labels):
    return (silhouette_score(X, labels), davies_bouldin_score(X, labels),
            calinski_harabasz_score(X, labels))


# ---------------------------------------------------------------- perbandingan
def tabel_per_k(evaluasi, k_list):
    rows = []
    for k in k_list:
        sub = []
        for a in ALGO:
            r = evaluasi[a][evaluasi[a]["jumlah_klaster"] == k].iloc[0]
            sub.append({"K": k, "algoritma": a, "silhouette": r["silhouette"],
                        "davies_bouldin": r["davies_bouldin"],
                        "calinski_harabasz": r["calinski_harabasz"]})
        sub = pd.DataFrame(sub)
        for kol, _, naik in METRIK:
            sub[f"peringkat_{kol}"] = sub[kol].rank(ascending=not naik, method="average")
        sub["rata_peringkat_K"] = sub[[f"peringkat_{m[0]}" for m in METRIK]].mean(axis=1)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def tabel_peringkat(per_k, k_list):
    pivot = per_k.pivot(index="algoritma", columns="K", values="rata_peringkat_K")
    pivot = pivot.loc[ALGO, k_list]
    pivot.columns = [f"rata_peringkat_K{k}" for k in k_list]
    pivot["rata_peringkat_total"] = pivot.mean(axis=1)
    pivot["peringkat_akhir"] = pivot["rata_peringkat_total"].rank(method="min").astype(int)
    return pivot.reset_index().sort_values("rata_peringkat_total").reset_index(drop=True)


def tabel_dbscan(X, labels):
    """Metrik DBSCAN (noise = klaster -1) dihitung ulang dari label + konfigurasi terpilih."""
    ev = pd.read_csv(DIR / "dbscan_evaluasi.csv")
    kand = ev[(ev["jumlah_klaster"] >= 2) & ev["silhouette"].notna()]
    best = kand.sort_values("silhouette", ascending=False).iloc[0]
    sil, dbi, chi = hitung_metrik(X, labels)
    n_noise = int((labels == -1).sum())
    n_klaster = len(set(labels)) - (1 if -1 in labels else 0)
    assert abs(sil - best["silhouette"]) < 1e-6, "Label DBSCAN tak cocok dengan evaluasi"
    ukuran = {int(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()}
    return pd.DataFrame([{
        "algoritma": "DBSCAN", "parameter": best["parameter"],
        "jumlah_klaster": n_klaster, "jumlah_noise": n_noise,
        "persen_noise": round(100 * n_noise / len(labels), 2),
        "silhouette": sil, "davies_bouldin": dbi, "calinski_harabasz": chi,
        "ukuran_klaster": str(ukuran),
        "catatan": "Metrik menyertakan noise sebagai klaster -1; tidak diperingkat bersama 3 algoritma lain",
    }])


# ---------------------------------------------------------------- gambar
def simpan(nama):
    plt.tight_layout()
    plt.savefig(OUT / nama, dpi=DPI)
    plt.close()


def gambar_metrik(evaluasi, k_list):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (kol, judul, naik) in zip(axes, METRIK):
        for a in ALGO:
            ev = evaluasi[a][evaluasi[a]["jumlah_klaster"].isin(k_list)]
            ax.plot(ev["jumlah_klaster"], ev[kol], "o-", markersize=5, color=WARNA[a], label=a)
        ax.set_title(f"{judul} ({'↑' if naik else '↓'} lebih baik)")
        ax.set_xlabel("Jumlah klaster (K)")
        ax.set_xticks(k_list)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Metrik pada K yang dibandingkan (GMM full, Hierarchical ward)", fontsize=10)
    simpan("perbandingan_metrik.png")


def gambar_peringkat(peringkat):
    plt.figure(figsize=(6.5, 4.5))
    urut = peringkat.sort_values("rata_peringkat_total")
    plt.bar(urut["algoritma"], urut["rata_peringkat_total"],
            color=[WARNA[a] for a in urut["algoritma"]])
    for i, v in enumerate(urut["rata_peringkat_total"]):
        plt.text(i, v + 0.03, f"{v:.2f}", ha="center")
    plt.ylabel("Rata-rata peringkat (1 = terbaik)")
    plt.title("Rata-rata peringkat antar K (lebih kecil lebih baik)")
    plt.ylim(0, 3.3)
    plt.grid(axis="y", alpha=0.3)
    simpan("perbandingan_peringkat.png")


def _scatter_pca(ax, Z, labels, judul, centroid=True, ev=None):
    ids_klaster = sorted(l for l in set(labels) if l != -1)
    cmap = plt.get_cmap("tab10") if len(ids_klaster) <= 10 else plt.get_cmap("tab20")
    cent = []
    for i, l in enumerate(ids_klaster):
        m = labels == l
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.5, color=cmap(i % cmap.N), label=str(l))
        cent.append(Z[m].mean(axis=0))
    if -1 in labels:
        m = labels == -1
        ax.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.3, color="#bdbdbd", label="-1 (noise)")
    if centroid and cent:
        cent = np.vstack(cent)
        ax.scatter(cent[:, 0], cent[:, 1], marker="X", s=140, c="black",
                   edgecolors="white", zorder=5, label="Pusat klaster")
    ax.set_title(judul, fontsize=10)
    if ev is not None:
        ax.set_xlabel(f"PC1 ({ev[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({ev[1]:.1f}%)")
    ax.grid(alpha=0.3)


def gambar_pca_semua(Z, ev, semua_label):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, a in zip(axes.ravel(), ["K-Means", "GMM", "Hierarchical", "DBSCAN"]):
        lab = semua_label[a]
        k = len(set(lab)) - (1 if -1 in lab else 0)
        _scatter_pca(ax, Z, lab, f"{a} (K={k})", ev=ev)
        ax.legend(fontsize=6, ncol=2, title="Klaster", title_fontsize=7)
    fig.suptitle("Proyeksi PCA 2D tiap algoritma pada K terbaiknya sendiri", fontsize=11)
    simpan("perbandingan_pca.png")


def gambar_pca_terbaik(Z, ev, labels, nama):
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    k = len(set(labels))
    _scatter_pca(ax, Z, labels, f"Proyeksi PCA 2D - {nama} (K={k}, algoritma terbaik)", ev=ev)
    ax.legend(title="Klaster", fontsize=8, ncol=2)
    simpan("algoritma_terbaik_pca.png")


def profil_terbaik(X, labels, nama):
    prof = X.groupby(labels).mean()
    prof.index.name = "klaster"
    prof.insert(0, "jumlah_lagu", pd.Series(labels).value_counts().sort_index().values)
    prof.to_csv(OUT / "algoritma_terbaik_profil.csv", float_format="%.4f")

    feat = prof.drop(columns="jumlah_lagu")
    plt.figure(figsize=(11, 0.6 * len(feat) + 2.5))
    plt.imshow(feat.values, cmap="viridis", aspect="auto")
    plt.colorbar(label="Rata-rata nilai fitur (terstandarisasi)")
    plt.xticks(range(feat.shape[1]), feat.columns, rotation=45, ha="right")
    plt.yticks(range(len(feat)),
               [f"Klaster {i} (n={n})" for i, n in zip(feat.index, prof["jumlah_lagu"])])
    mid = (feat.values.max() + feat.values.min()) / 2
    for i in range(feat.shape[0]):
        for j in range(feat.shape[1]):
            v = feat.values[i, j]
            plt.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if v < mid else "black")
    plt.title(f"Profil Klaster {nama} - Rata-rata Fitur Audio")
    simpan("algoritma_terbaik_profil.png")


# ---------------------------------------------------------------- verifikasi
def verifikasi(per_k, peringkat, k_list, X):
    assert len(per_k) == len(ALGO) * len(k_list)
    for kol, _, _ in METRIK:
        # peringkat tiap K harus berjumlah 1+2+3 = 6
        assert (per_k.groupby("K")[f"peringkat_{kol}"].sum() == 6).all()
    assert np.isclose(peringkat["rata_peringkat_total"].sum(), 6.0, atol=1e-9)
    wajib = ["perbandingan_per_k.csv", "perbandingan_peringkat.csv", "perbandingan_dbscan.csv",
             "perbandingan_metrik.png", "perbandingan_peringkat.png", "perbandingan_pca.png",
             "algoritma_terbaik_label.csv", "algoritma_terbaik_profil.csv",
             "algoritma_terbaik_pca.png", "algoritma_terbaik_profil.png"]
    hilang = [f for f in wajib if not (OUT / f).exists()]
    assert not hilang, f"File output belum terbentuk: {hilang}"
    lab = pd.read_csv(OUT / "algoritma_terbaik_label.csv")
    assert lab.shape == (len(X), 2) and list(lab.columns) == [ID_COL, "label"]


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    ids, X = muat_data()
    print(f"Data: {X.shape[0]} baris, {X.shape[1]} fitur\n")

    semua_label = {a: muat_label(a, ids) for a in FILE_PREFIX}
    evaluasi = {a: muat_evaluasi(a) for a in ALGO}

    # K terbaik tiap algoritma (dari label) -> himpunan K yang dibandingkan
    k_terbaik = {a: len(set(semua_label[a])) for a in ALGO}
    k_list = sorted(set(k_terbaik.values()))
    print("K terbaik tiap algoritma :", k_terbaik)
    print("K yang dibandingkan      :", k_list, "\n")

    # cek konsistensi: metrik di CSV evaluasi = metrik hitung ulang dari label
    for a in ALGO:
        k = k_terbaik[a]
        r = evaluasi[a][evaluasi[a]["jumlah_klaster"] == k].iloc[0]
        s, d, c = hitung_metrik(X, semua_label[a])
        assert abs(s - r["silhouette"]) < 1e-6 and abs(d - r["davies_bouldin"]) < 1e-6 \
            and abs(c - r["calinski_harabasz"]) < 1e-4, f"Label {a} tidak cocok dengan evaluasi.csv"

    per_k = tabel_per_k(evaluasi, k_list)
    peringkat = tabel_peringkat(per_k, k_list)
    dbscan = tabel_dbscan(X, semua_label["DBSCAN"])

    per_k.to_csv(OUT / "perbandingan_per_k.csv", index=False, float_format="%.6f")
    peringkat.to_csv(OUT / "perbandingan_peringkat.csv", index=False, float_format="%.4f")
    dbscan.to_csv(OUT / "perbandingan_dbscan.csv", index=False, float_format="%.6f")

    print("=== METRIK & PERINGKAT PER K ===")
    for k in k_list:
        sub = per_k[per_k["K"] == k]
        print(f"\nK={k}")
        print(sub[["algoritma", "silhouette", "davies_bouldin", "calinski_harabasz",
                   "rata_peringkat_K"]].round(4).to_string(index=False))
    print("\n=== RATA-RATA PERINGKAT ANTAR K ===")
    print(peringkat.round(3).to_string(index=False))

    pemenang = peringkat.iloc[0]["algoritma"]
    skor = peringkat["rata_peringkat_total"].round(6).tolist()
    if len(skor) > 1 and skor[0] == skor[1]:
        print("\nPERHATIAN: nilai teratas seri; pemenang diambil berdasarkan urutan tabel.")
    print(f"\nALGORITMA TERBAIK: {pemenang} (K={k_terbaik[pemenang]})")
    print("\n=== DBSCAN (dilaporkan terpisah) ===")
    print(dbscan.drop(columns=["catatan"]).round(4).to_string(index=False))

    # output algoritma terbaik
    lab_menang = semua_label[pemenang]
    pd.DataFrame({ID_COL: ids, "label": lab_menang}).to_csv(
        OUT / "algoritma_terbaik_label.csv", index=False)
    profil_terbaik(X, lab_menang, pemenang)

    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X.to_numpy())
    ev = pca.explained_variance_ratio_ * 100
    gambar_metrik(evaluasi, k_list)
    gambar_peringkat(peringkat)
    gambar_pca_semua(Z, ev, semua_label)
    gambar_pca_terbaik(Z, ev, lab_menang, pemenang)

    verifikasi(per_k, peringkat, k_list, X)
    print(f"\nSelesai. 10 file output tersimpan di: {OUT}")


if __name__ == "__main__":
    main()
