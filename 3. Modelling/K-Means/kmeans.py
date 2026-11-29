"""K-Means clustering lagu Spotify (Data Mining). Jalankan: python kmeans.py

Input : dataset_final_10ribu.csv (track_id + 10 fitur audio numerik, sudah preprocessing)
Output: kmeans_evaluasi.csv, kmeans_label.csv, kmeans_profil_klaster.csv,
        kmeans_elbow.png, kmeans_evaluasi_metrik.png, kmeans_pca.png, kmeans_profil_klaster.png
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # tanpa GUI, aman dijalankan di server/terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

SEED = 42
K_RANGE = range(2, 11)  # 2..10 inklusif
INIT, N_INIT = "k-means++", 10
DPI = 300
DIR = Path(__file__).resolve().parent
ID_COL = "track_id"


def load_data(path):
    df = pd.read_csv(path)
    assert ID_COL in df.columns, f"Kolom {ID_COL} tidak ditemukan"
    X = df.drop(columns=[ID_COL])
    assert X.shape[1] == 10, f"Diharapkan 10 fitur, ditemukan {X.shape[1]}"
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes), "Ada fitur non-numerik"
    assert not X.isna().any().any(), "Ada nilai kosong pada fitur"
    return df[ID_COL], X


def run_experiments(X):
    """Fit K-Means untuk tiap K; kembalikan tabel evaluasi, inertia, dan model per K."""
    rows, inertia, models = [], {}, {}
    for k in K_RANGE:
        model = KMeans(n_clusters=k, init=INIT, n_init=N_INIT, random_state=SEED)
        t0 = time.perf_counter()
        labels = model.fit_predict(X)  # hanya waktu pelatihan
        waktu = time.perf_counter() - t0
        rows.append({
            "algoritma": "K-Means",
            "parameter": f"n_clusters={k}, init={INIT}, n_init={N_INIT}",
            "jumlah_klaster": k,
            "silhouette": silhouette_score(X, labels),
            "davies_bouldin": davies_bouldin_score(X, labels),
            "calinski_harabasz": calinski_harabasz_score(X, labels),
            "waktu_detik": waktu,
        })
        inertia[k], models[k] = model.inertia_, model
        print(f"K={k:>2} | sil={rows[-1]['silhouette']:.4f} | "
              f"DB={rows[-1]['davies_bouldin']:.4f} | CH={rows[-1]['calinski_harabasz']:.1f} | "
              f"{waktu:.3f}s")
    return pd.DataFrame(rows), inertia, models


def elbow_k(inertia):
    """Titik siku: K dengan jarak terjauh dari garis lurus K=2 -> K=10 (ruang ternormalisasi)."""
    ks = np.array(list(inertia))
    w = np.array(list(inertia.values()))
    xn = (ks - ks.min()) / (ks.max() - ks.min())
    yn = (w - w.min()) / (w.max() - w.min())
    return int(ks[np.argmax((1 - xn) - yn)])  # garis turun dari (0,1) ke (1,0)


def report_best_k(ev, inertia, k):
    """K terbaik = titik siku Elbow; cetak Inertia dan ketiga metrik pada K tersebut."""
    r = ev[ev.jumlah_klaster == k].iloc[0]
    print("\n=== PEMILIHAN K TERBAIK (titik siku Elbow) ===")
    print(f"K terpilih        : {k}")
    print(f"Inertia (WCSS)    : {inertia[k]:.4f}")
    print(f"Silhouette        : {r['silhouette']:.4f}")
    print(f"Davies-Bouldin    : {r['davies_bouldin']:.4f}")
    print(f"Calinski-Harabasz : {r['calinski_harabasz']:.2f}")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(DIR / name, dpi=DPI)
    plt.close()


def plot_elbow(inertia, k_best):
    ks = list(inertia)
    plt.figure(figsize=(7, 4.5))
    plt.plot(ks, list(inertia.values()), "o-", color="tab:blue")
    plt.axvline(k_best, ls="--", color="tab:red", label=f"Titik siku / K terpilih = {k_best}")
    plt.scatter([k_best], [inertia[k_best]], s=140, color="tab:red", zorder=3)
    plt.xlabel("Jumlah klaster (K)"); plt.ylabel("Inertia (WCSS)")
    plt.title("Elbow Method - K-Means"); plt.xticks(ks); plt.grid(alpha=.3); plt.legend()
    save_fig("kmeans_elbow.png")


def plot_metrics(ev):
    """Tiga subplot sejajar: Silhouette, Davies-Bouldin, Calinski-Harabasz terhadap K (tanpa penanda)."""
    specs = [("silhouette", "Silhouette (↑ lebih baik)"),
             ("davies_bouldin", "Davies-Bouldin (↓ lebih baik)"),
             ("calinski_harabasz", "Calinski-Harabasz (↑ lebih baik)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (col, title) in zip(axes, specs):
        ax.plot(ev.jumlah_klaster, ev[col], "o-")
        ax.set_title(title); ax.set_xlabel("Jumlah klaster (K)")
        ax.set_xticks(list(K_RANGE)); ax.grid(alpha=.3)
    save_fig("kmeans_evaluasi_metrik.png")


def plot_pca(X, model, k):
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X.to_numpy())
    C = pca.transform(model.cluster_centers_)
    ev = pca.explained_variance_ratio_ * 100
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=model.labels_, cmap="tab10", s=6, alpha=.5)
    plt.scatter(C[:, 0], C[:, 1], c="black", marker="X", s=200, edgecolors="white")
    plt.xlabel(f"PC1 ({ev[0]:.2f}% explained variance)")
    plt.ylabel(f"PC2 ({ev[1]:.2f}% explained variance)")
    plt.title(f"Proyeksi PCA 2D - K-Means (K={k})")
    h, l = sc.legend_elements()
    h.append(plt.Line2D([], [], c="black", marker="X", ls="", markersize=10))
    plt.legend(h, l + ["Centroid"], title="Klaster", fontsize=8); plt.grid(alpha=.3)
    save_fig("kmeans_pca.png")


def profile_clusters(X, labels):
    prof = X.groupby(labels).mean()
    prof.index.name = "klaster"
    prof.insert(0, "jumlah_lagu", pd.Series(labels).value_counts().sort_index().values)
    prof.to_csv(DIR / "kmeans_profil_klaster.csv", float_format="%.4f")
    feat = prof.drop(columns="jumlah_lagu")
    plt.figure(figsize=(11, 0.6 * len(feat) + 2.5))
    plt.imshow(feat.values, cmap="viridis", aspect="auto")
    plt.colorbar(label="Rata-rata nilai fitur")
    plt.xticks(range(feat.shape[1]), feat.columns, rotation=45, ha="right")
    plt.yticks(range(len(feat)), [f"Klaster {i} (n={n})" for i, n in zip(feat.index, prof.jumlah_lagu)])
    mid = (feat.values.max() + feat.values.min()) / 2
    for i in range(feat.shape[0]):
        for j in range(feat.shape[1]):
            v = feat.values[i, j]
            plt.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                     color="white" if v < mid else "black")
    plt.title("Profil Klaster - Rata-rata Fitur Audio")
    save_fig("kmeans_profil_klaster.png")


def main():
    ids, X = load_data(DIR / "dataset_final_10ribu.csv")
    print(f"Data: {X.shape[0]} baris, fitur: {list(X.columns)}\n")

    ev, inertia, models = run_experiments(X)
    k_best = elbow_k(inertia)
    report_best_k(ev, inertia, k_best)

    ev.to_csv(DIR / "kmeans_evaluasi.csv", index=False,
              columns=["algoritma", "parameter", "jumlah_klaster", "silhouette",
                       "davies_bouldin", "calinski_harabasz", "waktu_detik"])
    model = models[k_best]
    pd.DataFrame({ID_COL: ids, "label": model.labels_}).to_csv(DIR / "kmeans_label.csv", index=False)

    plot_elbow(inertia, k_best)
    plot_metrics(ev)
    plot_pca(X, model, k_best)
    profile_clusters(X, model.labels_)
    print("\nSelesai. Semua output tersimpan di:", DIR)


if __name__ == "__main__":
    main()