"""Hierarchical Agglomerative Clustering lagu Spotify (Data Mining - Revisi).
Jalankan: python hierarchical.py

Input : dataset_final_10ribu.csv (track_id + 10 fitur audio numerik, sudah preprocessing)
Output: hierarchical_evaluasi.csv, hierarchical_label.csv, hierarchical_profil_klaster.csv,
        hierarchical_dendrogram.png, hierarchical_evaluasi_metrik.png,
        hierarchical_pca.png, hierarchical_profil_klaster.png
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # tanpa GUI, aman dijalankan di server/terminal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (calinski_harabasz_score, davies_bouldin_score,
                             silhouette_score)

SEED = 42
K_RANGE = range(2, 11)  # 2..10 inklusif
LINKAGES = ["ward", "complete", "average", "single"]
PRIMARY_LINKAGE = "ward"  # linkage utama yang disepakati kelompok untuk perbandingan
METRIC = "euclidean"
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


def build_linkages_and_cpcc(X):
    """Hitung linkage matrix scipy & Cophenetic Correlation Coefficient (CPCC)."""
    X_np = X.to_numpy()
    dist_vec = pdist(X_np, metric=METRIC)
    linkage_matrices = {}
    cpcc_scores = {}

    print("=== VALIDASI STRUKTUR POHON (COPHENETIC CORRELATION) ===")
    for link in LINKAGES:
        Z = linkage(X_np, method=link, metric=METRIC)
        c, _ = cophenet(Z, dist_vec)
        linkage_matrices[link] = Z
        cpcc_scores[link] = float(c)
        print(f"Linkage={link:<8} | Cophenetic Correlation (CPCC) = {c:.4f}")
    print()
    return linkage_matrices, cpcc_scores


def run_experiments(X):
    """Fit Agglomerative Clustering untuk tiap kombinasi linkage x K (2..10);
    kembalikan tabel evaluasi (tanpa rata_peringkat) dan dictionary label."""
    rows, all_labels = [], {}
    for link in LINKAGES:
        for k in K_RANGE:
            model = AgglomerativeClustering(
                n_clusters=k,
                metric=METRIC,
                linkage=link,
            )
            t0 = time.perf_counter()
            labels = model.fit_predict(X)  # waktu pembentukan hierarki & pemotongan klaster
            waktu = time.perf_counter() - t0

            param_str = f"n_clusters={k}, linkage={link}, metric={METRIC}"
            rows.append({
                "algoritma": "Hierarchical",
                "parameter": param_str,
                "linkage": link,
                "jumlah_klaster": k,
                "silhouette": silhouette_score(X, labels),
                "davies_bouldin": davies_bouldin_score(X, labels),
                "calinski_harabasz": calinski_harabasz_score(X, labels),
                "waktu_detik": waktu,
            })
            all_labels[(link, k)] = labels
            print(f"linkage={link:<8} | K={k:>2} | sil={rows[-1]['silhouette']:.4f} | "
                  f"DB={rows[-1]['davies_bouldin']:.4f} | CH={rows[-1]['calinski_harabasz']:.1f} | "
                  f"{waktu:.3f}s")
    return pd.DataFrame(rows), all_labels


def pick_best_k_dendrogram(Z, link_name):
    """Pilih K terbaik (dalam K_RANGE 2..10) berdasarkan lonjakan jarak penggabungan
    terbesar (largest merge distance jump) pada dendrogram.
    Saat pemotongan menghasilkan k klaster, transisi terjadi dari jarak merge ke-(N-k)
    ke jarak merge ke-(N-k+1), dengan lonjakan delta = d_{k-1} - d_k.
    """
    jumps = {}
    for k in K_RANGE:
        d_prev = Z[-(k - 1), 2]  # jarak saat digabung menjadi k-1 klaster
        d_curr = Z[-k, 2]        # jarak saat digabung menjadi k klaster
        jumps[k] = float(d_prev - d_curr)

    best_k = max(jumps, key=jumps.get)

    print(f"\n=== PEMILIHAN K TERBAIK DARI DENDROGRAM ({link_name.upper()}) ===")
    for k in K_RANGE:
        marker = "  <-- TERPILIH (lonjakan terbesar)" if k == best_k else ""
        print(f"K={k:>2} | jarak_merge={Z[-k, 2]:>7.3f} -> {Z[-(k-1), 2]:>7.3f} | "
              f"lonjakan (delta) = {jumps[k]:>7.3f}{marker}")
    return best_k, jumps


def save_fig(name):
    plt.tight_layout()
    plt.savefig(DIR / name, dpi=DPI)
    plt.close()


def plot_dendrogram(Z, link_name, k_best):
    """Plot dendrogram terpotong (top 30 merge terakhir) + garis cut-off K terbaik."""
    cut_height = 0.5 * (Z[-k_best, 2] + Z[-(k_best - 1), 2])

    plt.figure(figsize=(11, 5.2))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=45,
        leaf_font_size=8,
        show_contracted=True,
        color_threshold=cut_height,
    )
    plt.axhline(
        y=cut_height,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label=f"Batas potong K={k_best} (jarak={cut_height:.2f})",
    )
    plt.xlabel("Indeks Sampel / Ukuran Sub-klaster dalam Kurung")
    plt.ylabel(f"Jarak Penggabungan ({link_name.capitalize()} Linkage)")
    plt.title(f"Dendrogram Hierarchical Clustering (Linkage={link_name.capitalize()}, Cut K={k_best})")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    save_fig("hierarchical_dendrogram.png")


def plot_metrics(ev):
    """Plot kurva evaluasi kosongan (tanpa penanda/lingkaran K terbaik) agar seragam antar algoritma."""
    specs = [
        ("silhouette", "Silhouette (↑ lebih baik)"),
        ("davies_bouldin", "Davies-Bouldin (↓ lebih baik)"),
        ("calinski_harabasz", "Calinski-Harabasz (↑ lebih baik)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    for ax, (col, title) in zip(axes, specs):
        for link in LINKAGES:
            sub = ev[ev.linkage == link].sort_values("jumlah_klaster")
            ax.plot(sub.jumlah_klaster, sub[col], "o-", markersize=4, label=link)
        ax.set_title(title)
        ax.set_xlabel("Jumlah klaster (K)")
        ax.set_xticks(list(K_RANGE))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_fig("hierarchical_evaluasi_metrik.png")


def plot_pca(X, labels, link_name, k_best):
    """Proyeksi PCA 2D dengan penanda pusat rata-rata tiap klaster."""
    pca = PCA(n_components=2, random_state=SEED)
    Z = pca.fit_transform(X.to_numpy())
    ev = pca.explained_variance_ratio_ * 100

    centers = np.vstack([X.to_numpy()[labels == c].mean(axis=0) for c in range(k_best)])
    C_pca = pca.transform(centers)

    plt.figure(figsize=(8, 6))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=6, alpha=0.5)
    plt.scatter(C_pca[:, 0], C_pca[:, 1], c="black", marker="X", s=200, edgecolors="white")
    plt.xlabel(f"PC1 ({ev[0]:.2f}% explained variance)")
    plt.ylabel(f"PC2 ({ev[1]:.2f}% explained variance)")
    plt.title(f"Proyeksi PCA 2D - Hierarchical ({link_name.capitalize()}, K={k_best})")
    h, l = sc.legend_elements()
    h.append(plt.Line2D([], [], c="black", marker="X", ls="", markersize=10))
    plt.legend(h, l + ["Pusat Klaster"], title="Klaster", fontsize=8)
    plt.grid(alpha=0.3)
    save_fig("hierarchical_pca.png")


def profile_clusters(X, labels):
    prof = X.groupby(labels).mean()
    prof.index.name = "klaster"
    prof.insert(0, "jumlah_lagu", pd.Series(labels).value_counts().sort_index().values)
    prof.to_csv(DIR / "hierarchical_profil_klaster.csv", float_format="%.4f")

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
            plt.text(
                j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if v < mid else "black",
            )
    plt.title("Profil Klaster Hierarchical - Rata-rata Fitur Audio")
    save_fig("hierarchical_profil_klaster.png")


def main():
    ids, X = load_data(DIR / "dataset_final_10ribu.csv")
    print(f"Data: {X.shape[0]} baris, fitur: {list(X.columns)}\n")

    linkage_matrices, _ = build_linkages_and_cpcc(X)
    ev, all_labels = run_experiments(X)

    # Pilih K terbaik dari dendrogram linkage utama (ward)
    k_best, _ = pick_best_k_dendrogram(linkage_matrices[PRIMARY_LINKAGE], PRIMARY_LINKAGE)

    # Simpan evaluasi lengkap (4 linkage x K=2..10) tanpa kolom rata_peringkat
    ev.to_csv(
        DIR / "hierarchical_evaluasi.csv",
        index=False,
        columns=[
            "algoritma", "parameter", "jumlah_klaster", "silhouette",
            "davies_bouldin", "calinski_harabasz", "waktu_detik",
        ],
    )

    best_labels = all_labels[(PRIMARY_LINKAGE, k_best)]
    pd.DataFrame({ID_COL: ids, "label": best_labels}).to_csv(
        DIR / "hierarchical_label.csv", index=False
    )

    plot_dendrogram(linkage_matrices[PRIMARY_LINKAGE], PRIMARY_LINKAGE, k_best)
    plot_metrics(ev)
    plot_pca(X, best_labels, PRIMARY_LINKAGE, k_best)
    profile_clusters(X, best_labels)

    best_row = ev[(ev.linkage == PRIMARY_LINKAGE) & (ev.jumlah_klaster == k_best)].iloc[0]
    print(f"\nRingkasan Model Terpilih ({PRIMARY_LINKAGE}, K={k_best}):")
    print(f"Silhouette={best_row['silhouette']:.4f} | DB={best_row['davies_bouldin']:.4f} | "
          f"CH={best_row['calinski_harabasz']:.1f} | Waktu={best_row['waktu_detik']:.3f}s")
    print("Selesai. Semua output terbaru tersimpan di:", DIR)


if __name__ == "__main__":
    main()