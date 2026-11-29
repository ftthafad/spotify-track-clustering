import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# ==========================================
# 1. LOAD DATASET
# ==========================================
DATA_PATH = "dataset_final_10ribu.csv"
OUTPUT_DIR = "hasil_dbscan"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
feature_cols = [col for col in df.columns if col != "track_id"]
X = df[feature_cols].values  # Dataset sudah terstandarisasi (mean ~ 0, std ~ 1)

print(f"Dataset dimuat: {df.shape[0]} baris, {len(feature_cols)} fitur audio.")

# ==========================================
# 2. K-DISTANCE GRAPH PENDUKUNG (dbscan_k_distance.png)
# ==========================================
min_samples_list = [10, 15, 20, 25]

plt.figure(figsize=(8.5, 5.0))
for k in min_samples_list:
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X)
    dists, _ = nn.kneighbors(X)
    k_distances = np.sort(dists[:, -1])
    plt.plot(k_distances, linewidth=1.8, label=f"min_samples={k}")

plt.title("k-Distance Graph - DBSCAN", fontsize=12.5)
plt.xlabel("Indeks lagu (diurutkan berdasarkan jarak)", fontsize=11)
plt.ylabel("Jarak Euclidean ke tetangga ke-k", fontsize=11)
plt.ylim(0.6, 4.5)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=9.5, frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dbscan_k_distance.png"), dpi=300)
plt.close()

# ==========================================
# 3. GRID SEARCH & EVALUASI (dbscan_evaluasi.csv)
#    Metrik dihitung pada 100% data (noise -1 ikut sebagai klaster -1)
# ==========================================
eps_list = [1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.60]
hasil_evaluasi = []

for ms in min_samples_list:
    for eps in eps_list:
        t_start = time.perf_counter()
        model = DBSCAN(eps=eps, min_samples=ms, metric="euclidean")
        labels = model.fit_predict(X)
        waktu_detik = time.perf_counter() - t_start

        # Jumlah klaster tidak termasuk noise (-1)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int(np.sum(labels == -1))
        noise_pct = round((n_noise / len(labels)) * 100.0, 2)

        # Evaluasi hanya jika minimal 2 klaster (tidak termasuk noise),
        # namun perhitungan metrik menyertakan 100% titik data termasuk noise (-1)
        if n_clusters >= 2 and len(set(labels)) < len(X):
            sil = float(silhouette_score(X, labels))
            dbi = float(davies_bouldin_score(X, labels))
            chi = float(calinski_harabasz_score(X, labels))
        else:
            sil, dbi, chi = np.nan, np.nan, np.nan

        hasil_evaluasi.append({
            "algoritma": "DBSCAN",
            "parameter": f"eps={eps}, min_samples={ms}, metric=euclidean",
            "eps": eps,
            "min_samples": ms,
            "jumlah_klaster": n_clusters,
            "jumlah_noise": n_noise,
            "persen_noise": noise_pct,
            "silhouette": sil,
            "davies_bouldin": dbi,
            "calinski_harabasz": chi,
            "waktu_detik": waktu_detik,
        })

kolom_evaluasi = [
    "algoritma",
    "parameter",
    "eps",
    "min_samples",
    "jumlah_klaster",
    "jumlah_noise",
    "persen_noise",
    "silhouette",
    "davies_bouldin",
    "calinski_harabasz",
    "waktu_detik",
]
df_eval = pd.DataFrame(hasil_evaluasi)[kolom_evaluasi]
df_eval.to_csv(os.path.join(OUTPUT_DIR, "dbscan_evaluasi.csv"), index=False)

# ==========================================
# 4. PEMILIHAN MODEL TERBAIK DARI GRID SEARCH
#    Kriteria tunggal: Silhouette tertinggi dengan syarat >= 2 klaster (tanpa noise)
# ==========================================
kandidat = df_eval[
    (df_eval["jumlah_klaster"] >= 2) & (df_eval["silhouette"].notna())
]
best_row = kandidat.sort_values(by="silhouette", ascending=False).iloc[0]

best_eps = float(best_row["eps"])
best_ms = int(best_row["min_samples"])
best_n_clusters = int(best_row["jumlah_klaster"])

best_model = DBSCAN(eps=best_eps, min_samples=best_ms, metric="euclidean")
best_labels = best_model.fit_predict(X)

print("\n=== MODEL DBSCAN TERBAIK (SILHOUETTE TERTINGGI) ===")
print(f"Algoritma               : {best_row['algoritma']}")
print(f"Parameter               : {best_row['parameter']}")
print(f"eps                     : {best_eps}")
print(f"min_samples             : {best_ms}")
print(f"Jumlah Klaster          : {best_n_clusters}")
print(f"Jumlah Noise            : {int(best_row['jumlah_noise'])} ({best_row['persen_noise']:.2f}%)")
print(f"Silhouette              : {best_row['silhouette']:.4f}")
print(f"Davies-Bouldin          : {best_row['davies_bouldin']:.4f}")
print(f"Calinski-Harabasz       : {best_row['calinski_harabasz']:.4f}")
print(f"Waktu Eksekusi (detik)  : {best_row['waktu_detik']:.4f}")

# ==========================================
# 5. GRAFIK EVALUASI METRIK 1x3 (dbscan_evaluasi_metrik.png)
#    3 panel terhadap eps, satu garis per min_samples, tanpa lingkaran/penanda
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

for ms in min_samples_list:
    sub = df_eval[df_eval["min_samples"] == ms].dropna(subset=["silhouette"])
    axes[0].plot(sub["eps"], sub["silhouette"], linewidth=1.8, label=f"min_samples={ms}")
    axes[1].plot(sub["eps"], sub["davies_bouldin"], linewidth=1.8, label=f"min_samples={ms}")
    axes[2].plot(sub["eps"], sub["calinski_harabasz"], linewidth=1.8, label=f"min_samples={ms}")

axes[0].set_title("Silhouette (↑ lebih baik)", fontsize=11.5)
axes[0].set_xlabel("Parameter eps")
axes[0].grid(True, alpha=0.35)
axes[0].legend(fontsize=8.5, frameon=True)

axes[1].set_title("Davies-Bouldin (↓ lebih baik)", fontsize=11.5)
axes[1].set_xlabel("Parameter eps")
axes[1].grid(True, alpha=0.35)

axes[2].set_title("Calinski-Harabasz (↑ lebih baik)", fontsize=11.5)
axes[2].set_xlabel("Parameter eps")
axes[2].grid(True, alpha=0.35)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dbscan_evaluasi_metrik.png"), dpi=300)
plt.close()

# ==========================================
# 6. SIMPAN LABEL KLASTER (dbscan_label.csv)
# ==========================================
df_label = pd.DataFrame({
    "track_id": df["track_id"],
    "label": best_labels,
})
df_label.to_csv(os.path.join(OUTPUT_DIR, "dbscan_label.csv"), index=False)

# ==========================================
# 7. PROYEKSI PCA 2D (dbscan_pca.png)
# ==========================================
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
var_pc1 = pca.explained_variance_ratio_[0] * 100
var_pc2 = pca.explained_variance_ratio_[1] * 100

plt.figure(figsize=(8.5, 6.2))
cmap = plt.get_cmap("tab10")

klaster_valid = sorted([lbl for lbl in set(best_labels) if lbl != -1])
centroids_pca = []

for idx_c, lbl in enumerate(klaster_valid):
    mask = best_labels == lbl
    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        c=[cmap(idx_c % 10)],
        s=11,
        alpha=0.55,
        label=f"{lbl}",
    )
    centroids_pca.append(X_pca[mask].mean(axis=0))

if -1 in best_labels:
    mask_noise = best_labels == -1
    plt.scatter(
        X_pca[mask_noise, 0],
        X_pca[mask_noise, 1],
        c="#bdbdbd",
        s=10,
        alpha=0.35,
        label="-1 (Noise)",
    )

if centroids_pca:
    centroids_arr = np.vstack(centroids_pca)
    plt.scatter(
        centroids_arr[:, 0],
        centroids_arr[:, 1],
        marker="X",
        c="black",
        edgecolors="white",
        linewidths=1.5,
        s=210,
        zorder=10,
        label="Centroid",
    )

plt.title(
    f"Proyeksi PCA 2D - DBSCAN (eps={best_eps}, min_samples={best_ms})",
    fontsize=12.5,
)
plt.xlabel(f"PC1 ({var_pc1:.2f}% explained variance)", fontsize=11)
plt.ylabel(f"PC2 ({var_pc2:.2f}% explained variance)", fontsize=11)
plt.grid(True, alpha=0.25)
leg = plt.legend(title="Klaster", loc="upper right", frameon=True, fontsize=9.5, title_fontsize=10.5)
for handle in leg.legend_handles[:-1]:
    handle.set_sizes([45])
    handle.set_alpha(0.7)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dbscan_pca.png"), dpi=300)
plt.close()

# ==========================================
# 8. PROFIL KLASTER CSV & HEATMAP (dbscan_profil_klaster.csv & .png)
# ==========================================
urutan_label_profil = klaster_valid + ([-1] if -1 in best_labels else [])
baris_profil = []
label_baris_heatmap = []

for lbl in urutan_label_profil:
    mask = best_labels == lbl
    jumlah_lagu = int(mask.sum())
    rata_fitur = df.loc[mask, feature_cols].mean()

    row_dict = {
        "klaster": int(lbl),
        "jumlah_lagu": jumlah_lagu,
    }
    for col in feature_cols:
        row_dict[col] = round(float(rata_fitur[col]), 4)
    baris_profil.append(row_dict)

    if lbl == -1:
        label_baris_heatmap.append(f"Noise -1 (n={jumlah_lagu})")
    else:
        label_baris_heatmap.append(f"Klaster {lbl} (n={jumlah_lagu})")

df_profil = pd.DataFrame(baris_profil)
df_profil.to_csv(
    os.path.join(OUTPUT_DIR, "dbscan_profil_klaster.csv"),
    index=False,
    float_format="%.4f",
)

matriks_profil = df_profil[feature_cols].values
vmin, vmax = float(matriks_profil.min()), float(matriks_profil.max())
rentang_warna = vmax - vmin if vmax > vmin else 1.0

fig, ax = plt.subplots(figsize=(11, max(4.5, 1.3 * len(label_baris_heatmap))))
im = ax.imshow(matriks_profil, cmap="viridis", aspect="auto")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Rata-rata nilai fitur", fontsize=10.5)

ax.set_xticks(np.arange(len(feature_cols)))
ax.set_xticklabels(feature_cols, rotation=45, ha="right", fontsize=10)
ax.set_yticks(np.arange(len(label_baris_heatmap)))
ax.set_yticklabels(label_baris_heatmap, fontsize=10)

for i in range(matriks_profil.shape[0]):
    for j in range(matriks_profil.shape[1]):
        val = matriks_profil[i, j]
        norm_val = (val - vmin) / rentang_warna
        warna_teks = "white" if norm_val < 0.35 else "black"
        ax.text(
            j,
            i,
            f"{val:.2f}",
            ha="center",
            va="center",
            color=warna_teks,
            fontsize=9.5,
        )

ax.set_title("Profil Klaster - Rata-rata Fitur Audio", fontsize=12.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "dbscan_profil_klaster.png"), dpi=300)
plt.close()

print(f"\nSemua 7 file output berhasil disimpan di folder: {OUTPUT_DIR}")
for fname in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", fname)
