#!/usr/bin/env python3
"""
Visualization script for CUDA benchmarks and a direct CPU vs. GPU comparison.
Reads `results/performance_data_cuda.csv` and generates `fig6`, `fig7`, and `fig8` (in both PNG and PDF formats).


"""

import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.45,
})


def load_csv(filepath):
    groups = defaultdict(list)
    with open(filepath, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                parsed = {
                    "test_group": row["test_group"].strip(),
                    "backend": row["backend"].strip(),
                    "M": int(row["M"]),
                    "N": int(row["N"]),
                    "k": int(row["k"]),
                    "P_rows": int(row["P_rows"]),
                    "P_cols": int(row["P_cols"]),
                    "omp_threads": int(row["omp_threads"]),
                    "n_iters": int(row["n_iters"]),
                    "avg_time_s": float(row["avg_time_s"]),
                    "gflops": float(row["gflops"]),
                }
                groups[parsed["test_group"]].append(parsed)
            except (KeyError, ValueError) as e:
                print(f"[AVVISO] Riga ignorata: {row} ({e})")
    return groups


def save_figure(fig, out_dir, filename):
    png_path = os.path.join(out_dir, f"{filename}.png")
    pdf_path = os.path.join(out_dir, f"{filename}.pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvato: {png_path}  e  {pdf_path}")


def plot_cpu_vs_gpu(rows, out_dir):
    """Chart 6: Direct comparison between CPU (20-core NUMA) and GPU (CUDA RTX 5000)."""
    if not rows:
        return

    ks = sorted({r["k"] for r in rows})
    cpu_map = {r["k"]: r["gflops"] for r in rows if r["backend"] == "cpu"}
    gpu_map = {r["k"]: r["gflops"] for r in rows if r["backend"] == "cuda"}

    cpu_vals = [cpu_map.get(k, 0.0) for k in ks]
    gpu_vals = [gpu_map.get(k, 0.0) for k in ks]

    x = np.arange(len(ks))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    b1 = ax.bar(x - width / 2, cpu_vals, width, label="CPU: 20 core Xeon (2 MPI × 10 OMP)", color="#0d6efd")
    b2 = ax.bar(x + width / 2, gpu_vals, width, label="GPU: NVIDIA Quadro RTX 5000 (CUDA)", color="#198754")

    for rect in b1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    for i, rect in enumerate(b2):
        h = rect.get_height()
        speedup = (h / cpu_vals[i]) if cpu_vals[i] > 0 else 0.0
        ax.annotate(f"{h:.1f}\n({speedup:.2f}x)", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="#146c43")

    M, N = rows[0]["M"], rows[0]["N"]
    ax.set_title(f"Confronto Diretto CPU (MPI+OpenMP) vs GPU (CUDA) — Matrice A: {M}×{N}")
    ax.set_xlabel("Numero di colonne del multivettore (k)")
    ax.set_ylabel("Performance (GFLOPS)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k = {k}" for k in ks])
    ax.set_ylim(0, max(cpu_vals + gpu_vals) * 1.25)
    ax.legend(loc="upper left")

    save_figure(fig, out_dir, "fig6_cpu_vs_gpu")


def plot_cuda_ratios_and_k(groups, out_dir):
    """Graph 7: CUDA performance as M, N, and k increase, across the 3 aspect ratios."""
    specs = [
        ("cuda_ratio_square", "Quadrata (M = N)", "M = N"),
        ("cuda_ratio_tall_3N", "Alta e Stretta (M = 3·N)", "N (con M = 3N)"),
        ("cuda_ratio_wide_2M", "Bassa e Larga (N = 2·M)", "M (con N = 2M)"),
    ]
    available = [(g, title, xlabel) for g, title, xlabel in specs if groups.get(g)]
    if not available:
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5.4 * len(available), 4.6), sharey=True)
    if len(available) == 1:
        axes = [axes]

    markers = ["o", "s", "^", "D", "v", "P"]

    for ax, (gname, title, xlabel) in zip(axes, available):
        rows = groups[gname]
        ks = sorted({r["k"] for r in rows})
        for idx, k in enumerate(ks):
            sub = [r for r in rows if r["k"] == k]
            if gname == "cuda_ratio_tall_3N":
                sub.sort(key=lambda r: r["N"])
                xs = [r["N"] for r in sub]
            else:
                sub.sort(key=lambda r: r["M"])
                xs = [r["M"] for r in sub]
            ys = [r["gflops"] for r in sub]
            ax.plot(xs, ys, marker=markers[idx % len(markers)], linewidth=2.0, markersize=6, label=f"k = {k}")

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.legend(title="Multivettore", loc="best")

    axes[0].set_ylabel("Performance CUDA (GFLOPS)")
    fig.suptitle("Prestazioni GPU (CUDA) al crescere delle dimensioni M, N e del parametro k",
                 fontsize=13, fontweight="bold", y=1.02)

    save_figure(fig, out_dir, "fig7_cuda_ratios_and_k")


def plot_cuda_mpi_grid(rows, out_dir):
    """Chart 8: Impact of the MPI grid on a single GPU (MPI + CUDA)."""
    if not rows:
        return

    labels = [f"Griglia {r['P_rows']}×{r['P_cols']}\n({r['P_rows']*r['P_cols']} proc MPI)" for r in rows]
    gflops = [r["gflops"] for r in rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    bars = ax.bar(x, gflops, width=0.50, color="#6f42c1")

    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    M, N, k = rows[0]["M"], rows[0]["N"], rows[0]["k"]
    ax.set_title(f"MPI + CUDA su Singola GPU al variare della Griglia (A: {M}×{N}, k={k})")
    ax.set_xlabel("Decomposizione 2D MPI")
    ax.set_ylabel("Performance (GFLOPS)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(gflops) * 1.18)

    save_figure(fig, out_dir, "fig8_cuda_mpi_grid")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/performance_data_cuda.csv"
    if not os.path.isfile(csv_path):
        print(f"[ERRORE] File CSV non trovato: {csv_path}")
        sys.exit(1)

    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    out_dir = os.path.join(os.path.dirname(csv_path), f"plots_{base_name}")
    os.makedirs(out_dir, exist_ok=True)

    groups = load_csv(csv_path)
    print(f"Caricati {sum(len(v) for v in groups.values())} record CUDA da '{csv_path}'.")

    plot_cpu_vs_gpu(groups.get("cpu_vs_gpu", []), out_dir)
    plot_cuda_ratios_and_k(groups, out_dir)
    plot_cuda_mpi_grid(groups.get("cuda_mpi_grid", []), out_dir)

    print(f"\nTutti i grafici CUDA sono stati salvati in: {out_dir}/")


if __name__ == "__main__":
    main()
