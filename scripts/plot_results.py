#!/usr/bin/env python3
"""
Script for the automated visualization of HPC benchmarks (Y <- A * X).
It reads the CSV file produced by run_benchmarks.sh or run_benchmarks_local.sh
and generates all the plots in both PNG and vector PDF formats.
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
    """Upload the CSV and group the rows by 'test_group'."""
    groups = defaultdict(list)
    with open(filepath, mode="r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                parsed = {
                    "test_group": row["test_group"].strip(),
                    "version": row["version"].strip(),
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
                print(f"[AVVISO] Riga ignorata per formato non valido: {row} ({e})")
    return groups


def save_figure(fig, out_dir, filename):
    """Save the figure both as a PNG (300 DPI) and as a vector PDF.Salva la figura sia in PNG (300 DPI) sia in PDF vettoriale"""
    png_path = os.path.join(out_dir, f"{filename}.png")
    pdf_path = os.path.join(out_dir, f"{filename}.pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvato: {png_path}  e  {pdf_path}")


def plot_opt_vs_base(rows, out_dir):
    """Graph 1: Comparison of Baseline vs. Optimized as a function of k"""
    if not rows:
        return

    ks = sorted({r["k"] for r in rows})
    base_map = {r["k"]: r["gflops"] for r in rows if r["version"] == "base"}
    opt_map = {r["k"]: r["gflops"] for r in rows if r["version"] == "opt"}

    base_vals = [base_map.get(k, 0.0) for k in ks]
    opt_vals = [opt_map.get(k, 0.0) for k in ks]

    x = np.arange(len(ks))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    b1 = ax.bar(x - width / 2, base_vals, width, label="Baseline (senza Unrolling)", color="#6c757d")
    b2 = ax.bar(x + width / 2, opt_vals, width, label="Ottimizzato (Unrolling 4x + Blocking)", color="#0d6efd")

    # Numeric labels above the bars and speedup factor
    for rect in b1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
    for i, rect in enumerate(b2):
        h = rect.get_height()
        speedup = (h / base_vals[i]) if base_vals[i] > 0 else 0.0
        ax.annotate(f"{h:.1f}\n({speedup:.2f}x)", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color="#0a58ca")

    M, N = rows[0]["M"], rows[0]["N"]
    pr, pc = rows[0]["P_rows"], rows[0]["P_cols"]
    ax.set_title(f"Confronto Baseline vs Ottimizzato (A: {M}×{N}, Griglia {pr}×{pc})")
    ax.set_xlabel("Numero di colonne del multivettore (k)")
    ax.set_ylabel("Performance (GFLOPS)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k = {k}" for k in ks])
    ax.set_ylim(0, max(opt_vals + base_vals) * 1.22)
    ax.legend()

    save_figure(fig, out_dir, "fig1_opt_vs_base")


def plot_ratios_and_k(groups, out_dir):
    """Graph 2: Impact of k and dimensions M, N for the 3 aspect ratios."""
    specs = [
        ("ratio_square", "Quadrata (M = N)", "M = N"),
        ("ratio_tall_3N", "Alta e Stretta (M = 3·N)", "N (con M = 3N)"),
        ("ratio_wide_2M", "Bassa e Larga (N = 2·M)", "M (con N = 2M)"),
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
            if gname == "ratio_tall_3N":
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

    axes[0].set_ylabel("Performance (GFLOPS)")
    fig.suptitle("Prestazioni al crescere delle dimensioni M, N e del parametro k", fontsize=13, fontweight="bold", y=1.02)

    save_figure(fig, out_dir, "fig2_ratios_and_k")


def plot_strong_scaling(rows, out_dir):
    """Graph 3: Strong Scaling (Speed-up vs. Ideal and Parallel Efficiency)."""
    if not rows:
        return

    # Sort by total number of cores/threads (P_rows * P_cols * omp_threads)
    rows = sorted(rows, key=lambda r: r["P_rows"] * r["P_cols"] * r["omp_threads"])
    procs = [r["P_rows"] * r["P_cols"] * r["omp_threads"] for r in rows]
    times = [r["avg_time_s"] for r in rows]

    t1 = times[0]
    p1 = procs[0]
    speedups = [t1 / t for t in times]
    efficiencies = [(s / (p / p1)) * 100.0 for s, p in zip(speedups, procs)]
    ideal = [p / p1 for p in procs]

    M, N, k = rows[0]["M"], rows[0]["N"], rows[0]["k"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))

    # Subplot 1: Speed-up
    ax1.plot(procs, ideal, linestyle="--", color="gray", linewidth=1.6, label="Speed-up Ideale")
    ax1.plot(procs, speedups, marker="o", color="#0d6efd", linewidth=2.2, label="Speed-up Misurato")
    for p, s in zip(procs, speedups):
        ax1.annotate(f"{s:.2f}x", (p, s), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5)
    ax1.set_title(f"Strong Scaling: Speed-up (A: {M}×{N}, k={k})")
    ax1.set_xlabel("Numero di core / processi (P)")
    ax1.set_ylabel("Speed-up (T₁ / Tₚ)")
    ax1.set_xticks(procs)
    ax1.legend()

    # Subplot 2: Efficienza (%)
    ax2.axhline(100.0, linestyle="--", color="gray", linewidth=1.4, label="Efficienza Ideale (100%)")
    ax2.plot(procs, efficiencies, marker="s", color="#198754", linewidth=2.2, label="Efficienza Misurata")
    for p, e in zip(procs, efficiencies):
        ax2.annotate(f"{e:.1f}%", (p, e), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5)
    ax2.set_title("Strong Scaling: Efficienza Parallela")
    ax2.set_xlabel("Numero di core / processi (P)")
    ax2.set_ylabel("Efficienza (%)")
    ax2.set_xticks(procs)
    ax2.set_ylim(0, max(115.0, max(efficiencies) * 1.15))
    ax2.legend()

    save_figure(fig, out_dir, "fig3_strong_scaling")


def plot_hybrid_balance(rows, out_dir):
    """Chart 4: Hybrid MPI x OpenMP balancing with an equal total number of cores."""
    if not rows:
        return

    labels = [f"{r['P_rows']*r['P_cols']} MPI × {r['omp_threads']} OMP\n(Griglia {r['P_rows']}×{r['P_cols']})" for r in rows]
    gflops = [r["gflops"] for r in rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(x, gflops, width=0.52, color="#fd7e14")

    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    M, N, k = rows[0]["M"], rows[0]["N"], rows[0]["k"]
    tot_cores = rows[0]["P_rows"] * rows[0]["P_cols"] * rows[0]["omp_threads"]
    ax.set_title(f"Bilanciamento Ibrido MPI × OpenMP su {tot_cores} flussi (A: {M}×{N}, k={k})")
    ax.set_xlabel("Configurazione (Processi MPI × Thread OpenMP)")
    ax.set_ylabel("Performance (GFLOPS)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(gflops) * 1.18)

    save_figure(fig, out_dir, "fig4_hybrid_balance")


def plot_grid_shape(groups, out_dir):
    """Graph 5: Impact of the 2D grid shape on the 3 matrix ratios."""
    shape_groups = [
        ("grid_shape_square", "Quadrata (M = N)", "#0d6efd"),
        ("grid_shape_tall", "Alta e Stretta (M = 3N)", "#198754"),
        ("grid_shape_wide", "Bassa e Larga (N = 2M)", "#dc3545"),
    ]
    present = [(g, lbl, col) for g, lbl, col in shape_groups if groups.get(g)]
    if not present:
        return

    # Estrae le forme di griglia nell'ordine di apparizione
    first_rows = groups[present[0][0]]
    grid_labels = []
    for r in first_rows:
        gl = f"{r['P_rows']}×{r['P_cols']}"
        if gl not in grid_labels:
            grid_labels.append(gl)

    x = np.arange(len(grid_labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    max_val = 0.0

    for idx, (gname, lbl, col) in enumerate(present):
        gmap = {f"{r['P_rows']}×{r['P_cols']}": r["gflops"] for r in groups[gname]}
        vals = [gmap.get(gl, 0.0) for gl in grid_labels]
        max_val = max(max_val, max(vals))
        offset = (idx - (len(present) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=lbl, color=col)
        for rect in bars:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)

    k = first_rows[0]["k"]
    ax.set_title(f"Impatto della Forma della Griglia 2D (P_rows × P_cols) sui 3 Rapporti di Forma (k={k})")
    ax.set_xlabel("Forma della griglia MPI (P_rows × P_cols)")
    ax.set_ylabel("Performance (GFLOPS)")
    ax.set_xticks(x)
    ax.set_xticklabels(grid_labels)
    ax.set_ylim(0, max_val * 1.2)
    ax.legend()

    save_figure(fig, out_dir, "fig5_grid_shape")


def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "results/performance_data.csv"
    if not os.path.isfile(csv_path):
        print(f"[ERRORE] File CSV non trovato: {csv_path}")
        print("Uso: python3 scripts/plot_results.py <percorso_file.csv>")
        sys.exit(1)

    # Crea una sottocartella di output dedicata al nome del file CSV
    base_name = os.path.splitext(os.path.basename(csv_path))[0]
    out_dir = os.path.join(os.path.dirname(csv_path), f"plots_{base_name}")
    os.makedirs(out_dir, exist_ok=True)

    groups = load_csv(csv_path)
    print(f"Caricati {sum(len(v) for v in groups.values())} record da '{csv_path}'.")

    plot_opt_vs_base(groups.get("opt_vs_base", []), out_dir)
    plot_ratios_and_k(groups, out_dir)
    plot_strong_scaling(groups.get("strong_scaling", []), out_dir)
    plot_hybrid_balance(groups.get("hybrid_balance", []), out_dir)
    plot_grid_shape(groups, out_dir)

    print(f"\nTutti i grafici sono stati salvati in: {out_dir}/")


if __name__ == "__main__":
    main()
