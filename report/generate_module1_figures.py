"""
Script sinh tự động các hình minh họa khoa học (300 DPI) cho Module 1
từ chính mã nguồn thực tế trong `modules/module1_algorithm/`.

Chạy tại thư mục gốc dự án:
    python3 report/generate_module1_figures.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Đảm bảo import được package `modules` dù chạy từ thư mục nào
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from modules.module1_algorithm import (
    compute_fuzzification_coefficients,
    initialize_centroids,
    run_fcm,
    run_fcmt2i,
    run_mcfcm,
)
from modules.module1_algorithm.fcm import _compute_scale_frame
from modules.module2_data_eval import (
    align_and_compare_labels,
    evaluate_clustering,
    load_builtin_dataset,
)

OUT_DIR = Path(__file__).resolve().parent / "figures" / "module1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình phong cách đồng nhất với bảng màu báo cáo LaTeX
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

BLUE = "#2563eb"
RED = "#aa1622"
GREEN = "#059669"
AMBER = "#d97706"
PURPLE = "#7c3aed"
SLATE = "#475569"


def save_fig(fig: plt.Figure, filename: str) -> None:
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_path.relative_to(ROOT_DIR)}")


def _fmt_vi(val: float, digits: int = 2) -> str:
    """Định dạng số theo quy ước dấu phẩy thập phân của báo cáo tiếng Việt."""
    return f"{val:.{digits}f}".replace(".", ",")


def make_membership_curves() -> None:
    """Hình 1: Đường cong độ thuộc U theo r = d1/(d1+d2) với nhiều giá trị m (C=2)."""
    r = np.linspace(0.001, 0.999, 500)
    m_list = [1.1, 1.5, 2.0, 3.0, 5.0, 10.0]
    colors = [RED, AMBER, BLUE, GREEN, PURPLE, SLATE]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for m, color in zip(m_list, colors):
        # Với C=2, r = d1/(d1+d2) => dùng dạng log chuẩn hóa ổn định giống _update_membership
        d1 = r
        d2 = 1.0 - r
        d_min = np.minimum(d1, d2)
        exp_val = 2.0 / (m - 1.0)
        log_w1 = np.where(d1 == d_min, 0.0, -exp_val * np.log(d1 / d_min))
        log_w2 = np.where(d2 == d_min, 0.0, -exp_val * np.log(d2 / d_min))
        w1 = np.exp(log_w1)
        w2 = np.exp(log_w2)
        u1 = w1 / (w1 + w2)
        ax.plot(r, u1, label=f"$m = {_fmt_vi(m, 1) if m % 1 else int(m)}$", color=color, linewidth=2.0)

    ax.axvline(0.5, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax.axhline(0.5, color="#94a3b8", linestyle=":", linewidth=1.2)
    ax.scatter([0.5], [0.5], color="black", zorder=5, s=28)
    ax.annotate("(0,5; 0,5)", xy=(0.5, 0.5), xytext=(0.54, 0.56), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="#475569", lw=0.8))

    ax.set_title("Đường cong độ thuộc $U(i, 1)$ theo khoảng cách tương đối $r$ ($C = 2$)")
    ax.set_xlabel("Khoảng cách tương đối $r = d_1 / (d_1 + d_2)$")
    ax.set_ylabel("Độ thuộc $U(i, 1)$")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    save_fig(fig, "fig_membership_curves.png")


def make_alpha_mapping() -> None:
    """Hình 2: Ánh xạ mật độ delta_i* -> m_i (CT 4) với alpha = 0.5, 1.0, 2.5."""
    ds = load_builtin_dataset("iris")
    X = ds["X"]
    m_L, m_U = 1.1, 9.1
    alphas = [0.5, 1.0, 2.5]
    colors = [AMBER, BLUE, RED]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Trái: hàm ánh xạ chuẩn hóa
    t = np.linspace(0.0, 1.0, 300)
    for a, color in zip(alphas, colors):
        m_curve = m_L + (m_U - m_L) * np.power(t, a)
        axes[0].plot(t, m_curve, label=rf"$\alpha = {_fmt_vi(a, 1)}$", color=color, linewidth=2.1)
    axes[0].set_title(r"Dạng hàm ánh xạ $m_i$ theo $\tilde{\delta}_i^*$ chuẩn hóa")
    axes[0].set_xlabel(r"$\tilde{\delta}_i^* = (\delta_i^* - \delta_{\min}) / (\delta_{\max} - \delta_{\min})$")
    axes[0].set_ylabel(r"Hệ số mờ hóa $m_i$")
    axes[0].set_ylim(0.8, 9.5)
    axes[0].legend(loc="upper left", fontsize=9)

    # Phải: phân bố thực tế trên bộ dữ liệu IRIS
    for a, color in zip(alphas, colors):
        m_vals, delta_star = compute_fuzzification_coefficients(X, n_clusters=3, m_L=m_L, m_U=m_U, alpha=a)
        order = np.argsort(delta_star)
        axes[1].scatter(delta_star[order], m_vals[order], s=18, alpha=0.72, color=color,
                        label=rf"$\alpha = {_fmt_vi(a, 1)}$ (TB={_fmt_vi(float(np.mean(m_vals)), 2)})")
    axes[1].set_title(r"Phân bố $\delta_i^* \rightarrow m_i$ thực tế trên bộ dữ liệu IRIS")
    axes[1].set_xlabel(r"Mật độ cục bộ $\delta_i^*$")
    axes[1].set_ylabel(r"Hệ số mờ hóa $m_i$")
    axes[1].set_ylim(0.8, 9.5)
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_alpha_mapping.png")


def make_convergence_plot() -> None:
    """Hình 3: So sánh hội tụ hàm mục tiêu và độ dịch chuyển tâm cụm trên bộ WINE."""
    ds = load_builtin_dataset("wine")
    X = ds["X"]
    c = ds["default_c"]
    p = ds["recommended_params"]
    init_v = initialize_centroids(X, c, method="kmeans++", seed=42)

    fcm = run_fcm(X, c, m=p["m"], epsilon=1e-5, max_iter=500, init_centroids=init_v)
    mc = run_mcfcm(X, c, m_L=p["m_L"], m_U=p["m_U"], alpha=p["alpha"], epsilon=1e-5, max_iter=500, init_centroids=init_v)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))

    # Trái: J(U, V) chuẩn hóa về J^(0) để so sánh trực tiếp tốc độ giảm (vì m khác nhau)
    j_fcm = np.asarray(fcm["objective_history"]) / fcm["objective_history"][0]
    j_mc = np.asarray(mc["objective_history"]) / mc["objective_history"][0]
    axes[0].plot(range(1, len(j_fcm) + 1), j_fcm, color=BLUE, linewidth=2.0,
                 label=f"FCM ($m=2$, {fcm['iterations']} vòng)")
    axes[0].plot(range(1, len(j_mc) + 1), j_mc, color=RED, linewidth=2.0,
                 label=f"MC-FCM ({mc['iterations']} vòng)")
    axes[0].set_title(r"Hàm mục tiêu chuẩn hóa $J^{(l)} / J^{(0)}$ (WINE)")
    axes[0].set_xlabel("Vòng lặp $l$")
    axes[0].set_ylabel(r"$J^{(l)} / J^{(0)}$")
    axes[0].legend(loc="upper right", fontsize=9)

    # Phải: độ dịch chuyển tâm cụm chuẩn hóa theo scale dữ liệu (khớp điều kiện dừng trong code)
    _, data_scale, _, _ = _compute_scale_frame(X, init_v)
    s_fcm = np.maximum(np.asarray(fcm["shift_history"]) / data_scale, 1e-12)
    s_mc = np.maximum(np.asarray(mc["shift_history"]) / data_scale, 1e-12)
    axes[1].semilogy(range(1, len(s_fcm) + 1), s_fcm, color=BLUE, linewidth=2.0, label="FCM ($m=2$)")
    axes[1].semilogy(range(1, len(s_mc) + 1), s_mc, color=RED, linewidth=2.0, label="MC-FCM")
    axes[1].axhline(1e-5, color=GREEN, linestyle="--", linewidth=1.3, label=r"Ngưỡng dừng $\varepsilon = 10^{-5}$")
    axes[1].set_title(r"Độ dịch chuyển chuẩn hóa $\|V^{(l+1)} - V^{(l)}\|_F / s$ (WINE)")
    axes[1].set_xlabel("Vòng lặp $l$")
    axes[1].set_ylabel(r"$\|V^{(l+1)} - V^{(l)}\|_F / s$ (log scale)")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_convergence_wine.png")


def _make_synthetic_fig2_dataset() -> dict:
    """Tạo bộ 2D hai cụm chênh lệch kích thước (minh họa Hình 2 bài báo Khang et al., 2020)."""
    rng = np.random.default_rng(7)
    c0 = rng.normal(loc=[2.0, 4.0], scale=0.35, size=(45, 2))
    c1 = rng.normal(loc=[5.6, 4.0], scale=1.25, size=(95, 2))
    X = np.vstack([c0, c1])
    y = np.concatenate([np.zeros(len(c0), dtype=int), np.ones(len(c1), dtype=int)])
    return {
        "X": X,
        "y": y,
        "default_c": 2,
        "recommended_params": {"m": 2.0, "m_L": 1.2, "m_U": 6.0, "alpha": 1.5},
    }


def make_2d_comparison() -> None:
    """Hình 4: Phân cụm 2D FCM vs MC-FCM trên synthetic_fig2 (minh họa Hình 2 bài báo gốc)."""
    ds = _make_synthetic_fig2_dataset()
    X = ds["X"]
    y = ds["y"]
    c = ds["default_c"]
    p = ds["recommended_params"]
    init_v = initialize_centroids(X, c, method="kmeans++", seed=42)

    fcm = run_fcm(X, c, m=p["m"], init_centroids=init_v)
    mc = run_mcfcm(X, c, m_L=p["m_L"], m_U=p["m_U"], alpha=p["alpha"], init_centroids=init_v)
    comp = align_and_compare_labels(fcm["labels"], mc["labels"], c)
    changed_idx = np.asarray(comp["changed_indices"], dtype=int)
    mf = evaluate_clustering(X, fcm["labels"], y)
    mm = evaluate_clustering(X, mc["labels"], y)

    # Ánh xạ nhãn MC-FCM về cùng màu cụm với FCM
    lmap = comp["mcfcm_to_fcm_map"]
    mc_aligned = np.array([lmap.get(int(v), int(v)) for v in mc["labels"]], dtype=int)

    palette = [BLUE, RED, GREEN]
    m_vals = mc["m_values"]
    sizes_mc = 18.0 + 115.0 * (m_vals - np.min(m_vals)) / max(1e-9, np.max(m_vals) - np.min(m_vals))

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharex=True, sharey=True)

    # FCM
    for k in range(c):
        mask = fcm["labels"] == k
        axes[0].scatter(X[mask, 0], X[mask, 1], s=32, color=palette[k], alpha=0.82, edgecolors="white", linewidths=0.4, label=f"Cụm {k+1}")
    axes[0].scatter(fcm["centroids"][:, 0], fcm["centroids"][:, 1], s=180, marker="X", color="black", edgecolors="white", linewidths=1.2, zorder=6, label="Tâm cụm")
    axes[0].set_title(f"FCM chuẩn ($m=2$, MA={_fmt_vi(mf['MA'], 4)}, DB={_fmt_vi(mf['DB'], 4)})")
    axes[0].set_xlabel("$X_1$")
    axes[0].set_ylabel("$X_2$")
    axes[0].legend(loc="upper left", fontsize=8.3)

    # MC-FCM
    for k in range(c):
        mask = mc_aligned == k
        axes[1].scatter(X[mask, 0], X[mask, 1], s=sizes_mc[mask], color=palette[k], alpha=0.78, edgecolors="white", linewidths=0.4, label=f"Cụm {k+1}")
    axes[1].scatter(mc["centroids"][:, 0], mc["centroids"][:, 1], s=180, marker="X", color="black", edgecolors="white", linewidths=1.2, zorder=6, label="Tâm cụm")
    if len(changed_idx) > 0:
        axes[1].scatter(X[changed_idx, 0], X[changed_idx, 1], s=sizes_mc[changed_idx] + 70,
                        facecolors="none", edgecolors="#111827", linewidths=1.6, linestyles="--",
                        zorder=5, label=f"Đổi cụm ({len(changed_idx)} điểm)")
    axes[1].set_title(f"MC-FCM (MA={_fmt_vi(mm['MA'], 4)}, DB={_fmt_vi(mm['DB'], 4)})")
    axes[1].set_xlabel("$X_1$")
    axes[1].legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        rf"So sánh 2D trên hai cụm chênh lệch kích thước ($m_i \in [{_fmt_vi(p['m_L'], 1)};\, {_fmt_vi(p['m_U'], 1)}]$, $\alpha={_fmt_vi(p['alpha'], 1)}$, kích thước $\propto m_i$)",
        fontsize=11.0, fontweight="bold", y=1.02
    )
    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig_mcfcm_vs_fcm_2d.png")
    shifts = np.linalg.norm(mc["centroids"] - fcm["centroids"], axis=1)
    print(f"[INFO][2D synthetic_fig2] changed={len(changed_idx)} FCM(iters={fcm['iterations']}, DB={mf['DB']:.4f}, MA={mf['MA']:.4f}) MC(iters={mc['iterations']}, DB={mm['DB']:.4f}, MA={mm['MA']:.4f}) shifts={np.round(shifts, 4).tolist()}")


def make_benchmark_chart() -> None:
    """Hình 5: Biểu đồ cột so sánh MA và thời gian chạy trung bình 5 lượt (ms) — đồng bộ Bảng 6.1."""
    ds_ids = ["iris", "wine", "wdbc"]
    ds_labels = ["IRIS\n(150×4)", "WINE\n(178×13)", "WDBC\n(569×30)"]
    ma_data = {"FCM": [], "MC-FCM": [], "FCMT2I": []}
    time_data = {"FCM": [], "MC-FCM": [], "FCMT2I": []}
    n_repeats = 5

    print("\n=== BENCHMARK TABLE DATA (avg over 5 runs after 1 warmup) ===")
    for ds_id in ds_ids:
        ds = load_builtin_dataset(ds_id)
        X, y, c, p = ds["X"], ds["y"], ds["default_c"], ds["recommended_params"]
        init_v = initialize_centroids(X, c, method="kmeans++", seed=42)

        # Tách riêng thời gian tiền tính m_i để đối chứng minh bạch
        m_pre, _ = compute_fuzzification_coefficients(X, c, p["m_L"], p["m_U"], p["alpha"])
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            compute_fuzzification_coefficients(X, c, p["m_L"], p["m_U"], p["alpha"])
        pre_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats

        run_mcfcm(X, c, custom_m=m_pre, init_centroids=init_v)
        t0 = time.perf_counter()
        for _ in range(n_repeats):
            run_mcfcm(X, c, custom_m=m_pre, init_centroids=init_v)
        loop_only_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats

        print(f"--- {ds_id.upper()} (precompute={pre_ms:.2f} ms, mc_loop_only={loop_only_ms:.2f} ms) ---")
        for name, fn in [
            ("FCM", lambda: run_fcm(X, c, m=p["m"], init_centroids=init_v)),
            ("MC-FCM", lambda: run_mcfcm(X, c, m_L=p["m_L"], m_U=p["m_U"], alpha=p["alpha"], init_centroids=init_v)),
            ("FCMT2I", lambda: run_fcmt2i(X, c, m_L=p["m_L"], m_U=p["m_U"], init_centroids=init_v)),
        ]:
            res = fn()
            t0 = time.perf_counter()
            for _ in range(n_repeats):
                fn()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats
            metrics = evaluate_clustering(X, res["labels"], y)
            ma_data[name].append(metrics["MA"])
            time_data[name].append(elapsed_ms)
            print(
                f"  {name:7s}: iters={res['iterations']:3d} time={elapsed_ms:6.2f} ms | "
                f"DB={metrics['DB']:.4f} ASWC={metrics['ASWC']:.4f} PBM={metrics['PBM']:.2f} "
                f"RI={metrics['RI']:.4f} MA={metrics['MA']:.4f}"
            )

    x = np.arange(len(ds_labels))
    width = 0.26
    alg_colors = [("FCM", BLUE), ("MC-FCM", RED), ("FCMT2I", SLATE)]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # Trái: MA
    for idx, (alg, color) in enumerate(alg_colors):
        bars = axes[0].bar(x + (idx - 1) * width, ma_data[alg], width, label=alg, color=color, edgecolor="white")
        for b in bars:
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, _fmt_vi(h, 3), ha="center", va="bottom", fontsize=7.2)
    axes[0].set_title("So sánh độ chính xác phân cụm (MA ↑)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ds_labels)
    axes[0].set_ylabel("Mean Accuracy (MA)")
    axes[0].set_ylim(0, 1.18)
    axes[0].legend(loc="upper center", ncol=3, fontsize=8.2)

    # Phải: thời gian chạy (ms, log scale)
    for idx, (alg, color) in enumerate(alg_colors):
        bars = axes[1].bar(x + (idx - 1) * width, time_data[alg], width, label=alg, color=color, edgecolor="white")
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h * 1.12, _fmt_vi(h, 2), ha="center", va="bottom", fontsize=6.5)
    axes[1].set_yscale("log")
    axes[1].set_title("Thời gian chạy trung bình 5 lượt (ms ↓, log scale)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ds_labels)
    axes[1].set_ylabel("Thời gian (ms)")
    axes[1].set_ylim(0.5, max(max(v) for v in time_data.values()) * 3.0)
    axes[1].legend(loc="upper left", fontsize=8.5)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig_benchmark_ma_time.png")


def main() -> None:
    make_membership_curves()
    make_alpha_mapping()
    make_convergence_plot()
    make_2d_comparison()
    make_benchmark_chart()
    print("DONE: Generated 5 figures in report/figures/module1/")


if __name__ == "__main__":
    main()
