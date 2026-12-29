import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial import ConvexHull

from modules.module1_algorithm import (
    initialize_centroids,
    project_to_2d,
    run_fcm,
    run_mcfcm,
)

from modules.module2_data_eval import (
    CORE_METRIC_SPECS,
    align_and_compare_labels,
    evaluate_single_metric,
    list_builtin_datasets,
    load_builtin_dataset,
    parse_csv_text,
)

MAU_CUM = [
    "#2563eb",  
    "#e11d48", 
    "#059669", 
    "#d97706", 
    "#7c3aed",  
    "#0891b2",  
    "#be185d",  
    "#65a30d",  
]


def ve_mot_bieu_do(
    ax,
    X_2d,
    labels,
    centroids_2d,
    so_cum,
    diem_doi_cum,
    tieu_de,
    nhan_truc,
    ve_vung_bao=True,
    to_diem_doi=True,
    m_values=None,
):
    ax.clear()
    ax.set_facecolor("#ffffff")
    ax.grid(True, linestyle="--", alpha=0.32, color="#94a3b8")
    ax.set_axisbelow(True)

    # Lớp 1: Vẽ vùng bao cụm (Convex Hull) nền nhạt + viền nét đứt để nhìn rõ từng cụm
    if ve_vung_bao:
        for k in range(so_cum):
            pts = X_2d[labels == k]
            if len(pts) >= 3:
                try:
                    hull = ConvexHull(pts)
                    vong = pts[hull.vertices]
                    mau = MAU_CUM[k % len(MAU_CUM)]
                    ax.fill(vong[:, 0], vong[:, 1], color=mau, alpha=0.13, zorder=1)
                    vong_khep = np.vstack([vong, vong[0]])
                    ax.plot(vong_khep[:, 0], vong_khep[:, 1], color=mau, linestyle="--", linewidth=1.6, alpha=0.65, zorder=2)
                except Exception:
                    pass

    # Lớp 2: Vòng vàng viền đen đánh dấu các điểm đổi cụm giữa FCM và MC-FCM
    if to_diem_doi and len(diem_doi_cum) > 0:
        pts_doi = X_2d[diem_doi_cum]
        ax.scatter(
            pts_doi[:, 0], pts_doi[:, 1],
            s=195, facecolors="#fde047", edgecolors="#0f172a", linewidths=1.8, zorder=3,
        )

    # Lớp 3: Vẽ các điểm dữ liệu theo từng cụm (có viền trắng để không bị dính bết)
    kich_thuoc = np.full(len(X_2d), 56.0)
    if m_values is not None and np.max(m_values) > np.min(m_values):
        chuan_hoa = (m_values - np.min(m_values)) / (np.max(m_values) - np.min(m_values))
        kich_thuoc = 36.0 + chuan_hoa * 95.0

    for k in range(so_cum):
        mask = (labels == k)
        if not np.any(mask):
            continue
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            s=kich_thuoc[mask],
            color=MAU_CUM[k % len(MAU_CUM)],
            edgecolors="#ffffff",
            linewidths=0.9,
            alpha=0.92,
            zorder=4,
        )

    # Lớp 4: Vẽ tâm cụm V1, V2... hình thoi nổi bật kèm nhãn
    for k in range(so_cum):
        cx, cy = centroids_2d[k]
        mau = MAU_CUM[k % len(MAU_CUM)]
        ax.scatter(
            [cx], [cy],
            marker="D", s=135, color=mau,
            edgecolors="#0f172a", linewidths=2.0, zorder=6,
        )
        ax.annotate(
            f"V{k + 1}",
            xy=(cx, cy),
            xytext=(8, 7),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color="#ffffff",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f172a", edgecolor="none", alpha=0.85),
            zorder=7,
        )

    ax.set_title(tieu_de, fontsize=11.5, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlabel(nhan_truc[0], fontsize=9.5, color="#334155")
    ax.set_ylabel(nhan_truc[1], fontsize=9.5, color="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


class MVPCompareApp:
    def __init__(self, root):
        self.root = root
        self.root.title("FCMFCM vs MC-FCM")
        self.root.geometry("1260x780")
        self.root.configure(bg="#f1f5f9")

        # Lưu dữ liệu hiện tại & kết quả chạy gần nhất
        self.danh_sach_ds = list_builtin_datasets()
        self.ds_hien_tai = None
        self.ket_qua = None

        self._tao_giao_dien()
        self._chon_bo_du_lieu("iris")
        self.chay_so_sanh()

    def _tao_giao_dien(self):
        # --- HÀNG 1: CHỌN DỮ LIỆU & THAM SỐ ---
        khung_tren = tk.Frame(self.root, bg="#ffffff", padx=12, pady=10, highlightbackground="#cbd5e1", highlightthickness=1)
        khung_tren.pack(fill="x", padx=12, pady=(10, 6))

        tk.Label(khung_tren, text="Dữ liệu:", bg="#ffffff", font=("Segoe UI", 9, "bold")).pack(side="left")
        self.var_ds = tk.StringVar()
        self.cb_ds = ttk.Combobox(
            khung_tren,
            textvariable=self.var_ds,
            values=[d["name"] for d in self.danh_sach_ds],
            state="readonly",
            width=40,
        )
        self.cb_ds.pack(side="left", padx=(4, 8))
        self.cb_ds.bind("<<ComboboxSelected>>", self._khi_doi_ds)

        tk.Button(khung_tren, text="Mở CSV...", command=self._mo_file_csv, bg="#e2e8f0", relief="flat", padx=8, pady=3).pack(side="left", padx=(0, 12))

        # Các ô nhập tham số cơ bản
        self.var_c = tk.StringVar(value="3")
        self.var_m = tk.StringVar(value="2.0")
        self.var_ml = tk.StringVar(value="1.15")
        self.var_mu = tk.StringVar(value="6.0")
        self.var_alpha = tk.StringVar(value="1.4")

        for nhan, bien in [("Số cụm C:", self.var_c), ("FCM m:", self.var_m), ("m_L:", self.var_ml), ("m_U:", self.var_mu), ("alpha:", self.var_alpha)]:
            tk.Label(khung_tren, text=nhan, bg="#ffffff", font=("Segoe UI", 9)).pack(side="left", padx=(4, 2))
            tk.Entry(khung_tren, textvariable=bien, width=5, justify="center").pack(side="left", padx=(0, 6))

        tk.Button(
            khung_tren, text="▶ Chạy so sánh", command=self.chay_so_sanh,
            bg="#2563eb", fg="#ffffff", font=("Segoe UI", 9, "bold"),
            relief="flat", padx=14, pady=4, cursor="hand2",
        ).pack(side="right")

        # --- HÀNG 2: CHỌN 1 TRONG 5 ĐỘ ĐO & HIỂN THỊ KẾT QUẢ ---
        khung_do_do = tk.Frame(self.root, bg="#ffffff", padx=12, pady=10, highlightbackground="#cbd5e1", highlightthickness=1)
        khung_do_do.pack(fill="x", padx=12, pady=4)

        hang_nut = tk.Frame(khung_do_do, bg="#ffffff")
        hang_nut.pack(fill="x")
        tk.Label(hang_nut, text="Chọn 1 trong 5 độ đo:", bg="#ffffff", font=("Segoe UI", 10, "bold")).pack(side="left", padx=(0, 10))

        self.var_metric = tk.StringVar(value="MA")
        for khoa, nhan in [("DB", "DB ↓"), ("ASWC", "ASWC ↑"), ("PBM", "PBM ↑"), ("RI", "RI ↑"), ("MA", "MA ↑")]:
            tk.Radiobutton(
                hang_nut, text=nhan, value=khoa, variable=self.var_metric,
                command=self._cap_nhat_hien_thi_do_do,
                indicatoron=False, width=10, pady=4,
                font=("Segoe UI", 9, "bold"),
                selectcolor="#2563eb", bg="#f1f5f9", fg="#0f172a",
                activebackground="#dbeafe", relief="flat", cursor="hand2",
            ).pack(side="left", padx=4)

        # Tùy chọn làm rõ biểu đồ ở góc phải
        self.var_hull = tk.BooleanVar(value=True)
        self.var_doi = tk.BooleanVar(value=True)
        self.var_size_m = tk.BooleanVar(value=True)
        tk.Checkbutton(hang_nut, text="Cỡ điểm theo m_i", variable=self.var_size_m, command=self._ve_hai_bieu_do, bg="#ffffff").pack(side="right", padx=6)
        tk.Checkbutton(hang_nut, text="Đánh dấu điểm đổi cụm", variable=self.var_doi, command=self._ve_hai_bieu_do, bg="#ffffff").pack(side="right", padx=6)
        tk.Checkbutton(hang_nut, text="Vùng bao cụm", variable=self.var_hull, command=self._ve_hai_bieu_do, bg="#ffffff").pack(side="right", padx=6)

        # Dòng hiển thị kết quả so sánh to, rõ cho độ đo đang chọn
        self.lbl_ket_qua = tk.Label(
            khung_do_do, text="Đang tải...", bg="#f8fafc", fg="#0f172a",
            font=("Segoe UI", 11, "bold"), pady=8, padx=12, anchor="w",
        )
        self.lbl_ket_qua.pack(fill="x", pady=(8, 0))

        # --- HÀNG 3: 2 BIỂU ĐỒ PHÂN CỤM SONG SONG (MATPLOTLIB) ---
        khung_bieu_do = tk.Frame(self.root, bg="#ffffff", highlightbackground="#cbd5e1", highlightthickness=1)
        khung_bieu_do.pack(fill="both", expand=True, padx=12, pady=(4, 10))

        self.fig, (self.ax_fcm, self.ax_mc) = plt.subplots(1, 2, figsize=(12, 5.4), dpi=105)
        self.fig.patch.set_facecolor("#ffffff")

        self.canvas = FigureCanvasTkAgg(self.fig, master=khung_bieu_do)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, khung_bieu_do)
        toolbar.update()

    def _chon_bo_du_lieu(self, ds_id):
        ds = load_builtin_dataset(ds_id)
        self.ds_hien_tai = ds
        self.var_ds.set(ds["name"])
        self.var_c.set(str(ds["default_c"]))
        self.var_m.set(str(ds["recommended_params"]["m"]))
        self.var_ml.set(str(ds["recommended_params"]["m_L"]))
        self.var_mu.set(str(ds["recommended_params"]["m_U"]))
        self.var_alpha.set(str(ds["recommended_params"]["alpha"]))

    def _khi_doi_ds(self, _event=None):
        ten_chon = self.var_ds.get()
        for d in self.danh_sach_ds:
            if d["name"] == ten_chon:
                self._chon_bo_du_lieu(d["id"])
                self.chay_so_sanh()
                break

    def _mo_file_csv(self):
        duong_dan = filedialog.askopenfilename(
            title="Chọn file dữ liệu CSV / TXT",
            filetypes=[("CSV / Text", "*.csv *.txt *.tsv *.data"), ("Tất cả file", "*.*")],
        )
        if not duong_dan:
            return
        try:
            noi_dung = open(duong_dan, encoding="utf-8").read()
            ds = parse_csv_text(noi_dung)
            ds["name"] = f"File: {duong_dan.split('/')[-1].split(chr(92))[-1]}"
            self.ds_hien_tai = ds
            self.var_ds.set(ds["name"])
            self.var_c.set(str(ds["default_c"]))
            # Nếu file không có nhãn mà đang chọn RI/MA thì tự chuyển sang DB
            if ds["y"] is None and self.var_metric.get() in ("RI", "MA"):
                self.var_metric.set("DB")
            self.chay_so_sanh()
        except Exception as err:
            messagebox.showerror("Lỗi đọc file", str(err))

    def chay_so_sanh(self):
        """Gọi thuật toán FCM & MC-FCM từ Module 1 trên cùng tâm khởi tạo."""
        try:
            X = self.ds_hien_tai["X"]
            y_that = self.ds_hien_tai["y"]
            so_cum = int(self.var_c.get())
            m = float(self.var_m.get())
            m_L = float(self.var_ml.get())
            m_U = float(self.var_mu.get())
            alpha = float(self.var_alpha.get())

            # Dùng chung 1 bộ tâm khởi tạo V0 từ Module 1 để so sánh công bằng
            V0 = initialize_centroids(X, so_cum, method="kmeans++", seed=42)
            kq_fcm = run_fcm(X, so_cum, m=m, init_centroids=V0)
            kq_mc = run_mcfcm(X, so_cum, m_L=m_L, m_U=m_U, alpha=alpha, init_centroids=V0)

            # Chiếu 2D (giữ nguyên nếu 2D, PCA nếu nhiều hơn 2 chiều)
            X_2d, [tam_fcm_2d, tam_mc_2d], var_pca = project_to_2d(X, [kq_fcm["centroids"], kq_mc["centroids"]])

            # Khớp nhãn cụm giữa MC-FCM và FCM để màu cụm đồng bộ & tìm điểm đổi cụm (Module 2)
            so_sanh = align_and_compare_labels(kq_fcm["labels"], kq_mc["labels"], so_cum)
            bang_doi_mau = so_sanh["mcfcm_to_fcm_map"]
            nhan_mc_dong_bo = np.array([bang_doi_mau.get(int(v), int(v)) for v in kq_mc["labels"]])

            tam_mc_dong_bo = tam_mc_2d.copy()
            for cu in range(so_cum):
                moi = bang_doi_mau.get(cu, cu)
                if 0 <= moi < so_cum:
                    tam_mc_dong_bo[moi] = tam_mc_2d[cu]

            if X.shape[1] == 2:
                ten_cot = self.ds_hien_tai["feature_names"]
                nhan_truc = (ten_cot[0], ten_cot[1])
            else:
                nhan_truc = (f"PC1 ({var_pca[0]*100:.1f}%)", f"PC2 ({var_pca[1]*100:.1f}%)")

            self.ket_qua = {
                "X": X,
                "y_that": y_that,
                "X_2d": X_2d,
                "so_cum": so_cum,
                "nhan_truc": nhan_truc,
                "fcm": kq_fcm,
                "mc": kq_mc,
                "tam_fcm_2d": tam_fcm_2d,
                "tam_mc_2d": tam_mc_dong_bo,
                "nhan_mc_dong_bo": nhan_mc_dong_bo,
                "diem_doi_cum": so_sanh["changed_indices"],
            }

            self._cap_nhat_hien_thi_do_do()
            self._ve_hai_bieu_do()
        except Exception as err:
            messagebox.showerror("Lỗi tham số", str(err))

    def _cap_nhat_hien_thi_do_do(self):
        """Gọi đúng 1 file độ đo đang chọn trong Module 2 để chấm điểm FCM vs MC-FCM."""
        if not self.ket_qua:
            return
        khoa = self.var_metric.get()
        spec = CORE_METRIC_SPECS[khoa]
        X = self.ket_qua["X"]
        y_that = self.ket_qua["y_that"]

        diem_fcm = evaluate_single_metric(khoa, X, self.ket_qua["fcm"]["labels"], y_that)
        diem_mc = evaluate_single_metric(khoa, X, self.ket_qua["mc"]["labels"], y_that)
        so_doi = len(self.ket_qua["diem_doi_cum"])
        tong_n = len(X)

        if diem_fcm is None or diem_mc is None:
            self.lbl_ket_qua.config(
                text=f"[{spec['name']}]  Dữ liệu này không có nhãn gốc — hãy chọn DB, ASWC hoặc PBM.  |  Điểm đổi cụm: {so_doi}/{tong_n}",
                bg="#fffbeb", fg="#92400e",
            )
            return

        chenh = diem_mc - diem_fcm
        mc_thang = (diem_mc > diem_fcm) if spec["higher_is_better"] else (diem_mc < diem_fcm)
        if abs(chenh) < 1e-6:
            ket_luan, mau_nen, mau_chu = "Bằng nhau", "#f1f5f9", "#334155"
        elif mc_thang:
            ket_luan, mau_nen, mau_chu = f"✓ MC-FCM tốt hơn ({chenh:+.4f})", "#ecfdf5", "#047857"
        else:
            ket_luan, mau_nen, mau_chu = f"FCM tốt hơn ({chenh:+.4f})", "#fffbeb", "#b45309"

        self.lbl_ket_qua.config(
            text=(
                f"{spec['name']} ({spec['direction_label']})   |   "
                f"FCM = {diem_fcm:.4f}   vs   MC-FCM = {diem_mc:.4f}   →   {ket_luan}   |   "
                f"Đổi cụm: {so_doi}/{tong_n} điểm ({so_doi/tong_n*100:.1f}%)"
            ),
            bg=mau_nen, fg=mau_chu,
        )

    def _ve_hai_bieu_do(self):
        if not self.ket_qua:
            return
        kq = self.ket_qua
        so_cum = kq["so_cum"]
        m_vals = kq["mc"]["m_values"]

        ve_mot_bieu_do(
            self.ax_fcm, kq["X_2d"], kq["fcm"]["labels"], kq["tam_fcm_2d"],
            so_cum, kq["diem_doi_cum"],
            f"FCM chuẩn (m = {self.var_m.get()} cố định • {kq['fcm']['iterations']} vòng lặp)",
            kq["nhan_truc"],
            ve_vung_bao=self.var_hull.get(),
            to_diem_doi=self.var_doi.get(),
            m_values=None,
        )

        ve_mot_bieu_do(
            self.ax_mc, kq["X_2d"], kq["nhan_mc_dong_bo"], kq["tam_mc_2d"],
            so_cum, kq["diem_doi_cum"],
            f"MC-FCM (m_i ∈ [{m_vals.min():.2f}, {m_vals.max():.2f}], α = {self.var_alpha.get()} • {kq['mc']['iterations']} vòng lặp)",
            kq["nhan_truc"],
            ve_vung_bao=self.var_hull.get(),
            to_diem_doi=self.var_doi.get(),
            m_values=m_vals if self.var_size_m.get() else None,
        )

        # Dùng CHUNG giới hạn trục X, Y cho 2 biểu đồ để so sánh vị trí cụm cực chuẩn
        tat_ca = np.vstack([kq["X_2d"], kq["tam_fcm_2d"], kq["tam_mc_2d"]])
        dx = (tat_ca[:, 0].max() - tat_ca[:, 0].min()) * 0.10 or 1.0
        dy = (tat_ca[:, 1].max() - tat_ca[:, 1].min()) * 0.10 or 1.0
        xlim = (tat_ca[:, 0].min() - dx, tat_ca[:, 0].max() + dx)
        ylim = (tat_ca[:, 1].min() - dy, tat_ca[:, 1].max() + dy)
        self.ax_fcm.set_xlim(xlim)
        self.ax_fcm.set_ylim(ylim)
        self.ax_mc.set_xlim(xlim)
        self.ax_mc.set_ylim(ylim)

        # Chú thích chung rõ ràng ở chân hình
        chu_thich = [
            Line2D([0], [0], marker="o", color="w", markerfacecolor=MAU_CUM[k % len(MAU_CUM)], markersize=9, label=f"Cụm {k + 1}")
            for k in range(so_cum)
        ]
        chu_thich.append(Line2D([0], [0], marker="D", color="w", markerfacecolor="#334155", markeredgecolor="#0f172a", markersize=8, label="Tâm cụm V_k"))
        if self.var_doi.get():
            chu_thich.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#fde047", markeredgecolor="#0f172a", markeredgewidth=1.6, markersize=10, label=f"Điểm đổi cụm ({len(kq['diem_doi_cum'])})"))

        # Xóa legend cũ trước khi vẽ legend mới
        for lg in list(self.fig.legends):
            lg.remove()
        self.fig.legend(handles=chu_thich, loc="lower center", ncol=min(len(chu_thich), 7), frameon=False, fontsize=9.5)
        self.fig.tight_layout(rect=[0, 0.06, 1, 1])
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    MVPCompareApp(root)
    root.mainloop()
