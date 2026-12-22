# Tài liệu chuyên sâu Module 2: Dữ liệu & Đánh giá hiệu năng (`module2_data_eval`)

Module 2 chịu trách nhiệm toàn bộ phần **chuẩn bị, làm sạch & cung cấp dữ liệu đầu vào** (`datasets.py`) và **đánh giá chất lượng phân cụm theo các độ đo chuẩn quốc tế** (`metrics.py`), bám sát 2 bài báo gốc của đề tài:
1. **Tran Dinh Khang et al. (2020)**, *"Fuzzy C-Means Clustering Algorithm with Multiple Fuzzification Coefficients"*, Algorithms 2020, 13, 158.
2. **Lucas Vendramin, Ricardo J. G. B. Campello, Eduardo R. Hruschka (2010)**, *"Relative Clustering Validity Criteria: A Comparative Overview"*, Statistical Analysis and Data Mining 3: 209–235.

---

## 1. Danh mục 9 bộ dữ liệu mẫu tích hợp sẵn (`datasets.py`)

| ID | Tên bộ dữ liệu | Kích thước ($N \times d$) | Số cụm $C$ | Nguồn & Ý nghĩa thực nghiệm |
|---|---|---:|---:|---|
| `synthetic_2d` | **2D Đa mật độ + Nhiễu biên** | $194 \times 2$ | 3 | 2 cụm lõi đặc + 1 cụm phân tán rộng + nhiễu — MC-FCM vượt FCM chuẩn trên **cả 5 độ đo** và hội tụ nhanh hơn (12 vs 16 vòng). |
| `synthetic_fig2` | **2D Cụm lệch bán kính** | $140 \times 2$ | 2 | Minh họa trực tiếp phân tích vùng biên mờ ở **Hình 2** bài báo Khang et al. (2020). |
| `ruspini` | **RUSPINI (1970)** | $75 \times 2$ | 4 | Bộ 2D kinh điển nhất lịch sử phân cụm mờ, xuất hiện trực tiếp ở **Hình 1, 2, 3** bài báo Vendramin et al. (2010). |
| `ecoli` | **ECOLI (UCI)** | $336 \times 7$ | 8 | **Bảng 1 & Bảng 2** bài báo MC-FCM ($m_L=5.5, m_U=6.5, \alpha=0.1$) — MC-FCM tăng MA vượt trội so với FCM. |
| `heart` | **HEART Cleveland (UCI)** | $303 \times 13$ | 2 | **Bảng 1 & Bảng 3** bài báo MC-FCM ($m_L=1.1, m_U=4.1, \alpha=1.7$), tự động điền 6 giá trị khuyết `?` bằng trung vị. |
| `wdbc` | **WDBC Breast Cancer (UCI)** | $569 \times 30$ | 2 | **Bảng 1 & Bảng 4** bài báo MC-FCM ($m_L=3.1, m_U=9.1, \alpha=0.7$). |
| `iris` | **IRIS (UCI)** | $150 \times 4$ | 3 | **Bảng 1 & Bảng 5** bài báo MC-FCM ($m_L=1.1, m_U=9.1, \alpha=2.5$). |
| `wine` | **WINE (UCI)** | $178 \times 13$ | 3 | **Bảng 1 & Bảng 6** bài báo MC-FCM ($m_L=1.1, m_U=6.1, \alpha=0.7$). |
| `customer_rfm` | **Phân khúc khách hàng** | $210 \times 3$ | 4 | Bài toán thực tế (Thu nhập, Điểm chi tiêu, Tần suất mua/tháng) với 4 phân khúc có mật độ khác nhau. |

Ngoài ra, thư mục `sample_datasets/` ở gốc dự án cung cấp sẵn **5 file `.csv` thực tế** để demo tính năng tải file lên giao diện:
- `multi_density_2d.csv` — Dữ liệu 2D đa mật độ có nhãn.
- `ruspini_1970.csv` — Dữ liệu kinh điển Ruspini 75 điểm.
- `ecoli_uci.csv` — Dữ liệu UCI Ecoli kèm cột mã chuỗi `seq_name` (kiểm chứng tự động lọc cột ID).
- `heart_uci_with_missing.csv` — Dữ liệu UCI Heart nguyên bản chứa dấu `?` khuyết thiếu và cột nhãn số `target` (kiểm chứng tự động làm sạch dữ liệu).
- `customer_segmentation_unlabeled.csv` — Dữ liệu thực tế **không có nhãn** (kiểm chứng đánh giá không giám sát bằng `DB`, `ASWC`, `PBM`).

---

## 2. Hệ thống độ đo hiệu năng trong `metrics.py`

### A. 5 độ đo cốt lõi theo bài báo Khang et al. (2020) — hàm `evaluate_clustering`
- **DB (Davies–Bouldin Index)** $\downarrow$ — Độ phức tạp $O(d(N + C^2))$.
- **ASWC (Alternative Silhouette Width Criterion)** $\uparrow$ — Vector hóa trên NumPy C-backend $O(dN^2)$.
- **PBM Index** $\uparrow$ — Độ phức tạp $O(d(N + C^2))$.
- **RI (Rand Index)** $\uparrow$ — Tối ưu qua bảng tiếp liên với độ phức tạp **$O(N)$** thay vì $O(N^2)$.
- **MA (Mean Accuracy)** $\uparrow$ — Khớp 1-1 tối ưu bằng thuật toán Hungarian `linear_sum_assignment`.

### B. Bộ độ đo mở rộng từ bài báo Vendramin et al. (2010) & Bezdek (1984) — hàm `evaluate_extended_criteria`
- **SWC (Original Silhouette Width Criterion, CT 18–19)** $\uparrow$: Miền $[-1, 1]$, ổn định hơn ASWC khi cụm rất co đặc ($a_i \to 0$).
- **VRC (Calinski–Harabasz Index, CT 1–8)** $\uparrow$: Độ phức tạp tuyến tính $O(dN)$, thuộc nhóm Top 4 độ đo tốt nhất bài Vendramin.
- **ARI (Adjusted Rand Index, CT 52)** $\uparrow$: Hiệu chỉnh xác suất trùng hợp ngẫu nhiên cho RI (đặc biệt cần khi số cụm lớn như ECOLI $C=8$).
- **Jaccard Coefficient (CT 53)** $\uparrow$: Loại bỏ cặp trung tính $d = f_{00}$.
- **PC (Partition Coefficient)** $\uparrow$ & **PE (Partition Entropy)** $\downarrow$: Hai chỉ số đánh giá trực tiếp độ rõ nét của ma trận độ thuộc mờ $U$.
- **Chọn số cụm tối ưu $k^*$ (`rank_candidate_partitions`)**: Chấm điểm và bầu chọn số cụm tự nhiên từ tập phân hoạch ứng viên theo đúng phương pháp của Vendramin et al. (2010).

---

## 3. Lệnh chạy kiểm thử độc lập Module 2
```powershell
python -m modules.module2_data_eval.test_module2
```
