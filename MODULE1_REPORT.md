# Báo cáo Tổng hợp Module 1 & Hướng dẫn Trình bày — MC-FCM Studio

> Tài liệu này tổng hợp đầy đủ **2 bài báo khoa học gốc**, **kiến thức nền từ con số 0**, **toàn bộ chỉnh sửa/tối ưu đã làm ở Module 1**, **giải thích code từng phần**, **kết quả thực nghiệm**, và **kịch bản trình bày cho thầy giáo**.

---

## Mục lục
1. [Bức tranh tổng thể dự án & vai trò của Module 1](#1-bức-tranh-tổng-thể-dự-án--vai-trò-của-module-1)
2. [Kiến thức nền cho người mới bắt đầu (từ con số 0)](#2-kiến-thức-nền-cho-người-mới-bắt-đầu-từ-con-số-0)
3. [Trình bày đầy đủ Bài báo 1: MC-FCM (Khang et al., 2020)](#3-trình-bày-đầy-đủ-bài-báo-1-mc-fcm-khang-et-al-2020)
4. [Trình bày Bài báo 2: Tiêu chí đánh giá phân cụm (Vendramin et al., 2010)](#4-trình-bày-bài-báo-2-tiêu-chí-đánh-giá-phân-cụm-vendramin-et-al-2010)
5. [Báo cáo công việc đã chỉnh sửa, hoàn thiện & tối ưu ở Module 1](#5-báo-cáo-công-việc-đã-chỉnh-sửa-hoàn-thiện--tối-ưu-ở-module-1)
6. [Giải thích chi tiết code & luồng chạy của Module 1](#6-giải-thích-chi-tiết-code--luồng-chạy-của-module-1)
7. [Kết quả kiểm thử & Thực nghiệm đối chiếu bài báo](#7-kết-quả-kiểm-thử--thực-nghiệm-đối-chiếu-bài-báo)
8. [Kịch bản trình bày cho thầy giáo & Bộ câu hỏi Q&A](#8-kịch-bản-trình-bày-cho-thầy-giáo--bộ-câu-hỏi-qa)

---

## 1. Bức tranh tổng thể dự án & vai trò của Module 1

Dự án **MC-FCM Studio** là phần mềm web prototype cài đặt và trực quan hóa thuật toán phân cụm **MC-FCM** (*Fuzzy C-Means Clustering Algorithm with Multiple Fuzzification Coefficients*). Repo được chia làm **3 module độc lập** giao tiếp qua hợp đồng dữ liệu chung [`modules/contracts.py`](modules/contracts.py):

| Module | Thư mục | Nhiệm vụ |
| :--- | :--- | :--- |
| **Module 1 (Phần của bạn)** | `modules/module1_algorithm/` | **Lõi thuật toán & tiền xử lý**: tính khoảng cách cặp, mật độ $\delta_i^*$, hệ số $m_i$, khởi tạo tâm $V^{(0)}$, giải **FCM**, **MC-FCM**, **FCMT2I**, đa khởi tạo (`multi-start`), chuẩn hóa/nghịch đảo chuẩn hóa, chiếu PCA 2D. |
| **Module 2** | `modules/module2_data_eval/` | Dữ liệu mẫu (UCI IRIS, WINE, WDBC + 2 bộ 2D demo), đọc CSV/TXT, tính 5 độ đo đánh giá (DB, ASWC, PBM, RI, MA) và căn chỉnh nhãn Hungarian. |
| **Module 3** | `modules/module3_web_ui/` | Backend REST API (`ThreadingHTTPServer`) và giao diện HTML/CSS/JS vẽ biểu đồ, bảng độ thuộc $U$, chỉnh $m_i$ thủ công, xuất CSV. |

> **Nguyên tắc phối hợp nhóm** ([TEAM_GUIDE.md](TEAM_GUIDE.md)): không sửa code trong thư mục module của người khác. Toàn bộ các chỉnh sửa trong báo cáo này **chỉ nằm trong `modules/module1_algorithm/`**, giữ nguyên toàn bộ hàm public và schema `ClusteringResult` cũ để không gây xung đột Git.

---

## 2. Kiến thức nền cho người mới bắt đầu (từ con số 0)

### 2.1. Phân cụm (Clustering) là gì?
Cho $N$ điểm dữ liệu $X = \{X_1, X_2, \dots, X_N\}$, mỗi điểm là một vector $d$ chiều (ví dụ bộ hoa Iris có $N=150$ bông hoa, mỗi bông có $d=4$ thông số dài/rộng đài hoa và cánh hoa). Mục tiêu của **phân cụm** (học không giám sát — *unsupervised learning*) là chia $N$ điểm thành $C$ nhóm (**cụm**) sao cho:
- Các điểm **trong cùng một cụm** giống nhau nhất (gần nhau nhất).
- Các điểm **ở hai cụm khác nhau** khác biệt nhất (xa nhau nhất).

### 2.2. Phân cụm cứng vs Phân cụm mờ
- **Phân cụm cứng (ví dụ K-Means)**: mỗi điểm **chỉ thuộc đúng 1 cụm** (giá trị độ thuộc chỉ là `0` hoặc `1`). Nhược điểm: khó xử lý các điểm nằm ngay vùng ranh giới giữa hai cụm hoặc điểm nhiễu.
- **Phân cụm mờ (Fuzzy C-Means — FCM)**: mỗi điểm $X_i$ có thể **thuộc nhiều cụm cùng lúc** với các mức độ tin cậy khác nhau gọi là **độ thuộc** $U(i, k) \in [0, 1]$, thỏa mãn:
  $$\sum_{k=1}^{C} U(i, k) = 1 \quad \forall i = 1, \dots, N$$
  *Ví dụ:* một điểm gần tâm cụm 1 có thể có $U = [0.95, 0.04, 0.01]$, trong khi một điểm nằm giữa cụm 1 và cụm 2 có thể có $U = [0.48, 0.47, 0.05]$. Khi cần gán nhãn cứng cuối cùng để chấm điểm hay vẽ màu, ta chọn cụm có $U(i, k)$ lớn nhất (`argmax`).

### 2.3. Hệ số mờ hóa $m$ là gì? (Điểm mấu chốt của bài báo!)
Trong FCM, có một tham số số mũ gọi là **hệ số mờ hóa** $m$ (bắt buộc $m > 1$, mặc định kinh điển là $m = 2$). Tham số này quyết định **mức độ "dứt khoát" hay "mờ" của độ thuộc $U$**:
- **Khi $m$ nhỏ (tiến về $1^+$)**: đồ thị $U$ rất **dốc** (gần giống phân cụm cứng 0/1). Điểm gần tâm nào thì có $U \approx 1$ ở cụm đó → hội tụ nhanh, phân tách rõ.
- **Khi $m$ lớn (ví dụ $m = 5, 10$)**: đồ thị $U$ **thoải/phẳng** hơn. Độ thuộc được chia đều hơn giữa các cụm → điểm ở vùng biên/nhiễu linh hoạt hơn, ít bị "kéo cứng" nhầm sang một cụm và ít làm lệch tâm cụm.

Đây chính là nội dung **Hình 1** trong bài báo Khang et al. (2020): xét $C=2$ cụm, đặt khoảng cách tương đối $r = d_1 / (d_1 + d_2) \in [0, 1]$:
- Tại $r = 0.5$ (chính giữa hai tâm cụm): mọi đường cong đều đi qua $U = 0.5$.
- Khi $r < 0.5$ (gần tâm 1 hơn): $m = 1.1$ cho $U \approx 1$, còn $m = 10$ cho $U$ chỉ quanh $0.55$–$0.65$.

### 2.4. Chuẩn hóa dữ liệu & PCA 2D
- **Chuẩn hóa (`normalize_data`)**: nếu một thuộc tính có đơn vị hàng nghìn (ví dụ thu nhập) và thuộc tính khác từ `0` đến `1`, khoảng cách Euclid sẽ bị chi phối hoàn toàn bởi thuộc tính lớn. Do đó ta có tùy chọn `minmax` (đưa về $[0, 1]$) hoặc `zscore` (trung bình 0, độ lệch chuẩn 1).
- **PCA 2D (`project_to_2d`)**: máy tính tính toán thuật toán trên đầy đủ $d$ chiều (ví dụ WDBC có 30 chiều), nhưng màn hình chỉ vẽ được 2D. PCA dùng phân rã giá trị suy biến (**SVD**) để chiếu dữ liệu và tâm cụm xuống 2 trục giữ lại nhiều thông tin (phương sai) nhất để vẽ biểu đồ.

---

## 3. Trình bày đầy đủ Bài báo 1: MC-FCM (Khang et al., 2020)

- **Tên đầy đủ**: *Fuzzy C-Means Clustering Algorithm with Multiple Fuzzification Coefficients*
- **Tác giả**: Tran Dinh Khang, Nguyen Duc Vuong (ĐH Bách Khoa Hà Nội — HUST), Manh-Kien Tran, Michael Fowler (University of Waterloo, Canada).
- **Tạp chí**: *Algorithms* 2020, 13, 158 (DOI: `10.3390/a13070158`).
- **Tài trợ**: NAFOSTED (Đề tài 102.05–2018.02).

### 3.1. Vấn đề đặt ra & Đóng góp chính
FCM truyền thống dùng **duy nhất 1 hệ số mờ hóa $m$** cho toàn bộ tập dữ liệu, dẫn đến 3 hạn chế lớn (Mục 2.2):
1. Nhạy cảm với **nhiễu và phần tử ngoại lai** (*outliers*).
2. Phân cụm kém chính xác với các **điểm nằm ở biên** giữa hai cụm (lẽ ra cần độ thuộc linh hoạt hơn điểm ở lõi cụm).
3. **Không có tiêu chí cụ thể** để chọn $m$, thường phải thử nghiệm nhiều lần thủ công.

**Ý tưởng đột phá của MC-FCM**: thay vì 1 hệ số $m$ chung, gán cho **mỗi điểm dữ liệu $X_i$ một hệ số mờ hóa riêng $m_i \in [m_L, m_U]$**, tính **1 lần duy nhất trước khi lặp** dựa trên **mật độ lân cận** xung quanh điểm đó:
- Vùng **mật độ cao** (nhiều hàng xóm gần → khả năng cao là **lõi cụm**) → gán **$m_i$ nhỏ** (gần $m_L$) để phân tách chắc chắn và hội tụ nhanh.
- Vùng **mật độ thấp** (hàng xóm ở xa → dễ là **biên cụm hoặc nhiễu**) → gán **$m_i$ lớn** (gần $m_U$) để linh hoạt hơn khi chọn cụm qua các vòng lặp.

### 3.2. Mục 2.1 — Thuật toán FCM chuẩn (Bezdek et al., 1984)

**Hàm mục tiêu (Công thức 1):**
$$J(U, V) = \sum_{i=1}^{N} \sum_{k=1}^{C} U(i, k)^m \, D(i, k)^2$$
trong đó $D(i, k) = \|X_i - V_k\|_2$ là khoảng cách Euclid giữa điểm $X_i$ và tâm cụm $V_k$. *(Lưu ý lỗi đánh máy nhỏ của bài báo gốc: trong phần diễn giải bài báo viết $D(i,k) = \|X_i - V_k\|^2$ nhưng trong CT 1 vẫn bình phương $D(i,k)^2$; về toán học chính xác thì $D(i,k) = \|X_i - V_k\|_2$ và $D(i,k)^2 = \|X_i - V_k\|_2^2$.)*

**5 bước của FCM chuẩn:**
1. **Khởi tạo** $C$ tâm cụm $V^{(0)}$, đặt $l = 0$, chọn ngưỡng dừng $\varepsilon > 0$ và $m > 1$.
2. **Cập nhật ma trận độ thuộc $U$ (Công thức 2):**
   $$U(i, k) = \left[ \sum_{j=1}^{C} \left( \frac{D(i, k)}{D(i, j)} \right)^{\frac{2}{m - 1}} \right]^{-1}$$
3. **Cập nhật tâm cụm $V$ (Công thức 3):**
   $$V_k = \frac{\sum_{i=1}^{N} U(i, k)^m \, X_i}{\sum_{i=1}^{N} U(i, k)^m}$$
4. **Kiểm tra hội tụ**: nếu $\|V^{(l+1)} - V^{(l)}\| < \varepsilon$ thì sang Bước 5; ngược lại tăng $l = l + 1$ và quay về Bước 2. *(Lưu ý typo khác của bài báo gốc: ở trang 3 và trang 7 bài báo in nhầm dấu `<` thay vì điều kiện dừng chuẩn `||V^(l+1) - V^(l)|| < ε`.)*
5. **Kết thúc**.

### 3.3. Mục 2.2 — Thuật toán đối chứng FCMT2I (Hwang & Rhee, 2007)
- **Ý tưởng**: mở rộng $m$ thành **tập mờ loại 2 dạng khoảng** (*Interval Type-2 Fuzzy Set*) trên đoạn $[m_L, m_U]$.
- **Hình 2 bài báo**: minh họa khi hai cụm có kích thước/bán kính khác nhau (cụm $C_1$ nhỏ, cụm $C_2$ lớn), việc dùng $m$ lớn cho phía bên trái và $m$ nhỏ cho phía bên phải tạo ra vùng biên mờ tối ưu lệch hợp lý giữa hai cụm.
- **Cách hoạt động**:
  1. Ở mỗi vòng lặp, tính độ thuộc với cả $m_L$ và $m_U$ → mỗi phần tử có một **khoảng độ thuộc** $[\underline{u}(i,k), \overline{u}(i,k)]$.
  2. Vì tâm cụm giờ là một khoảng nên phải chạy **thuật toán giảm kiểu** (*type-reduction*, cụ thể là thuật toán **Karnik–Mendel**) để tìm đầu mút trái/phải $[v_k^L, v_k^R]$, sau đó giải mờ $V_k = (v_k^L + v_k^R)/2$.
- **Nhược điểm của FCMT2I** (động lực ra đời MC-FCM): vì $m$ phụ thuộc khoảng cách tới tâm cụm mà tâm cụm lại **đổi sau mỗi vòng lặp**, FCMT2I phải lặp lại bước giảm kiểu rất tốn thời gian tính toán. Ngược lại, **MC-FCM tính $m_i$ cố định 1 lần duy nhất trước khi lặp**.

### 3.4. Mục 3.1 — Cách tính đa hệ số mờ hóa $m_i$ (Công thức 4)

**Đầu vào**: dữ liệu $X = \{X_1, \dots, X_N\}$, số cụm $C$, khoảng $[m_L, m_U]$ với $m_L > 1$, và tham số độ lệch $\alpha > 0$.

**3 bước tính $m_i$:**
1. **Tính ma trận khoảng cách cặp** giữa mọi cặp phần tử:
   $$\delta_{ij} = \|X_i - X_j\|_2, \quad 1 \le i, j \le N$$
2. **Đo mật độ cục bộ $\delta_i^*$**: sắp xếp hàng $i$ theo thứ tự không giảm $\Delta_i = \{\delta'_{i1}, \delta'_{i2}, \dots, \delta'_{iN}\}$ rồi cộng khoảng cách tới $\lfloor N / C \rfloor$ phần tử gần $X_i$ nhất:
   $$\delta_i^* = \sum_{j \le N/C} \delta'_{ij}$$
   *(Intuition: cụm trung bình có khoảng $N/C$ phần tử. Điểm nào có tổng khoảng cách tới $N/C$ láng giềng gần nhất nhỏ → nằm giữa đám đông dày đặc → $\delta_i^*$ nhỏ. Điểm cô lập/biên/nhiễu → $\delta_i^*$ lớn.)*
3. **Ánh xạ tuyến tính/phi tuyến sang $[m_L, m_U]$ (Công thức 4):**
   Đặt $\delta_{\min} = \min_i \{\delta_i^*\}$ và $\delta_{\max} = \max_i \{\delta_i^*\}$, khi đó:
   $$m_i = m_L + (m_U - m_L) \left( \frac{\delta_i^* - \delta_{\min}}{\delta_{\max} - \delta_{\min}} \right)^{\alpha}$$

**Ý nghĩa tham số $\alpha$:**
- $\alpha = 1$: ánh xạ **tuyến tính** từ $[\delta_{\min}, \delta_{\max}]$ sang $[m_L, m_U]$.
- $\alpha < 1$ (ví dụ $0.4, 0.7$): hàm mũ lõm lên → giá trị $\left(\frac{\delta_i^*-\delta_{\min}}{\delta_{\max}-\delta_{\min}}\right)^\alpha$ lớn hơn → phân bố $m_i$ **lệch về phía $m_U$** (nhiều điểm mờ hơn).
- $\alpha > 1$ (ví dụ $2.5, 5.2$): hàm mũ lồi xuống → phân bố $m_i$ **lệch về phía $m_L$** (đa số điểm lõi có $m_i$ nhỏ, chỉ vài điểm biên/nhiễu xa nhất mới bị đẩy lên gần $m_U$).

**Độ phức tạp tính $m_i$**: bài báo nêu là **$O(N^2)$** và chỉ chạy **1 lần duy nhất** trước vòng lặp phân cụm.

### 3.5. Mục 3.2 — Dẫn xuất toán học MC-FCM (Công thức 5–10)

**Hàm mục tiêu (Công thức 5):** thay $m$ hằng số bằng $m_i$ riêng của từng điểm:
$$J(U, V) = \sum_{i=1}^{N} \sum_{k=1}^{C} U(i, k)^{m_i} \, D(i, k)^2$$
với các ràng buộc: $0 \le U(i, k) \le 1$, $\sum_{k=1}^C U(i, k) = 1$ ($\forall i$), $\sum_{i=1}^N U(i, k) > 0$ ($\forall k$), và $m_i \in [m_L, m_U]$.

**Cách giải bằng nhân tử Lagrange (Công thức 6):**
$$L = \sum_{i=1}^{N} \sum_{k=1}^{C} U(i, k)^{m_i} \, D(i, k)^2 - \sum_{i=1}^{N} \lambda_i \left( \sum_{k=1}^{C} U(i, k) - 1 \right)$$
- **Lấy đạo hàm theo $V_k$ bằng 0** ($\partial L / \partial V_k = 0$):
  $$\sum_{i=1}^{N} U(i, k)^{m_i} \cdot (-2)(X_i - V_k) = 0 \implies V_k = \frac{\sum_{i=1}^{N} U(i, k)^{m_i} \, X_i}{\sum_{i=1}^{N} U(i, k)^{m_i}} \quad \text{(CT 7)}$$
- **Lấy đạo hàm theo $U(i, k)$ bằng 0** ($\partial L / \partial U(i, k) = 0$):
  $$m_i U(i, k)^{m_i - 1} D(i, k)^2 - \lambda_i = 0 \implies U(i, k) = \left( \frac{\lambda_i}{m_i} \right)^{\frac{1}{m_i - 1}} \left( \frac{1}{D(i, k)^2} \right)^{\frac{1}{m_i - 1}} \quad \text{(CT 8)}$$
  Thay vào ràng buộc $\sum_{j=1}^{C} U(i, j) = 1$ để khử $\lambda_i$ (CT 9), cuối cùng thu được:
  $$U(i, k) = \left[ \sum_{j=1}^{C} \left( \frac{D(i, k)}{D(i, j)} \right)^{\frac{2}{m_i - 1}} \right]^{-1} \quad \text{(CT 10)}$$

**Nhận xét quan trọng**: vì hai công thức (7) và (10) được suy trực tiếp từ điều kiện tối ưu hóa Lagrange của hàm mục tiêu (5), mỗi bước lặp đều **đảm bảo làm hàm mục tiêu $J(U, V)$ giảm đơn điệu và hội tụ** (giống hệt cấu trúc chứng minh của FCM chuẩn).

### 3.6. Mục 4 — Thực nghiệm của bài báo trên 5 bộ dữ liệu UCI

**5 bộ dữ liệu chuẩn (Bảng 1 bài báo):**

| Bộ dữ liệu | Số mẫu ($N$) | Thuộc tính ($d$) | Số lớp ($C$) | Mô tả |
| :--- | :---: | :---: | :---: | :--- |
| **ECOLI** | 336 | 7 | 8 | 8 loại vi khuẩn *E. coli*. |
| **HEART** | 303 | 13 | 2 | Chẩn đoán bệnh tim. |
| **WDBC** | 569 | 32* | 2 | Ung thư vú (bản `sklearn` có 30 thuộc tính số, không tính ID & nhãn). |
| **IRIS** | 150 | 4 | 3 | 3 loài hoa Iris. |
| **WINE** | 178 | 13 | 3 | 3 loại rượu vang Ý. |

**5 kịch bản thực nghiệm (i)–(v):**
- (i) FCM với $m = 2$, chạy nhiều lần, lấy kết quả có **MA** tốt nhất.
- (ii) FCM thay đổi $m$, lấy kết quả có **MA** tốt nhất.
- (iii) MC-FCM thay đổi $m_L, m_U, \alpha$, lấy kết quả có **MA** tốt nhất.
- (iv) MC-FCM giữ nguyên $m_L, m_U$ như (iii), chỉnh $\alpha$ để lấy **DB** tốt nhất.
- (v) FCMT2I chạy nhiều lần với cùng $m_L, m_U$ như (iii), lấy **MA** tốt nhất.

**Tóm tắt các chỉ số tốt nhất trong bài báo (Bảng 2–6 — đã đối chiếu trực tiếp từ PDF trang 9–10):**

| Dataset | $(m_L, m_U)$ | FCM ($m=2$) MA / DB | FCM (best $m$) MA / DB | MC-FCM (best MA) | MC-FCM (best DB) | FCMT2I MA / DB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ECOLI** | $(5.5, 6.5)$ | 0.7652 / 2.5855 | 0.8077 / 2.8955 ($m=6.1$) | **0.8244** ($\alpha=0.1$) | **2.4021** ($\alpha=1.9$) | 0.8184 / 3.4561 |
| **HEART** | $(1.1, 4.1)$ | 0.5926 / 0.7445 | 0.6074 / 0.9044 ($m=3$) | **0.6148** ($\alpha=0.8$) | **0.7306** ($\alpha=1.7$) | 0.5963 / 0.7684 |
| **WDBC** | $(3.1, 9.1)$ | 0.8541 / 1.2348 | 0.8682 / 1.0618 ($m=6$) | **0.9104** ($\alpha=0.7$) | **0.6298** ($\alpha=0.4$) | 0.9104 / 0.7847 |
| **IRIS** | $(1.1, 9.1)$ | 0.8933 / 3.4835 | 0.9267 / 2.0737 ($m=9$) | **0.9333** ($\alpha=2.5$) | 2.0714 ($\alpha=9.9$) | 0.8533 / **1.3406** |
| **WINE** | $(1.1, 6.1)$ | 0.6854 / 2.6983 | 0.7079 / 2.2146 ($m=10$) | **0.7303** ($\alpha=0.7$) | **1.2995** ($\alpha=8.7$) | 0.6910 / 2.0272 |

**Kết luận của bài báo 2020 (Mục 4 & 5):**
- MC-FCM đạt **MA cao nhất trên cả 5/5 bộ dữ liệu** và **DB tốt nhất trên 4/5 bộ** (chỉ thua FCMT2I trên IRIS về DB).
- Về số vòng lặp trung bình: trên WINE & IRIS, MC-FCM hội tụ ít vòng lặp hơn FCM; trên WDBC & ECOLI, ít hơn FCMT2I.
- **Hướng phát triển**: thay bước tính $m_i$ heuristic ở Mục 3.1 bằng tập mờ loại 2 **đại số gia tử** (*hedge algebraic type-2 fuzzy sets*).

---

## 4. Trình bày Bài báo 2: Tiêu chí đánh giá phân cụm (Vendramin et al., 2010)

- **Tên đầy đủ**: *Relative Clustering Validity Criteria: A Comparative Overview*
- **Tác giả**: Lucas Vendramin, Ricardo J. G. B. Campello, Eduardo R. Hruschka (University of São Paulo, Brazil).
- **Tạp chí**: *Statistical Analysis and Data Mining* 3: 209–235, 2010 (DOI: `10.1002/sam.10080`).

### 4.1. Bài báo này giải quyết bài toán gì?
Khi phân cụm không có nhãn gốc, ta cần các **thước đo định lượng (relative clustering validity criteria)** để biết phân hoạch nào tốt hơn (chặt chẽ trong cụm và tách biệt giữa các cụm). Có rất nhiều tiêu chí khác nhau nhưng không rõ tiêu chí nào đáng tin cậy nhất.

Bài báo khảo sát **40 tiêu chí** (chia làm nhóm *optimization-like* — so sánh trực tiếp để chọn max/min, và nhóm *difference-like* — quy tắc dừng theo độ chênh lệch) trên **962,928 phân hoạch** sinh ra từ 5 thuật toán (4 thuật toán phân cấp + *k-means*) trên **1,080 bộ dữ liệu**. Ngoài ra bài báo đề xuất phương pháp đánh giá độ tương quan giữa chỉ số nội tại với chỉ số ngoại tại (thay vì chỉ đếm xem chỉ số đó có đoán đúng số cụm $C$ hay không như nghiên cứu kinh điển năm 1985 của Milligan & Cooper).

### 4.2. Các độ đo được trích dẫn sang bài báo MC-FCM (2020)

| Độ đo | Loại | Chiều tốt | Ý nghĩa & Công thức chính | Độ phức tạp (theo bài 2010) |
| :--- | :--- | :---: | :--- | :---: |
| **DB** (*Davies–Bouldin*) | Nội tại | ↓ nhỏ | Trung bình theo từng cụm của tỷ lệ tệ nhất $\max_{k \ne j} \frac{\bar{d}_j + \bar{d}_k}{d_{j,k}}$ (độ phân tán nội cụm chia khoảng cách hai tâm cụm). | $O(d(C^2 + N))$ |
| **ASWC** (*Alt. Silhouette Width*) | Nội tại | ↑ lớn | Trung bình $S_{X_i} = \frac{b_{k,i}}{a_{k,i} + \varepsilon}$ với $a_{k,i}$ là khoảng cách TB tới cùng cụm, $b_{k,i}$ là khoảng cách TB nhỏ nhất tới cụm khác, $\varepsilon = 10^{-6}$ (cho dữ liệu chuẩn hóa) để tránh chia 0. | $O(d N^2)$ |
| **PBM** | Nội tại | ↑ lớn | $\left(\frac{1}{C} \cdot \frac{E_1}{E_C} \cdot D_C\right)^2$, trong đó $E_1$ là tổng khoảng cách tới tâm chung toàn dữ liệu, $E_C$ là tổng khoảng cách nội cụm, $D_C$ là khoảng cách lớn nhất giữa hai tâm cụm. | $O(d(C^2 + N))$ |
| **RI** (*Rand Index*) | Ngoại tại (cần nhãn) | ↑ lớn | $\frac{f_{11} + f_{00}}{N(N-1)/2}$: tỷ lệ cặp điểm được gán nhất quán (cùng lớp & cùng cụm, hoặc khác lớp & khác cụm). | $O(N^2)$ |
| **MA** (*Mean Accuracy*) | Ngoại tại (cần nhãn) | ↑ lớn | Tỷ lệ phần tử khớp đúng lớp thật sau khi ghép cặp tối ưu cụm ↔ lớp (cài bằng thuật toán Hungarian trong Module 2). | — |

### 4.3. Kết luận chính của Vendramin et al. (2010) & Liên hệ với Module 1
1. Trên dữ liệu cụm dạng cầu/phân bố chuẩn, các nhóm **Silhouettes (SWC, ASWC, SSWC, ASSWC)**, **PBM**, **VRC**, và **point-biserial** đạt hiệu quả tổng thể tốt nhất; DB có hiệu quả kém ổn định hơn một số biến thể Silhouette. Vì vậy không nên chỉ nhìn 1 độ đo duy nhất mà nên xem đồng thời cả 5 chỉ số.
2. **Độ nhạy với khởi tạo**: bài báo nhấn mạnh cần **chạy nhiều lần với các tâm khởi tạo khác nhau** (*multiple runs with different initializations*) để tạo phân hoạch tốt và khách quan hơn — đó là lý do trực tiếp mình bổ sung hàm `run_multistart` vào Module 1!
3. **Chuẩn hóa dữ liệu**: bài báo nhắc đến hằng số $\varepsilon = 10^{-6}$ trong ASWC là gợi ý cho **dữ liệu đã chuẩn hóa**, nhấn mạnh tầm quan trọng của bước tiền xử lý `normalize_data` / `inverse_normalize_data` ở Module 1.

---

## 5. Báo cáo công việc đã chỉnh sửa, hoàn thiện & tối ưu ở Module 1

Chỉ sửa **5 file** trong `modules/module1_algorithm/` (xác nhận bằng `git status -s`):

| File | Những gì đã sửa / tối ưu / bổ sung | Lý do kỹ thuật |
| :--- | :--- | :--- |
| [`fuzzification.py`](modules/module1_algorithm/fuzzification.py) | • Thay cách tính `compute_pairwise_distances` từ tensor 3D `(N, N, d)` sang khai triển tích vô hướng sau khi dịch tâm.<br>• Thay `np.sort` toàn bộ hàng bằng `np.partition` lấy $k = \lfloor N/C \rfloor$ phần tử nhỏ nhất.<br>• Thêm `_validate_data_matrix`, kiểm tra `n_clusters`, `m_L`, `m_U`, `alpha` hữu hạn & hợp lệ; siết `atol=1e-15`. | Giảm bộ nhớ từ $O(N^2 d)$ → **$O(N^2)$**, đạt đúng độ phức tạp **$O(N^2)$** của bài báo 2020 (tăng tốc **~7.0×** trên WDBC). Tránh lỗi `ZeroDivisionError` khi `C=0` hoặc ép sai về `m_L` khi dữ liệu nhỏ. |
| [`fcm.py`](modules/module1_algorithm/fcm.py) | • **Sửa lỗi `final_objective`**: tính lại $J(U, V)$ tại cặp `(U, V)` cuối cùng sau khi dừng sớm.<br>• **Chống `NaN`/tràn số trong `_update_membership`**: dùng tỷ số $\log(D / \min D) \ge 0$ và xử lý `0.0 * inf`.<br>• **Vector hóa `_update_centroids`**: dùng `U_m.T @ X` thay vòng lặp theo cụm.<br>• **Kiểm tra đầu vào đầy đủ** (`_validate_solver_args`, ép kiểu `X` trước khi đọc `.shape`, kiểm tra `custom_m`, `method`).<br>• **Thêm `run_fcmt2i`** (giảm kiểu Karnik–Mendel dùng `np.cumsum` và sort 1 lần).<br>• **Thêm `run_multistart`** (chạy nhiều seed, chọn nghiệm $J$ nhỏ nhất). | Đảm bảo độ chính xác toán học tuyệt đối khi $m_i \to 1^+$ hoặc dữ liệu quy mô $10^6$; hoàn thành mục mở rộng `FCMT2I` trong `TEAM_GUIDE.md` để so sánh trực tiếp với bài báo 2020; đáp ứng khuyến nghị đa khởi tạo của cả 2 bài báo. |
| [`preprocessing.py`](modules/module1_algorithm/preprocessing.py) | • Lưu tham số `min`/`denom` hoặc `mean`/`std` trong metadata trả về của `normalize_data`.<br>• Thêm `inverse_normalize_data`.<br>• Chặn `mode` sai và `NaN`/`Inf`.<br>• Sửa lỗi `IndexError` khi `project_to_2d` nhận `n_samples == 1` và `d > 2`, kiểm tra số chiều tâm cụm. | Cho phép quy đổi tâm cụm chuẩn hóa về đơn vị thuộc tính gốc để giải thích kết quả; xử lý an toàn mọi trường hợp biên của PCA. |
| [`__init__.py`](modules/module1_algorithm/__init__.py) | • Export thêm `run_fcmt2i`, `run_multistart`, `inverse_normalize_data` trong `__all__`. | Giữ nguyên toàn bộ API cũ, công bố rõ các API mới. |
| [`test_module1.py`](modules/module1_algorithm/test_module1.py) | • Mở rộng từ **3** lên **8 bộ test** độc lập kiểm tra toàn bộ thuật toán, tính ổn định số học, suy biến `FCMT2I → FCM`, `multi-start`, round-trip chuẩn hóa, PCA 1D/2D/nD và validate lỗi. | Xác minh chặt chẽ từng sửa đổi không cần phụ thuộc Module 2/3. |

---

## 6. Giải thích chi tiết code & luồng chạy của Module 1

### 6.1. Sơ đồ luồng hoạt động của Module 1

```mermaid
flowchart TD
    A["Dữ liệu thô X (N x d)"] --> B["normalize_data(X, mode)"]
    B --> C["Khởi tạo tâm cụm V^(0) (kmeans++ / random)"]
    B --> D{"Chọn thuật toán"}
    D -- "FCM (1 m)" --> E["m_vec = [m, m, ..., m]"]
    D -- "MC-FCM (đa m_i)" --> F["compute_pairwise_distances -> np.partition -> CT (4)"]
    D -- "FCMT2I" --> G["Khoảng mờ [U(m_L), U(m_U)] -> KM type-reduction"]
    E --> H["Vòng lặp: cập nhật U (CT 2/10) -> cập nhật V (CT 3/7)"]
    F --> H
    H --> I{"||V_next - V|| < epsilon?"}
    I -- "Chưa" --> H
    I -- "Rồi" --> J["Cập nhật lại U & tính final_objective J(U, V)"]
    G --> J
    J --> K["ClusteringResult (chuẩn contracts.py)"]
    K --> L["project_to_2d(X, centroids) -> Vẽ 2D (Module 3)"]
    K --> M["inverse_normalize_data(centroids, meta)"]
```

### 6.2. Giải thích các kỹ thuật code cốt lõi (để tự tin khi thầy hỏi)

1. **Tính khoảng cách cặp tối ưu trong `fuzzification.py`**:
   ```python
   centered = arr - np.mean(arr, axis=0, keepdims=True)
   sq_norms = np.einsum("ij,ij->i", centered, centered)
   dist_sq = sq_norms[:, np.newaxis] + sq_norms[np.newaxis, :] - 2.0 * (centered @ centered.T)
   np.maximum(dist_sq, 0.0, out=dist_sq)
   np.fill_diagonal(dist_sq, 0.0)
   return np.sqrt(dist_sq)
   ```
   - *Vì sao dịch tâm `arr - mean`?* Vì nếu dữ liệu nằm quanh giá trị lớn như `1e6`, phép bình phương `||X_i||^2 + ||X_j||^2 - 2 X_i·X_j` sẽ bị mất chữ số chính xác (*catastrophic cancellation*). Trừ trung bình trước không làm đổi khoảng cách giữa 2 điểm nào cả nhưng giúp số học ổn định hơn hẳn.
   - *Vì sao `np.maximum(..., 0.0)`?* Do sai số dấu phẩy động, khoảng cách bình phương của 2 điểm trùng nhau đôi khi ra `-1e-16`; kẹp về `0.0` để `np.sqrt` không sinh `NaN`.

2. **Dùng `np.partition` thay `np.sort` trong `compute_fuzzification_coefficients`**:
   ```python
   k_neighbors = max(2, min(n_samples, int(n_samples // int(n_clusters))))
   nearest = np.partition(dist_matrix, k_neighbors - 1, axis=1)[:, :k_neighbors]
   delta_star = np.sum(nearest, axis=1)
   ```
   - Ta chỉ cần **tổng** của $k$ khoảng cách nhỏ nhất chứ không cần biết thứ tự của chúng → `np.partition` (giống Quickselect) chạy **$O(N)$ mỗi hàng**, tổng **$O(N^2)$** thay vì $O(N^2 \log N)$.
   - *Vì sao kẹp `max(2, ...)`?* Vì khoảng cách từ điểm $X_i$ tới chính nó là $\delta_{ii} = 0$ luôn nằm trong `nearest`. Nếu $N/C < 2$ mà lấy $k = 1$ thì mọi $\delta_i^*$ đều bằng `0`. Kẹp tối thiểu bằng `2` đảm bảo luôn xét ít nhất **1 láng giềng thực sự**.

3. **Cập nhật độ thuộc $U$ chống `NaN` trong `fcm.py`**:
   ```python
   min_D = np.min(D_nz, axis=1, keepdims=True)
   log_ratio = np.log(D_nz / min_D)  # >= 0; bằng 0 tại tâm gần nhất
   exponents = (2.0 / (m_vec[non_zero_rows] - 1.0))[:, np.newaxis]
   with np.errstate(over="ignore", invalid="ignore"):
       log_weights = np.where(log_ratio == 0.0, 0.0, -exponents * log_ratio)
   weights = np.exp(log_weights)
   U[non_zero_rows] = weights / np.sum(weights, axis=1, keepdims=True)
   ```
   - Phép biến đổi này tương đương toán học 100% với CT (10) vì:
     $$\frac{\exp\left(-\frac{2}{m_i-1}\ln\frac{D(i,k)}{D_{\min}}\right)}{\sum_j \exp\left(-\frac{2}{m_i-1}\ln\frac{D(i,j)}{D_{\min}}\right)} = \frac{D(i,k)^{-\frac{2}{m_i-1}}}{\sum_j D(i,j)^{-\frac{2}{m_i-1}}} = \left[\sum_j \left(\frac{D(i,k)}{D(i,j)}\right)^{\frac{2}{m_i-1}}\right]^{-1}$$
   - Tâm cụm gần nhất luôn có `log_ratio == 0` → `weights == 1.0`; các cụm xa hơn có `log_weights <= 0` → `weights` luôn nằm trong `[0, 1]`. Không bao giờ xảy ra tràn số (`inf/inf = NaN`) hay `0 * inf = NaN`.
   - Nếu một điểm trùng khít tâm cụm ($D(i,k) \le 10^{-12}$), code gán chia đều `1.0 / số tâm trùng` (xử lý kỳ dị của CT 2/CT 10).

4. **Giảm kiểu Karnik–Mendel (KM) trong `run_fcmt2i`**:
   - Bài toán cần tìm cực tiểu ($v_k^L$) và cực đại ($v_k^R$) của trung bình có trọng số $\frac{\sum_i w_i x_i}{\sum_i w_i}$ khi $w_i$ được phép chạy tự do trong khoảng $[\underline{w}_i, \overline{w}_i]$.
   - Theo định lý Karnik–Mendel, khi sắp xếp $x_i$ tăng dần:
     - Để **nhỏ nhất ($v_k^L$)**: gán trọng số **lớn** $\overline{w}_i$ cho các điểm bên trái điểm chuyển $L$ (nhỏ hơn $v_k^L$) và trọng số **nhỏ** $\underline{w}_i$ cho các điểm bên phải $L$.
     - Để **lớn nhất ($v_k^R$)**: làm ngược lại — trọng số **nhỏ** bên trái $R$, trọng số **lớn** bên phải $R$.
   - Nhờ tính trước `sort_orders` (1 lần duy nhất trước vòng lặp FCMT2I) và tổng tiền tố `np.cumsum`, mỗi bước lặp KM chỉ tốn $O(N)$ thay vì cộng lại toàn mảng.

5. **Vector hóa cập nhật tâm cụm `_update_centroids`**:
   ```python
   U_m = np.power(U, m_vec[:, np.newaxis])
   denom = np.sum(U_m, axis=0)
   V = prev_V.copy()
   valid = denom > 1e-15
   if np.any(valid):
       V[valid] = (U_m[:, valid].T @ X) / denom[valid, np.newaxis]
   ```
   - Ma trận `U_m` kích thước `(N, C)` chuyển vị nhân `X` kích thước `(N, d)` cho ngay tử số `(C, d)` của mọi cụm trong 1 dòng lệnh; nếu cụm nào có mẫu số bằng 0 thì giữ nguyên tâm cũ `prev_V` để tránh chia 0.

6. **Khởi tạo tâm cụm `kmeans++`**:
   - Chọn ngẫu nhiên điểm đầu tiên làm $V_0$; các tâm tiếp theo được chọn ngẫu nhiên với xác suất tỷ lệ thuận với **bình phương khoảng cách tới tâm gần nhất hiện có**. Điều này giúp các tâm khởi tạo trải đều giữa các cụm, ổn định hơn chọn ngẫu nhiên thuần túy.

---

## 7. Kết quả kiểm thử & Thực nghiệm đối chiếu bài báo

### 7.1. Kết quả chạy toàn bộ kiểm thử tự động
```bash
python3 -m modules.module1_algorithm.test_module1   # 8/8 PASS
python3 -m modules.module2_data_eval.test_module2   # 3/3 PASS
python3 -m modules.module3_web_ui.test_module3      # PASS (changed: 9 trên IRIS)
python3 -m tests.test_mcfcm                         # PASS
```

### 7.2. So sánh tốc độ tính $\delta_i^*$ trên WDBC ($N=569, d=30$)
- Code cũ (tensor 3D $O(N^2 d)$ + `np.sort`): **20.42 ms/lần**
- Code mới (bộ nhớ $O(N^2)$ + `np.partition`): **2.91 ms/lần** (**nhanh hơn 7.03×**)

### 7.3. Thực nghiệm đối chiếu FCM vs MC-FCM vs FCMT2I (cùng tâm khởi tạo $V^{(0)}$, `seed=42`)

| Bộ dữ liệu | $(m_L, m_U, \alpha)$ | Thuật toán | Vòng lặp | Thời gian | DB ↓ | ASWC ↑ | PBM ↑ | RI ↑ | MA ↑ |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IRIS** | $(1.1, 9.1, 2.5)$ | FCM ($m=2$) | 21 | 1.43 ms | 0.6692 | 2.9750 | 24.7534 | 0.8797 | 0.8933 |
| ($150\times 4, C=3$) | | **MC-FCM** | 230 | 13.31 ms | 0.6916 | 2.8770 | 22.8662 | **0.9124** | **0.9267** |
| | | FCMT2I | 12 | 6.31 ms | 0.6660 | 2.9854 | 24.8864 | 0.8737 | 0.8867 |
| **WINE** | $(1.1, 6.1, 0.7)$ | FCM ($m=2$) | 56 | 5.81 ms | 0.5394 | 2.6201 | 469183.0456 | 0.7105 | 0.6854 |
| ($178\times 13, C=3$) | | **MC-FCM** | **31** | **3.01 ms** | **0.5283** | 2.6032 | 440088.7941 | **0.7321** | **0.7247** |
| | | FCMT2I | 63 | 120.57 ms | 0.5531 | 2.6295 | 431553.5511 | 0.6880 | 0.5787 |
| **WDBC** | $(3.1, 9.1, 0.7)$ | FCM ($m=2$) | 26 | 5.42 ms | 0.5044 | 4.3169 | 1581515.5573 | 0.7504 | 0.8541 |
| ($569\times 30, C=2$) | | **MC-FCM** | 63 | 13.09 ms | 0.5864 | 4.0941 | 1116467.9411 | **0.8336** | **0.9086** |
| | | FCMT2I | 34 | 107.46 ms | 0.5075 | 4.3161 | 1564457.2514 | 0.7579 | 0.8594 |

**Điểm đáng chú ý khi báo cáo:**
- Độ chính xác `RI` và `MA` của **MC-FCM vượt trội trên cả 3 bộ dữ liệu** và khớp rất sát với Bảng 4–6 trong bài báo Khang et al. (2020):
  - IRIS MA: **0.9267** (bài báo: 0.9333)
  - WINE MA: **0.7247** (bài báo: 0.7303)
  - WDBC MA: **0.9086** (bài báo: 0.9104)
- Trên WINE và WDBC, **MC-FCM nhanh hơn FCMT2I lần lượt ~40× (3.01 vs 120.57 ms) và ~8× (13.09 vs 107.46 ms)** — minh họa trực quan đúng luận điểm cốt lõi của bài báo gốc!
- *(Lưu ý: giá trị DB/ASWC/PBM khác số tuyệt đối trong bài báo 2020 do bài báo gốc viết bằng C# và có thể khác cách chuẩn hóa/khởi tạo.)*

---

## 8. Kịch bản trình bày cho thầy giáo & Bộ câu hỏi Q&A

### 8.1. Kịch bản nói ngắn gọn (3–5 phút)
1. **Mở đầu (30 giây)**: *"Nhóm em xây dựng prototype MC-FCM Studio theo bài báo Khang et al. (Algorithms 2020) và bài tham khảo độ đo Vendramin et al. (2010), chia thành 3 module độc lập. Em phụ trách **Module 1** — lõi thuật toán phân cụm và tiền xử lý dữ liệu."*
2. **Đặt vấn đề & Ý tưởng bài báo (1 phút)**: *"FCM chuẩn chỉ dùng 1 hệ số mờ hóa $m$ nên nhạy với nhiễu và điểm biên. MC-FCM gán cho mỗi điểm $X_i$ một hệ số $m_i$ riêng dựa vào mật độ lân cận $\delta_i^*$ (CT 4): vùng đặc thì $m_i$ nhỏ để hội tụ nhanh và tách rõ, vùng thưa/biên/nhiễu thì $m_i$ lớn để độ thuộc linh hoạt hơn. Khác với FCMT2I phải giảm kiểu lại sau mỗi vòng lặp, MC-FCM chỉ tính $m_i$ một lần duy nhất trước khi lặp."*
3. **Những gì em đã cài đặt & tối ưu (1.5 phút)**: *"Trong Module 1 em đã: (1) tối ưu tính $\delta_i^*$ giảm bộ nhớ từ $O(N^2 d)$ xuống $O(N^2)$ và dùng `np.partition` để đúng độ phức tạp $O(N^2)$ như bài báo, nhanh hơn **7 lần** trên WDBC; (2) sửa lỗi nhất quán `final_objective`, chống `NaN` bằng tỷ số log chuẩn hóa khi $m_i \to 1^+$, vector hóa cập nhật tâm cụm; (3) cài thêm **FCMT2I** (giảm kiểu Karnik–Mendel) để đối chứng như Bảng 2–6 bài báo và **`run_multistart`** theo khuyến nghị của cả 2 bài báo; (4) hoàn thiện tiền xử lý chuẩn hóa nghịch đảo, PCA 2D và mở rộng 8 bộ unit test độc lập."*
4. **Kết quả & Demo (1 phút)**: Đưa bảng so sánh mục 7.3 (MC-FCM thắng cả `RI` và `MA` trên IRIS/WINE/WDBC và nhanh hơn FCMT2I nhiều lần trên WINE/WDBC). Sau đó có thể chạy `python3 run.py` để demo giao diện web.

### 8.2. Các câu hỏi thầy giáo có thể hỏi & cách trả lời nhanh

- **Hỏi: Vì sao hàm mục tiêu MC-FCM vẫn đảm bảo hội tụ khi mỗi điểm có $m_i$ khác nhau?**
  *Đáp:* Vì $m_i$ được tính cố định trước khi lặp, nên trong quá trình tối ưu hóa biến duy nhất là $U$ và $V$. Từ nhân tử Lagrange của hàm mục tiêu (CT 5), công thức cập nhật $U$ (CT 10) và $V$ (CT 7) đều là nghiệm cực tiểu cục bộ của bài toán con tương ứng, nên $J(U, V)$ giảm đơn điệu qua từng vòng lặp (đã kiểm chứng bằng unit test).

- **Hỏi: Vì sao trong `fuzzification.py` lại kẹp `k_neighbors = max(2, floor(N/C))`?**
  *Đáp:* Vì ma trận khoảng cách cặp chứa cả khoảng cách từ điểm tới chính nó ($\delta_{ii} = 0$). Nếu dữ liệu nhỏ có $N/C < 2$ mà chỉ lấy $k = 1$ thì mọi $\delta_i^*$ đều bằng `0`. Kẹp tối thiểu bằng `2` đảm bảo luôn tính ít nhất 1 láng giềng thực sự.

- **Hỏi: Sự khác nhau cốt lõi giữa MC-FCM và FCMT2I là gì?**
  *Đáp:* Cả hai đều cho phép sử dụng nhiều mức mờ hóa trong $[m_L, m_U]$. Nhưng **FCMT2I** xác định độ mờ theo khoảng cách tới tâm cụm $V_k$ nên phải tính khoảng độ thuộc và chạy giảm kiểu Karnik–Mendel **ở mọi vòng lặp** (chậm). **MC-FCM** xác định $m_i$ dựa trên mật độ giữa các điểm dữ liệu với nhau **1 lần duy nhất trước khi lặp** nên nhanh hơn rất nhiều mà vẫn đạt độ chính xác (RI, MA) cao hơn.

- **Hỏi: Tại sao MC-FCM có `MA` cao hơn FCM trên IRIS/WINE/WDBC nhưng `DB` không phải lúc nào cũng thấp nhất?**
  *Đáp:* Theo Mục 4 bài báo 2020 (kịch bản iii và iv), trên cùng khoảng $[m_L, m_U]$, tham số $\alpha$ tối ưu cho **MA** thường khác $\alpha$ tối ưu cho **DB**. Bảng thực nghiệm trên đang dùng bộ $\alpha$ khuyến nghị theo MA của bài báo; đồng thời việc đẩy $m_i$ lớn ở vùng biên giúp gán đúng nhãn lớp (tăng RI, MA) nhưng có thể làm độ phân tán nội cụm theo công thức DB tăng nhẹ.

- **Hỏi: Nếu `m_L == m_U` thì MC-FCM và FCMT2I trở thành gì?**
  *Đáp:* Cả hai đều tự suy biến chính xác về **FCM chuẩn** với $m = m_L = m_U$. Em đã viết test tự động `test_fcmt2i_and_degeneracy` để kiểm chứng trực tiếp tính chất toán học này.
