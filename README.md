# MC-FCM Studio — Phần mềm Demo Phân cụm Fuzzy C-Means với Đa hệ số mờ hóa ($m_i$)

Phần mềm cài đặt và trực quan hóa thuật toán **MC-FCM** (*Fuzzy C-Means Clustering Algorithm with Multiple Fuzzification Coefficients*) dựa trực tiếp trên bài báo:

> Tran Dinh Khang, Nguyen Duc Vuong, Manh-Kien Tran, Michael Fowler (2020),  
> *"Fuzzy C-Means Clustering Algorithm with Multiple Fuzzification Coefficients"*, **Algorithms 2020, 13, 158**.

## Tính năng chính
1. **Chế độ tham số mũ mờ hóa linh hoạt**:
   - **So sánh trực tiếp FCM vs MC-FCM** trên cùng tâm khởi tạo $V^{(0)}$ để thấy rõ sự thay đổi phân cụm, số điểm đổi cụm và chênh lệch độ đo hiệu năng.
   - **MC-FCM (Đa hệ số $m_i$)**: Tự động tính $m_i \in [m_L, m_U]$ theo mật độ lân cận $\delta_i^*$ và tham số $\alpha$ (Công thức 4), đồng thời hỗ trợ **chỉnh sửa $m_i$ thủ công cho từng phần tử** trong bảng kết quả.
   - **FCM chuẩn (1 hệ số $m$ cố định)**: Không thay đổi tham số mũ theo phần tử.
2. **Đầy đủ 5 độ đo hiệu năng theo Mục 4 bài báo**:
   - Nội tại (không cần nhãn): **DB** (Davies–Bouldin $\downarrow$), **ASWC** (Alternative Silhouette Width Criterion $\uparrow$), **PBM** ($\uparrow$).
   - Ngoại tại (khi dữ liệu có nhãn): **RI** (Rand Index $\uparrow$), **MA** (Mean Accuracy $\uparrow$).
3. **3 cách nhập dữ liệu đầu vào**:
   - **Dữ liệu mẫu có sẵn**: Đầy đủ **5 bộ UCI chuẩn trong Bảng 1 bài báo** (*ECOLI*, *HEART*, *WDBC*, *IRIS*, *WINE*), bộ kinh điển **RUSPINI (1970)**, 2 bộ 2D trực quan hóa đa mật độ/nhiễu và bộ Phân khúc khách hàng thực tế.
   - **Tải file lên**: Hỗ trợ `.csv`, `.txt`, `.tsv` (tự động nhận diện tiêu đề, lọc cột ID/STT, điền giá trị khuyết `?` và tách cột nhãn; có sẵn 5 bộ file mẫu trong thư mục `sample_datasets/`).
   - **Nhập thủ công**: Nhập trực tiếp trong bảng tọa độ hoặc **click trực tiếp lên biểu đồ 2D** để thêm điểm mới.
4. **Trực quan hóa rõ ràng & Xuất kết quả**:
   - Biểu đồ phân cụm 2D (tự động chiếu PCA nếu dữ liệu $> 2$ chiều), biểu diễn kích thước điểm theo $m_i$ và đánh dấu điểm đổi cụm.
   - Biểu đồ ánh xạ $\delta_i^* \to m_i$ (Công thức 4) và đường cong độ thuộc $U$ theo $m$ (Hình 1 bài báo).
   - Biểu đồ hội tụ hàm mục tiêu $J(U, V)$ và độ dịch chuyển tâm cụm.
   - Bảng chi tiết ma trận độ thuộc $U$ và nút **Xuất CSV kết quả**.

## Cách chạy phần mềm

Mở terminal tại thư mục dự án và chạy:

```powershell
python run.py
```

Trình duyệt sẽ tự động mở địa chỉ `http://127.0.0.1:8050`.

Chạy bộ kiểm thử tự động:

```powershell
python -m tests.test_mcfcm
```
