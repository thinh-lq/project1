# Hướng dẫn phân chia 3 Module độc lập cho nhóm 3 người

Dự án **MC-FCM Studio** được tách thành **3 module hoàn toàn độc lập** trong thư mục `modules/`, giao tiếp qua hợp đồng dữ liệu chung tại `modules/contracts.py`. Mỗi thành viên làm việc trên thư mục riêng, có bộ test độc lập riêng và không gây xung đột Git khi phát triển song song.

---

## Sơ đồ kiến trúc 3 Module

```
modules/
├── contracts.py                  # Hợp đồng dữ liệu chung (3 người thống nhất, ít thay đổi)
├── module1_algorithm/            # [NGƯỜI 1] Lõi thuật toán FCM & MC-FCM
│   ├── fuzzification.py          #   - Tính khoảng cách cặp, delta_i*, hệ số m_i (CT 4)
│   ├── fcm.py                    #   - Khởi tạo tâm V^(0), chạy FCM (CT 1-3) & MC-FCM (CT 5,7,10)
│   ├── preprocessing.py          #   - Chuẩn hóa (Min-Max, Z-Score) & chiếu PCA 2D
│   └── test_module1.py           #   - Unit test độc lập cho Module 1
├── module2_data_eval/            # [NGƯỜI 2] Dữ liệu & Đánh giá hiệu năng
│   ├── datasets.py               #   - Dữ liệu mẫu UCI (IRIS, WINE, WDBC), 2D Demo & đọc CSV/TXT
│   ├── metrics.py                #   - 5 độ đo bài báo (DB, ASWC, PBM, RI, MA) & khớp nhãn Hungarian
│   └── test_module2.py           #   - Unit test độc lập cho Module 2
└── module3_web_ui/               # [NGƯỜI 3] Giao diện Web & REST API
    ├── server.py                 #   - Web Server & REST API kết nối Module 1 và Module 2
    ├── static/                   #   - Giao diện HTML/CSS/JS (biểu đồ, bảng U, chỉnh m_i, xuất CSV)
    └── test_module3.py           #   - Test độc lập HTTP API & giao diện
```

---

## Phân công chi tiết từng thành viên

### Người 1 — Module 1: Thuật toán phân cụm (`modules/module1_algorithm/`)
- **Nhánh Git gợi ý**: `feat/module1-algorithm`
- **Phạm vi sở hữu**: Toàn bộ thư mục `modules/module1_algorithm/`.
- **Nhiệm vụ chính**:
  - Cài đặt và tối ưu hóa công thức tính $m_i$ theo mật độ lân cận $\delta_i^*$ và $\alpha$ (Mục 3.1, Công thức 4).
  - Cài đặt thuật toán FCM chuẩn và MC-FCM (Mục 2.1, Mục 3.2, Công thức 5, 7, 10), xử lý các trường hợp biên ($D(i,k)=0$, $m_i \to 1^+$).
  - Tiền xử lý chuẩn hóa dữ liệu và chiếu PCA 2D.
  - *(Mở rộng)* Có thể bổ sung thêm thuật toán **FCMT2I** (so sánh trong Bảng 2–6 bài báo) ngay trong module này.
- **Lệnh kiểm thử độc lập**:
  ```powershell
  python -m modules.module1_algorithm.test_module1
  ```

### Người 2 — Module 2: Dữ liệu & Độ đo hiệu năng (`modules/module2_data_eval/`)
- **Nhánh Git gợi ý**: `feat/module2-data-eval`
- **Phạm vi sở hữu**: Toàn bộ thư mục `modules/module2_data_eval/`.
- **Nhiệm vụ chính**:
  - Quản lý các bộ dữ liệu mẫu UCI (IRIS, WINE, WDBC) và 2D tổng hợp; có thể bổ sung thêm bộ **ECOLI** và **HEART** từ UCI cho đủ 5 bộ trong Bảng 1 bài báo.
  - Xây dựng bộ phân tích file CSV/TXT/TSV đầu vào (tự nhận diện dấu phân cách, header, cột nhãn, kiểm tra lỗi).
  - Cài đặt chính xác 5 độ đo đánh giá hiệu năng: **DB**, **ASWC**, **PBM**, **RI**, **MA** theo Mục 4 bài báo và bài báo Vendramin et al. (2010), cùng hàm căn chỉnh nhãn cụm `align_and_compare_labels`.
- **Lệnh kiểm thử độc lập**:
  ```powershell
  python -m modules.module2_data_eval.test_module2
  ```

### Người 3 — Module 3: Giao diện Web & Tích hợp (`modules/module3_web_ui/`)
- **Nhánh Git gợi ý**: `feat/module3-web-ui`
- **Phạm vi sở hữu**: Toàn bộ thư mục `modules/module3_web_ui/` và `run.py`.
- **Nhiệm vụ chính**:
  - Xây dựng REST API trong `server.py` gọi các hàm public từ `module1_algorithm` và `module2_data_eval`.
  - Thiết kế giao diện trực quan (`index.html`, `styles.css`, `app.js`): nhập liệu (mẫu / upload / nhập tay + click vẽ điểm), bật/tắt thay đổi hệ số $m_i$, biểu đồ phân cụm, phân bố $m_i$, Hình 1 bài báo, hội tụ $J(U, V)$, bảng ma trận độ thuộc $U$ và xuất CSV.
- **Lệnh kiểm thử độc lập**:
  ```powershell
  python -m modules.module3_web_ui.test_module3
  ```

---

## Quy ước phối hợp để không bị xung đột (Conflict-Free)
1. **Không sửa file trong thư mục module của người khác** — chỉ gọi qua các hàm được export trong `__init__.py` của module đó.
2. Nếu cần thay đổi cấu trúc input/output giữa các module, cả 3 người thống nhất cập nhật file [modules/contracts.py](modules/contracts.py) trước rồi mới code.
3. Trước khi merge vào `main`, chạy đủ cả 4 lệnh test:
   ```powershell
   python -m modules.module1_algorithm.test_module1
   python -m modules.module2_data_eval.test_module2
   python -m modules.module3_web_ui.test_module3
   python -m tests.test_mcfcm
   ```
