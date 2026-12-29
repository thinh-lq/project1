# Hướng dẫn soạn và ghép (merge) báo cáo Project 1 bằng LaTeX

Thư mục `report/` được thiết kế theo **cùng triết lý 3 module độc lập** với mã nguồn (`TEAM_GUIDE.md`), giúp **3 thành viên soạn song song trên nhánh Git riêng và merge lại cuối cùng không bị xung đột**.

---

## 1. Cấu trúc thư mục & phân quyền sửa file

```text
report/
├── main.tex                          # [DÙNG CHUNG] File chính điều phối toàn bộ báo cáo
├── config.tex                        # [DÙNG CHUNG] Thông tin trường, đề tài, GVHD, tên/MSSV 3 SV
├── preamble.tex                      # [DÙNG CHUNG] Package, lề HUST, định dạng, TikZ, listings
├── references.bib                    # [DÙNG CHUNG] Danh mục tài liệu tham khảo BibTeX
├── .gitignore                        # Bỏ qua file sinh tự động (*.aux, *.log, main.pdf...)
├── README.md                         # File hướng dẫn này
├── figures/
│   ├── shared/                       # [DÙNG CHUNG] Đặt logo-hust.png tại đây (tự động chèn vào bìa)
│   ├── module1/                      # [NGƯỜI 1] Ảnh, biểu đồ riêng của Module 1
│   ├── module2/                      # [NGƯỜI 2] Ảnh, biểu đồ riêng của Module 2
│   └── module3/                      # [NGƯỜI 3] Ảnh chụp giao diện Web, sơ đồ riêng của Module 3
└── chapters/
    ├── 00_frontmatter.tex            # [DÙNG CHUNG] Trang bìa, lời cảm ơn, tóm tắt, từ viết tắt
    ├── 01_introduction.tex           # [DÙNG CHUNG] Chương 1: Mở đầu & phân công 3 module
    ├── 02_background.tex             # [DÙNG CHUNG] Chương 2: Cơ sở lý thuyết
    ├── 03_module1_algorithm.tex      # [NGƯỜI 1]    Chương 3: Module 1 (đã có nội dung từ MODULE1_REPORT.md)
    ├── 04_module2_data_eval.tex      # [NGƯỜI 2]    Chương 4: Module 2 (khung sẵn + TODO)
    ├── 05_module3_web_ui.tex         # [NGƯỜI 3]    Chương 5: Module 3 (khung sẵn + TODO)
    ├── 06_experiments_results.tex    # [VỎ CHUNG]   Chương 6: gọi \input{06a, 06b, 06c}
    ├── 06a_exp_module1.tex           # [NGƯỜI 1]    Mục 6.1: Thực nghiệm & kết quả Module 1
    ├── 06b_exp_module2.tex           # [NGƯỜI 2]    Mục 6.2: Thực nghiệm & kết quả Module 2
    ├── 06c_exp_module3.tex           # [NGƯỜI 3]    Mục 6.3: Kiểm thử, demo & ảnh kết quả Module 3
    ├── 07_conclusion.tex             # [DÙNG CHUNG] Chương 7: Kết luận & hướng phát triển
    └── appendix.tex                  # [DÙNG CHUNG] Phụ lục: Cài đặt, chạy & kiểm thử
```

### Nguyên tắc tránh xung đột Git (Conflict-Free)
- **Người 1** chỉ sửa: `chapters/03_module1_algorithm.tex`, `chapters/06a_exp_module1.tex`, và ảnh trong `figures/module1/`.
- **Người 2** chỉ sửa: `chapters/04_module2_data_eval.tex`, `chapters/06b_exp_module2.tex`, và ảnh trong `figures/module2/`.
- **Người 3** chỉ sửa: `chapters/05_module3_web_ui.tex`, `chapters/06c_exp_module3.tex`, và ảnh trong `figures/module3/`.
- Nếu cần thêm tài liệu tham khảo mới vào `references.bib`, **chỉ thêm vào cuối file** và đặt key theo tiền tố `m1_...`, `m2_...`, `m3_...` để tránh trùng key.
- Chỉ 1 người đại diện (hoặc thống nhất khi merge cuối) cập nhật `config.tex`, `figures/shared/logo-hust.png` và xóa các hộp `\begin{todobox}...\end{todobox}`.

---

## 2. Cách biên dịch báo cáo

### Cách A: Biên dịch cục bộ (TeXLive / MacTeX / MiKTeX)
Đứng trong thư mục `report/`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Hoặc ngắn gọn hơn với `latexmk`:

```bash
latexmk -pdf main.tex
```

### Cách B: Biên dịch trên Overleaf (dành cho thành viên chưa cài LaTeX)
1. Nén toàn bộ thư mục `report/` thành file `.zip` rồi tải lên **Overleaf** (tạo project mới → *Upload Project*).
2. Đảm bảo trình biên dịch (*Menu → Compiler*) là **pdfLaTeX** và *Main document* là `main.tex`.
3. Khi viết xong, chỉ tải **file `.tex` và thư mục ảnh thuộc module của mình** về rồi commit lên nhánh Git tương ứng.

### Mẹo biên dịch nhanh chỉ riêng phần của mình
Trong `main.tex`, bỏ dấu `%` ở dòng `\includeonly` tương ứng với module của bạn (ví dụ Người 2):
```latex
\includeonly{chapters/04_module2_data_eval}
```
Hoặc xem riêng Chương 6 (chứa 06a, 06b, 06c):
```latex
\includeonly{chapters/06_experiments_results}
```
> **Quan trọng:** Trước khi commit hoặc merge bản cuối, nhớ **thêm lại dấu `%`** để comment tất cả các dòng `\includeonly`.

---

## 3. Quy trình merge Git cuối cùng (5 bước)

1. Mỗi thành viên làm trên nhánh riêng (có thể dùng luôn nhánh module hoặc tạo nhánh `docs/report-moduleX`):
   - `git add report/chapters/04_module2_data_eval.tex report/chapters/06b_exp_module2.tex report/figures/module2/`
   - `git commit -m "docs(report): complete module 2 sections"`
2. Tạo Pull Request merge lần lượt 3 nhánh vào `main` (vì không sửa chung file nên sẽ merge sạch).
3. Một người đại diện điền đầy đủ thông tin thật trong `report/config.tex` (mã học phần, học kỳ, tên GVHD, họ tên + MSSV + lớp của 3 thành viên) và đặt logo trường vào `report/figures/shared/logo-hust.png`.
4. Rà soát và xóa toàn bộ các hộp `\begin{todobox}...\end{todobox}`, thay các `\figplaceholder{...}` bằng `\includegraphics{...}` thật.
5. Chạy biên dịch đầy đủ (`latexmk -pdf main.tex` hoặc `pdflatex` + `bibtex` + `pdflatex` × 2) để kiểm tra không còn lỗi, không còn cảnh báo `??` (tham chiếu chéo/trích dẫn bị thiếu), kiểm tra mục lục, danh mục hình/bảng và số trang trước khi xuất PDF nộp bài.

---

## 4. Checklist nhanh trước khi nộp

- [ ] `config.tex`: Đã thay đủ tên GVHD, mã học phần, học kỳ, họ tên/MSSV/lớp của cả 3 thành viên.
- [ ] `figures/shared/logo-hust.png`: Đã chèn logo trường chính thức.
- [ ] `main.tex`: Đã comment toàn bộ các dòng `\includeonly`.
- [ ] Đã xóa hết các hộp `TODO` (`todobox`) và khung giữ chỗ hình ảnh (`figplaceholder`).
- [ ] Kiểm tra lại số lượng kiểm thử / bảng số liệu nếu code có cập nhật sau khi xuất khung báo cáo.
- [ ] Không còn chuỗi `??` hay `[?]` trong file PDF xuất ra.
- [ ] Đã đối chiếu đúng định dạng lề/font/cỡ chữ quy định của giảng viên hướng dẫn.
