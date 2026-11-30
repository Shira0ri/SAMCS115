# Sharpness-Aware Minimization (SAM) — CS115 Demo

Demo Toán học và Thuật toán cho bài báo **"Sharpness-Aware Minimization for Efficiently Improving Generalization"** (Foret et al., ICLR 2021; [`google-research/sam`](https://github.com/google-research/sam)).

Notebook [`SAM_CS115_Demo.ipynb`](./SAM_CS115_Demo.ipynb) được thiết kế hoàn chỉnh và tự chứa (self-contained), tối ưu cho **Google Colab GPU L4** (và tự động tương thích CPU cho các phần Toán học / kiểm thử nhanh).

---

## Cấu trúc nội dung (`SAM_CS115_Demo.ipynb`)

| Phần | Chủ đề Toán học & Thuật toán | Hình ảnh & Tương tác | Tham chiếu bài báo |
|---|---|---|---|
| **0** | Thiết lập môi trường, chế độ `FAST_DEMO` / `FULL_PAPER`, hệ thống Cache | Tự động nhận diện L4 / CPU, bật TF32 | — |
| **1** | Bài toán Min-Max, tách thành phần Sharpness & Thuật toán 2 bước | Quỹ đạo 2D (Double-Well & Asymmetric Ravine), phóng to Fig. 2, Plotly 3D, Slider bước $t$ | Sec. 2, Eq. (1), Alg. 1, Fig. 2 |
| **2** | Nghiệm Dual Norm (Hölder) $p=2, \infty, 1$ & Taylor 1 bước vs Multi-step PGA | Hình học quả cầu $L_1, L_2, L_\infty$, quỹ đạo $p$-norm, Slider góc $g$ / chuẩn $p$ | Eq. (2), App. C.5–C.6, Fig. 6–7 |
| **3** | Đạo hàm bậc 2 (Hessian-Vector Product) & lý do bỏ qua trong Eq. (3) | Kiểm chứng HVP vs sai phân hữu hạn ($<10^{-5}$), thí nghiệm CIFAR-10 GroupNorm CNN | Eq. (3), App. C.4, Fig. 4–5 |
| **4** | Chặn tổng quát hóa PAC-Bayesian & đường đánh đổi theo $\rho$ | Biểu đồ U-shaped trade-off, Sharp vs Flat bound, Slider $(n, k, \|w\|_2, \lambda_{\max})$ | Theorem 1 & 2, Eq. (4), App. A |
| **5** | ResNet-20 trên CIFAR-10: PyTorch `SAM`, Mặt Loss 3D & Phổ Hessian (Lanczos) | SGD (1x, 2x) vs SAM, Mặt 3D chuẩn hóa Filter (Matplotlib + Plotly), Phổ $p(\lambda)$ | Sec. 3.1, Sec. 4.2, Fig. 1 & Fig. 3 |
| **6** | Kháng nhiễu nhãn 40% (Label Noise) & $m$-Sharpness | Biểu đồ Test Acc vs Học vẹt nhãn sai, Test Error theo micro-batch $m$ | Sec. 3.3, Sec. 4.1, Table 4, Fig. 3 |
| **7** | Đối chiếu trực tiếp với code JAX gốc (`google-research/sam`) | So sánh từng dòng `dual_vector` / `tree_map` & kiểm chứng sai lệch $< 10^{-5}$ | `flax_training.py` |

---

## Hướng dẫn chạy trên Google Colab (L4 GPU)

1. Tải file [`SAM_CS115_Demo.ipynb`](./SAM_CS115_Demo.ipynb) lên Google Colab (hoặc mở trực tiếp từ GitHub qua Google Colab).
2. Chọn **Runtime -> Change runtime type -> T4 / L4 GPU** (khuyến nghị **L4**).
3. Chỉnh cấu hình ở **Cell 0.2**:
   - `MODE = "FAST_DEMO"` *(khuyến nghị)*: tổng thời gian chạy toàn bộ 7 phần khoảng **4–6 phút** trên Colab L4.
   - `MODE = "FULL_PAPER"`: số epoch và độ mịn lưới 3D / Lanczos cao hơn, tổng thời gian khoảng **12–15 phút** trên Colab L4.
   - `USE_CACHE = True`: tự động lưu và nạp checkpoint/kết quả vào `./sam_cache/{MODE}` (hoặc bật `USE_GOOGLE_DRIVE = True` để lưu bền vững vào Google Drive `/content/drive/MyDrive/SAM_CS115_cache`).
4. Chọn **Runtime -> Run all**.

### Mẹo khi thuyết trình trên lớp
- **Chạy trước 1 lần** với `USE_GOOGLE_DRIVE = True` và `USE_CACHE = True` để lưu sẵn checkpoint & kết quả các thí nghiệm CIFAR-10 (Phần 3B, 5, 6).
- Khi lên lớp thuyết trình, chỉ cần bật `USE_CACHE = True` và chạy lại toàn bộ notebook: các phần Toán học 2D/3D, PAC-Bayes, Plotly 3D, thanh trượt `ipywidgets` và biểu đồ CIFAR-10 sẽ hiển thị **gần như tức thì**.
- Sau mỗi phần đều có khung **"Điểm nhấn thuyết trình (Key Takeaway)"** tóm tắt ý chính để trình bày mạch lạc.
