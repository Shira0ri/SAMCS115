# Sharpness-Aware Minimization (SAM) — CS115 Interactive Demo

Interactive Math & Algorithm Playground minh họa bài báo **"Sharpness-Aware Minimization for Efficiently Improving Generalization"** (Foret et al., ICLR 2021; [`google-research/sam`](https://github.com/google-research/sam)), thiết kế tối ưu cho phần demo **2–4 phút song song slide Toán** và **Q&A trực tiếp**.

---

## Thành phần trong Repo

- [`index.html`](./index.html) + [`styles.css`](./styles.css) + `js/` ([`math_engine.js`](./js/math_engine.js), [`renderers.js`](./js/renderers.js), [`app.js`](./js/app.js)):  
  **Web App 3-Tab tương tác 60fps**, chạy **100% offline** (chỉ cần double-click `index.html` hoặc mở qua GitHub Pages, không cần GPU/Python/Internet):
  1. **Tab 1 — Hình học Thuật toán (Eq. 1–3, Alg. 1, Fig. 2):**
     - Mô phỏng **Algorithm 1 thuần (không momentum)** trên Đa tạp Loss=0 Nhọn $\to$ Phẳng, Đa tạp xoay $35^\circ$, và Double-Well (click chuột đặt $w_0$ bất kỳ).
     - Phóng to sơ đồ $w_t \to w_{\text{adv}} \to w_{t+1}^{\text{SAM}}$ kèm quả cầu chuẩn đối ngẫu $L_1, L_2, L_\infty$, xấp xỉ $K$-step PGA, đối chiếu Bậc 1 (Eq. 3) vs Bậc 2 (HVP), và bề mặt 3D xoay $360^\circ$.
  2. **Tab 2 — Mạng Nơ-ron thật & Nhiễu nhãn (Sec. 3.3, 4.1, 4.2):**
     - Train song song hai mạng MLP `2 -> 24 -> 24 -> 1 (tanh)` cùng điểm khởi tạo ngay trên trình duyệt.
     - Kịch bản **Nhiễu nhãn 35%**: quan sát ranh giới quyết định của SGD học vẹt các điểm sai (Clean Test Acc thấp, $\lambda_{\max}$ cao) trong khi SAM giữ biên mượt ($\lambda_{\max}$ thấp, Test Acc cao) + chỉnh micro-batch $m$ cho **$m$-sharpness**.
  3. **Tab 3 — Chặn tổng quát hóa PAC-Bayesian (Theorem 1 & 2, Eq. 4):**
     - Lấy mẫu Monte Carlo đám mây Gaussian $\mathcal{N}(w, \sigma^2 I)$ quanh cực tiểu Nhọn vs Phẳng (minh họa tập trung $\chi^2$ Laurent-Massart) và đường đánh đổi hình chữ U theo $\rho^*$ & $\|w\|_2$.
- [`sam_reference.py`](./sam_reference.py): Bản đối chiếu **PyTorch** gọn nhẹ (~160 dòng) cài đặt lớp optimizer `SAM` (ánh xạ trực tiếp sang `dual_vector` / `tree_map` của `google-research/sam`) kèm kiểm thử nhanh trên CPU.

---

## Cách sử dụng khi thuyết trình (2–4 phút)

1. Mở trực tiếp [`index.html`](./index.html) bằng Chrome/Edge (hoặc deploy qua GitHub Pages). Có nút **Chế độ Sáng / Tối** ở góc trên phải để khớp với màu nền slide & máy chiếu.
2. Dùng thanh **Kịch bản thuyết trình nhanh (1-click)** ở đầu mỗi Tab:
   - **Tab 1:** Bấm nút `1. SGD kẹt nhọn vs SAM phẳng` $\to$ `2. Phóng to Figure 2` $\to$ `3. Chuẩn p=2 vs p=∞ vs p=1` $\to$ `4. Bậc 1 vs Bậc 2`.
   - **Tab 2:** Bấm `2. Nhiễu nhãn 35%` (mạng tự train trong ~2–3 giây, so sánh trực tiếp Test Acc & Hessian $\lambda_{\max}$).
   - **Tab 3:** Bấm `1. Cân bằng chữ U theo ρ*` rồi kéo thanh `‖w‖₂` để giải thích nguồn gốc $L_2$ weight decay.

## Chạy bản tham chiếu PyTorch (tùy chọn)

```bash
python sam_reference.py
```
