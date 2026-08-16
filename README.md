# Benchmark thông lượng lượng tử hoá: Qwen3.8-27B (GGUF / llama.cpp)

Một so sánh có kiểm soát giữa ba biến thể K-quant của cùng một checkpoint Qwen
27,32 tỷ tham số, chạy trên `llama.cpp` với một node hai GPU Pascal không đồng nhất.

> **Phạm vi.** Nghiên cứu này chỉ đo **thông lượng** (tốc độ prefill và decode).
> Nó **không** đo chất lượng đầu ra, perplexity, hay độ chính xác trên tác vụ hạ nguồn.
> Không thể rút ra kết luận kiểu "quant nào tốt hơn" chỉ từ dữ liệu này —
> xem [§7 Giới hạn](#7-giới-hạn).

---

## 1. Tóm tắt

Ba mức lượng tử hoá của cùng một checkpoint 27,32 tỷ tham số — `UD-Q3_K_XL` (3,93 bpw),
`Q4_K_M` (5,01 bpw), và `UD-Q4_K_XL` (5,25 bpw) — được benchmark dưới cùng một cấu hình
runtime. Trên một **chênh lệch kích thước mô hình 33,3 %**, thông lượng prefill chỉ dao
động **1,08 %** và thông lượng decode chỉ dao động **4,28 %**.

Việc tốc độ decode gần như không đổi theo kích thước mô hình đi ngược lại mô hình chuẩn
"decode tự hồi quy bị giới hạn bởi băng thông bộ nhớ". Chúng tôi chỉ ra rằng trên phần
cứng này, giai đoạn decode **bị giới hạn bởi tính toán/giải lượng tử hoá chứ không phải
bởi băng thông**, và vì vậy quant nhỏ hơn mang lại mức tăng tốc thấp hơn nhiều so với dự
đoán theo mô hình roofline đơn giản.

---

## 2. Thiết lập thực nghiệm

### 2.1 Phần cứng

| Thành phần | Thông số |
|---|---|
| GPU 0 | NVIDIA Tesla P100-PCIE-16GB — compute capability 6.0, 16.269 MiB VRAM |
| GPU 1 | NVIDIA Tesla P40 — compute capability 6.1, 24.438 MiB VRAM |
| Tổng VRAM | 40.708 MiB |
| Kiến trúc | Pascal (GP100 / GP102) |
| Nhà cung cấp | X-OR Cloud (node GPU phổ thông, giá thấp) |

Node được cố ý chọn không đồng nhất: P100 dùng HBM2, P40 dùng GDDR5, và hai GPU khác
nhau về thông lượng half-precision. Đây là đại diện tiêu biểu cho các node inference
tự triển khai với ngân sách hạn chế, chứ không phải triển khai datacenter đồng nhất.

### 2.2 Phần mềm

| Thành phần | Giá trị |
|---|---|
| Runtime | `llama.cpp` (`llama-bench`), backend CUDA |
| Build identifier | `unknown (0)` — metadata build không được nhúng vào binary |
| Thời điểm build binary | 2026-08-15 |
| Kiến trúc mô hình (theo loader báo cáo) | `qwen35` |
| Số lượng tham số | 27,32 tỷ |

### 2.3 Cấu hình runtime

Cả ba lần chạy dùng các flag giống hệt nhau, chỉ khác đường dẫn model:

```bash
llama-bench \
  -m <model>.gguf \
  -ngl 99 \
  --tensor-split 16/24 \
  -fa 1 \
  -r 3 \
  -o md
```

| Flag | Giá trị | Ý nghĩa |
|---|---|---|
| `-ngl 99` | 99 | đẩy toàn bộ các layer transformer lên GPU |
| `--tensor-split 16/24` | 16/24 | phân bổ trọng số tỷ lệ theo dung lượng VRAM |
| `-fa 1` | bật | kernel FlashAttention |
| `-r 3` | 3 | số lần lặp lại mỗi phép đo |

Hai workload chuẩn được đo:

- **`pp512`** — *prompt processing*: prefill một prompt 512 token. Bị chi phối bởi tính
  toán; xử lý toàn bộ token song song dưới dạng các phép nhân ma trận–ma trận dày đặc.
- **`tg128`** — *token generation*: decode tự hồi quy 128 token. Theo mô hình truyền
  thống được coi là bị giới hạn bởi bộ nhớ; mỗi token đòi hỏi quét toàn bộ trọng số mô
  hình.

### 2.4 Kiểm soát biến số

- Instance `llama-server` đang chạy production đã được dừng trước khi benchmark; cả hai
  GPU được xác nhận ở mức **0 MiB đang sử dụng** trước lần chạy đầu tiên, loại bỏ hiện
  tượng tranh chấp VRAM và các hiệu ứng cấp phát dư thừa còn sót lại.
- Các lần chạy được thực hiện tuần tự, không bao giờ đồng thời.
- Server được khôi phục về cấu hình ban đầu sau khi đo.

### 2.5 Lưu ý về cú pháp `--tensor-split`

Một lần chạy ban đầu dùng cú pháp phân tách bằng dấu phẩy `--tensor-split 16,24` (cú
pháp mà `llama-server` chấp nhận) đã bị **loại bỏ**. `llama-bench` diễn giải dấu phẩy
như *danh sách các cấu hình cần quét*, chứ không phải một tỷ lệ đơn, và do đó đã benchmark
hai cấu hình đơn-GPU riêng biệt. Điều này tạo ra kết quả sai lệch — 135,9 tok/s prefill
và độ lệch chuẩn decode ±2,11 (CV ≈ 22 %, so với ≈ 0,08 % ở các lần chạy đã hiệu chỉnh).

Tất cả số liệu báo cáo đều dùng dạng phân tách bằng dấu gạch chéo `16/24`. Điều này được
ghi lại vì đây là một kiểu lỗi âm thầm: lần chạy hoàn tất bình thường và trả về những con
số trông có vẻ hợp lý.

---

## 3. Các đại lượng suy ra

**Bit trên mỗi trọng số (bits per weight).** Với kích thước trên đĩa $S$ (byte) và số
lượng tham số $N$:

$$\mathrm{BPW} = \frac{8S}{N}$$

**Tỷ lệ nén** so với đường cơ sở FP16:

$$C = \frac{16}{\mathrm{BPW}}$$

**Mật độ thông lượng**, một thước đo hiệu suất đã chuẩn hoá theo kích thước:

$$\eta = \frac{\text{thông lượng [tok/s]}}{S \text{ [GiB]}}$$

**Hệ số biến thiên (CV)**, định lượng độ ổn định giữa các lần chạy:

$$\mathrm{CV} = \frac{\sigma}{\mu} \times 100\%$$

---

## 4. Kết quả

### 4.1 Số liệu đo chính

| Lượng tử hoá | Kích thước (GiB) | BPW | Tỷ lệ nén | `pp512` (tok/s) | `tg128` (tok/s) |
|---|---:|---:|---:|---:|---:|
| **UD-Q3_K_XL** | 12,51 | 3,933 | 4,07× | **189,39 ± 0,19** | **13,54 ± 0,01** |
| **Q4_K_M** | 15,92 | 5,006 | 3,20× | 188,90 ± 0,14 | 12,96 ± 0,01 |
| **UD-Q4_K_XL** | 16,68 | 5,245 | 3,05× | 187,34 ± 0,26 | 13,01 ± 0,01 |

Sai số là độ lệch chuẩn qua 3 lần lặp lại.

### 4.2 Độ ổn định của phép đo

| Lượng tử hoá | CV(`pp512`) | CV(`tg128`) |
|---|---:|---:|
| UD-Q3_K_XL | 0,100 % | 0,074 % |
| Q4_K_M | 0,074 % | 0,077 % |
| UD-Q4_K_XL | 0,139 % | 0,077 % |

Tất cả hệ số biến thiên đều dưới 0,15 %, cho thấy chênh lệch quan sát được giữa các
quant — dù nhỏ — vẫn vượt mức nhiễu đo lường từ một đến hai bậc độ lớn.

### 4.3 Hiệu năng tương đối (mốc so sánh: UD-Q3_K_XL)

| Lượng tử hoá | Δ kích thước | Δ `pp512` | Δ `tg128` |
|---|---:|---:|---:|
| UD-Q3_K_XL | — | — | — |
| Q4_K_M | +27,3 % | −0,26 % | −4,28 % |
| UD-Q4_K_XL | +33,3 % | −1,08 % | −3,91 % |

### 4.4 Thông lượng prefill

```mermaid
xychart-beta
    title "Thông lượng prefill (pp512, tok/s) — càng cao càng tốt"
    x-axis ["UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"]
    y-axis "token / giây" 180 --> 192
    bar [189.39, 188.90, 187.34]
```

### 4.5 Thông lượng decode

```mermaid
xychart-beta
    title "Thông lượng decode (tg128, tok/s) — càng cao càng tốt"
    x-axis ["UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"]
    y-axis "token / giây" 12 --> 14
    bar [13.54, 12.96, 13.01]
```

### 4.6 Mật độ thông lượng

```mermaid
xychart-beta
    title "Thông lượng decode trên mỗi GiB (eta, tok/s/GiB)"
    x-axis ["UD-Q3_K_XL", "Q4_K_M", "UD-Q4_K_XL"]
    y-axis "tok/s trên GiB" 0.7 --> 1.15
    bar [1.082, 0.814, 0.780]
```

| Lượng tử hoá | $\eta_{\text{prefill}}$ | $\eta_{\text{decode}}$ |
|---|---:|---:|
| UD-Q3_K_XL | 15,14 | 1,082 |
| Q4_K_M | 11,87 | 0,814 |
| UD-Q4_K_XL | 11,23 | 0,780 |

---

## 5. Phân tích

### 5.1 Prefill bị giới hạn bởi tính toán — đúng như dự đoán

Thông lượng prefill gần như không đổi trên cả ba mức lượng tử hoá
(189,39 → 187,34 tok/s, chênh lệch 1,08 % trên khoảng chênh kích thước 33,3 %).

Đây là hành vi đã dự đoán trước. Trong quá trình prefill, trọng số được giải lượng tử
hoá một lần rồi được tiêu thụ bởi các phép nhân ma trận–ma trận dày đặc, mà số lượng
FLOP chỉ phụ thuộc vào kiến trúc và độ dài chuỗi, không phụ thuộc vào định dạng lưu trữ.
Lượng tử hoá thay đổi những gì được đọc từ bộ nhớ; nó không thay đổi phép tính toán được
thực hiện sau đó. Vì vậy prefill **không nhạy với mức lượng tử hoá**, và mức suy giảm
~1 % còn lại khi kích thước tăng lên phù hợp với chi phí giải lượng tử hoá cao hơn một
chút.

**Ý nghĩa thực tiễn:** chọn quant nhỏ hơn để tăng tốc nạp prompt dài là không hiệu quả
trên lớp phần cứng này.

### 5.2 Decode *không* bị giới hạn bởi băng thông — phát hiện trung tâm

Mô hình chuẩn về decode tự hồi quy coi nó là bị giới hạn bởi bộ nhớ. Mỗi token được sinh
ra đòi hỏi truyền toàn bộ tập trọng số từ VRAM, dẫn tới

$$t_{\text{token}} \approx \frac{S}{B_{\text{eff}}} \quad\Longrightarrow\quad
\text{tg} \approx \frac{B_{\text{eff}}}{S}$$

Theo mô hình này, thông lượng **tỷ lệ nghịch với kích thước mô hình**. Lấy UD-Q3_K_XL
làm mốc tham chiếu:

$$\text{tg}_{\text{pred}} = \text{tg}_{\text{ref}} \times \frac{S_{\text{ref}}}{S}$$

| Lượng tử hoá | `tg128` dự đoán | `tg128` đo được | Vượt mức |
|---|---:|---:|---:|
| UD-Q3_K_XL (tham chiếu) | 13,54 | 13,54 | — |
| Q4_K_M | 10,64 | 12,96 | **+21,8 %** |
| UD-Q4_K_XL | 10,15 | 13,01 | **+28,2 %** |

Cả hai quant lớn hơn đều vượt dự đoán của mô hình băng thông từ 22–28 %. Mô hình sai
ở đây, và sai một cách nhất quán.

Đảo ngược quan hệ để giải ra băng thông hiệu dụng *ngụ ý*
$B_{\text{eff}} = S \times \text{tg}$ làm rõ sự bất nhất quán này:

| Lượng tử hoá | Kích thước (GB) | `tg128` | $B_{\text{eff}}$ ngụ ý |
|---|---:|---:|---:|
| UD-Q3_K_XL | 13,43 | 13,54 | 181,9 GB/s |
| Q4_K_M | 17,09 | 12,96 | 221,5 GB/s |
| UD-Q4_K_XL | 17,91 | 13,01 | 233,0 GB/s |

Nếu decode thực sự bị giới hạn bởi băng thông, $B_{\text{eff}}$ phải là một thuộc tính
phần cứng gần như không đổi. Nhưng thay vào đó nó **tăng đơn điệu theo kích thước mô
hình** — mức tăng 28 % trên toàn dải. Một đại lượng thay đổi theo khối lượng công việc
thì không phải là một trần giới hạn phần cứng.

Hơn nữa, tất cả các giá trị ngụ ý đều thấp hơn nhiều so với băng thông do nhà sản xuất
công bố cho cả hai GPU (P100 HBM2 và P40 GDDR5 đều có thông số cao hơn đáng kể). Hệ
thống bộ nhớ chưa bị bão hoà.

**Diễn giải.** Decode trên node này bị giới hạn bởi *chi phí giải lượng tử hoá và thực
thi kernel*, chứ không phải bởi việc truyền trọng số. Các GPU thế hệ Pascal có thông
lượng half-precision nhanh khá hạn chế, nên việc giải lượng tử hoá K-quant theo từng
block chiếm một phần lớn trong bước decode. Chi phí này tỷ lệ theo số lượng block, vốn
ít nhạy với độ rộng bit hơn nhiều so với dung lượng byte thô — làm phẳng mối quan hệ
kích thước/tốc độ. Quant 3-bit còn phải trả thêm chi phí giải nén trên mỗi byte cao hơn,
làm xói mòn thêm lợi thế lý thuyết của nó.

### 5.3 Hiện tượng đảo ngược Q4_K_M / UD-Q4_K_XL

`UD-Q4_K_XL` lớn hơn `Q4_K_M` 4,8 % nhưng lại decode nhanh hơn một chút
(13,01 so với 12,96 tok/s, +0,39 %). Với CV ≈ 0,077 %, thứ tự này nằm ngoài mức nhiễu đo
lường, dù kích cỡ hiệu ứng là nhỏ.

Điều này nhất quán với §5.2: trong một chế độ bị giới hạn bởi giải lượng tử hoá, cơ cấu
các loại block và hiệu suất kernel của chúng quan trọng hơn tổng kích thước. Một file
lớn hơn nhưng giữ nhiều tensor ở định dạng giải nén nhanh hơn có thể decode nhanh hơn
một file nhỏ hơn nhưng bị trộn lẫn quyết liệt hơn. Chúng tôi báo cáo đây như một quan
sát; để xác định cơ chế cụ thể cần phải profiling theo từng tensor, vượt ngoài phạm vi
nghiên cứu này.

### 5.4 Cái giá của quant 3-bit

`UD-Q3_K_XL` tiết kiệm **4,17 GiB (25 %)** VRAM so với `UD-Q4_K_XL` và đổi lại
**+4,07 %** thông lượng decode — trong khi giảm từ 5,25 xuống 3,93 bit trên mỗi trọng
số.

Mức tiết kiệm VRAM là có thật và có thể mang tính quyết định khi nó ảnh hưởng đến việc
mô hình có vừa hay không, hoặc lượng context có thể cấp phát. Nhưng lập luận về *thông
lượng* cho quant 3-bit là yếu trên phần cứng này. Vì nghiên cứu này không đo chất lượng,
và BPW thấp hơn thường đi kèm với suy giảm chất lượng, mức tăng tốc 4 % không nên được
xem là miễn phí.

---

## 6. Kết luận

1. **Thông lượng prefill độc lập với mức lượng tử hoá** (chênh lệch 1,08 % trên chênh
   lệch kích thước 33,3 %). Đừng chọn quant để tăng tốc nạp prompt.
2. **Thông lượng decode nhạy với kích thước ít hơn nhiều so với dự đoán của mô hình
   băng thông.** Các quant lớn hơn vượt dự đoán roofline từ 22–28 %.
3. **Node này bị giới hạn bởi tính toán/giải lượng tử hoá ở giai đoạn decode, không
   phải bởi băng thông.** Băng thông hiệu dụng ngụ ý tăng theo kích thước mô hình và
   luôn thấp hơn nhiều giới hạn phần cứng — cả hai đều không phù hợp với giả thuyết
   trần băng thông.
4. **Lợi ích chính của quant nhỏ hơn ở đây là dư địa VRAM, không phải tốc độ.**
   `UD-Q3_K_XL` đổi lấy 25 % VRAM cho ~4 % mức tăng decode.
5. **Kết quả mang tính đặc thù phần cứng.** Trên các GPU Ampere/Ada/Hopper với thông
   lượng FP16 cao hơn nhiều, nút thắt giải lượng tử hoá dự kiến sẽ giảm bớt và hành vi
   sẽ quay trở lại gần với mô hình bị giới hạn bởi băng thông. Không nên ngoại suy các
   kết luận này sang các thế hệ GPU khác.

---

## 7. Giới hạn

- **Chỉ đo thông lượng.** Không thực hiện đo perplexity, độ chính xác benchmark, hay
  chất lượng đầu ra. Mọi phát biểu kiểu "quant X tốt hơn" đều nằm ngoài phạm vi của dữ
  liệu này.
- **Một node duy nhất, một cấu hình duy nhất.** Một tỷ lệ `--tensor-split`, một độ dài
  context, một hình dạng batch. Không quét qua `-ngl`, tỷ lệ split, hay bật/tắt
  FlashAttention.
- **Kích thước workload cố định.** Chỉ `pp512` / `tg128`. Hành vi ở context dài (triển
  khai này phục vụ tới 65.536 token) chưa được khảo sát; áp lực KV-cache tăng theo
  context và có thể làm dịch chuyển nút thắt cổ chai.
- **Ba lần lặp lại.** Đủ với CV < 0,15 %, nhưng là một mẫu nhỏ.
- **Metadata build không có sẵn.** Binary báo cáo `build: unknown (0)`, nên commit
  upstream chính xác không được ghi lại. Điều này hạn chế khả năng tái lập chính xác.
- **Số liệu băng thông được suy ra, không đo trực tiếp.** $B_{\text{eff}}$ được suy ra
  bằng số học từ kích thước và thông lượng, không được đo bằng bộ đếm profiling. Nó
  được dùng ở đây như một phép kiểm tra tính nhất quán với giả thuyết băng thông, chứ
  không phải như một phép đo.
- **Đo trên một luồng duy nhất.** `llama-bench` đo một luồng duy nhất; server production
  chạy với `--parallel 4`. Thông lượng khi phục vụ đồng thời chưa được khảo sát.

---

## 8. Cách tái lập

```bash
# Với mỗi biến thể lượng tử hoá:
llama-bench \
  -m models/Qwen3.8-27B-UD-Q3_K_XL.gguf \
  -ngl 99 \
  --tensor-split 16/24 \
  -fa 1 \
  -r 3 \
  -o md
```

Đảm bảo không có tiến trình nào khác đang giữ bộ nhớ GPU trước khi chạy:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
```

Dùng giá trị `--tensor-split` phân tách bằng dấu gạch chéo — xem
[§2.5](#25-lưu-ý-về-cú-pháp---tensor-split).

---

## 9. Dữ liệu thô

```
| model                    | size      | params  | backend | ngl | fa | ts          | test  | t/s            |
| ------------------------ | --------: | ------: | ------- | --: | -: | ----------- | ----: | -------------: |
| qwen35 27B Q4_K - Small  | 12.51 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | pp512 | 189.39 ± 0.19  |
| qwen35 27B Q4_K - Small  | 12.51 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | tg128 |  13.54 ± 0.01  |
| qwen35 27B Q4_K - Medium | 15.92 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | pp512 | 188.90 ± 0.14  |
| qwen35 27B Q4_K - Medium | 15.92 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | tg128 |  12.96 ± 0.01  |
| qwen35 27B Q4_K - Small  | 16.68 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | pp512 | 187.34 ± 0.26  |
| qwen35 27B Q4_K - Small  | 16.68 GiB | 27.32 B | CUDA    |  99 |  1 | 16.00/24.00 | tg128 |  13.01 ± 0.01  |
```

Lưu ý: cột `model` phản ánh loại block chiếm ưu thế mà loader suy luận ra, và không
phân biệt được `UD-Q3_K_XL` với `UD-Q4_K_XL` (cả hai đều hiển thị là `Q4_K - Small`).
Các dòng được sắp theo thứ tự liệt kê ở §4.1; phân biệt bằng cột `size`.

---

## 10. Lưu ý về đặt tên

Các file được đặt tên `Qwen3.8-27B-*`, trong khi loader GGUF báo cáo chuỗi kiến trúc là
`qwen35`. Báo cáo này sử dụng nhãn tên file như đã cho và **không đưa ra khẳng định**
về việc checkpoint này tương ứng với bản phát hành upstream nào. Người đọc nên xác minh
nguồn gốc dựa trên model card gốc trước khi trích dẫn công trình này như là mô tả đặc
tính của bất kỳ mô hình đã xuất bản cụ thể nào.
