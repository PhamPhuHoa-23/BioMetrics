# LiveCheck: đăng ký, xác thực 1:1 và định danh 1:N sau cổng PAD

Tài liệu kỹ thuật ngắn cho phần demo sinh trắc (rubric V3). Mã: `seminar2/demo/verify.py` (embedder, gallery, so khớp, đo chi phí 1:N) và các endpoint mới trong `seminar2/demo/web/server.py`. Kiểm thử: `seminar2/demo/test_verify.py` (ảnh nhiễu ngẫu nhiên, PAD và embedder giả, không có khuôn mặt thật).

## 1. Quy trình cho một ảnh đầu vào

1. Dò mặt và cắt 1,3x (MTCNN, hoặc Haar nếu thiếu `facenet-pytorch`).
2. **PAD trước:** mô hình FSL cho xác suất giả `spoof_prob`. Nếu `spoof_prob >= threshold` (ngưỡng PAD, mặc định 0,057 như LiveCheck) thì **từ chối ngay** với `reason = "pad_attack"`, không so khớp khuôn mặt. Đăng ký cũng bị chặn nếu PAD báo giả.
3. Trích đặc trưng: `facenet-pytorch` `InceptionResnetV1(pretrained="vggface2")`, ảnh mặt 160x160, chuẩn hóa `(x - 127.5) / 128`, vector 512 chiều đã chuẩn hóa L2.
4. So khớp: độ tương đồng cosine với template. Chấp nhận nếu `cosine >= match_threshold`.

**Template:** trung bình các embedding lúc đăng ký (chuẩn hóa lại), 512 x float32 = **2048 byte** mỗi người. Định danh 1:N là một phép nhân ma trận (N x 512) với vector (512,), chi phí tăng tuyến tính theo N.

**Ngưỡng cosine mặc định 0,70.** Nguồn: thư viện DeepFace (`serengil/deepface`, tệp `deepface/config/threshold.py`) đặt ngưỡng *khoảng cách* cosine 0,30 cho mô hình `Facenet512` (Inception-ResNet-v1 512 chiều của `davidsandberg/facenet`), tức độ tương đồng 1 - 0,30 = 0,70. Cùng tệp đó ghi `euclidean_l2 = 1,04`, tương ứng cosine 1 - 1,04²/2 ≈ 0,459: hai giá trị không khớp nhau, nên đây chỉ là ngưỡng kinh nghiệm. README của `facenet-pytorch` không khuyến nghị ngưỡng nào (trọng số `vggface2` của nó là checkpoint `20180402-114759`). **Ngưỡng này không được chỉnh trên dữ liệu kiểm thử của nhóm** (nhóm không có tập kiểm thử xác thực khuôn mặt). Đổi được bằng `--match-threshold` hoặc thanh trượt trong giao diện.

## 2. Cài đặt và chạy

```bash
pip install --no-deps facenet-pytorch      # bắt buộc cho bước xác thực; lần đầu dùng sẽ tải trọng số vggface2 (~107 MB)
python seminar2/demo/run_demo.py --check   # in thêm dòng "verification stage: enabled=..."
python seminar2/demo/run_demo.py --device auto                       # web tại http://127.0.0.1:8000
python seminar2/demo/run_demo.py --match-threshold 0.70 --persist-gallery
python seminar2/demo/run_demo.py --no-verify                         # chỉ PAD
```

- Thiếu `facenet-pytorch`: LiveCheck vẫn chạy PAD bình thường; thẻ "Đăng ký và xác thực" hiện thông báo tắt, các endpoint trả HTTP 503 kèm lý do.
- Gallery mặc định chỉ nằm trong RAM (tắt server là mất). `--persist-gallery` lưu thêm vào `seminar2/results/.demo_gallery/` (`gallery.json` + `match_log.jsonl`); thư mục này tự tạo `.gitignore` chứa `*` nên không thể commit nhầm. Chỉ lưu tên và template, không lưu ảnh.
- Mỗi lần enroll/verify/identify server in một dòng `[verify] ... template_bytes=2048 gallery_size=... cosine=... match_us=... us_per_comparison=...` ra terminal (và ghi vào `match_log.jsonl` nếu bật lưu).

## 3. Giao diện

Thẻ **Đăng ký và xác thực** (cột phải) dùng ảnh đang mở ở khung *Đầu vào* (mẫu, ảnh tải lên hoặc khung hình webcam hiện tại):
- **Đăng ký:** nhập tên, bấm *Đăng ký*. Đăng ký nhiều ảnh cùng tên thì template là trung bình (`x2`, `x3` trên chip).
- **Xác thực 1:1:** nhập tên được xưng, bấm *Xác thực*. Kết quả: CHẤP NHẬN/TỪ CHỐI, lý do, xác suất giả PAD, cosine/ngưỡng, thời gian PAD, trích đặc trưng và so khớp.
- **Định danh 1:N:** không cần tên; hiện tối đa 5 ứng viên và cosine của từng người. Không ai đạt ngưỡng thì trả "không xác định" (tập mở).

## 4. API

| Endpoint | Trường form | Trả về (chính) |
|---|---|---|
| `GET /api/gallery` | | `enabled`, `status`, `match_threshold`, `threshold_source`, `template_bytes`, `entries[{name, n_samples}]` |
| `POST /api/enroll` | `image`, `name`, `threshold`, `cropped`, `model_id` | `decision` (`enrolled`/`reject`), `reason`, `pad{spoof_prob,label,threshold}`, `n_samples`, `template_bytes` |
| `POST /api/verify` | `image`, `name`, `threshold`, `match_threshold`, `cropped`, `model_id` | `decision` (`accept`/`reject`), `reason` (`match`, `below_match_threshold`, `pad_attack`, `no_face`), `cosine`, `match_us`, `pad_ms`, `embed_ms` |
| `POST /api/identify` | `image`, `threshold`, `match_threshold`, `top_k`, ... | `identity` hoặc `null`, `candidates[{name, cosine}]`, `comparisons`, `match_us`, `us_per_comparison` |
| `DELETE /api/gallery/{name}`, `POST /api/gallery/clear` | | danh sách còn lại |

Ví dụ bằng `curl` (tên và tệp ảnh là ví dụ):

```bash
curl -F image=@synth_a_1.png -F name=synth_a http://127.0.0.1:8000/api/enroll
curl -F image=@synth_a_2.png -F name=synth_a http://127.0.0.1:8000/api/verify     # cặp genuine
curl -F image=@synth_b_1.png -F name=synth_a http://127.0.0.1:8000/api/verify     # cặp impostor
curl -F image=@synth_b_1.png http://127.0.0.1:8000/api/identify
```

## 5. Chi phí so khớp 1:N (cho báo cáo)

```bash
python seminar2/demo/verify.py --bench 10 100 1000 10000 100000 --json-out tmp/bench_1toN.json
```

Đo trên template ngẫu nhiên (không cần mặt), in kích thước gallery và thời gian tìm kiếm trung vị, thời gian trên mỗi phép so sánh. Số đo phụ thuộc CPU của máy chạy; báo cáo cần ghi rõ cấu hình máy khi trích dẫn.

## 6. Gợi ý cho đoạn demo V3 (dữ liệu và trường hợp quyết định sai)

- Chỉ dùng ảnh mặt tổng hợp `SynthASpoof`, mẫu công khai đúng giấy phép, hoặc mặt của thành viên nhóm có đồng ý bằng văn bản.
- Cặp genuine: đăng ký một ảnh, xác thực bằng một ảnh khác cùng người. Cặp impostor: xác thực ảnh người B với tên người A.
- Tấn công in/phát lại của người đã đăng ký: kỳ vọng PAD chặn (`pad_attack`). Nếu PAD cho qua thì đó chính là một quyết định sai cần giải thích.
- Quyết định sai có căn cứ trong kết quả đã commit: trên tập khác bộ dữ liệu `seminar2/results/crossdata_allseeds_20261113/crossdata_results.json`, cả 6 checkpoint `fsl_nuaa_best_s*` (FSL huấn luyện trên NUAA) có APCER của loại `mask_3d_mannequin` bằng 100% ở ngưỡng 0,5 (đã khóa bằng kiểm thử hồi quy trong `seminar2/eval/test_metrics.py`) (kiểm tra bằng `python seminar2/eval/metrics.py --crossdata ...`, cột `WorstType`). Lý do: NUAA chỉ có ảnh in, mô hình chưa từng thấy vật giả 3D. Trên giao diện ngưỡng mặc định là 0,057 chứ không phải 0,5, nên cần chạy thử mẫu ma-nơ-canh thật sự trước khi quay và ghi đúng điểm số hiện ra; không khẳng định trước kết quả.
- Một quyết định sai khác có thể gặp ở bước so khớp: hai ảnh cùng người khác ánh sáng hoặc góc mặt cho cosine dưới 0,70 (từ chối nhầm), vì ngưỡng chưa hiệu chỉnh cho camera của nhóm.
