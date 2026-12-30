# Q5. Kịch bản video demo đồ án (Quý, bản 4, 30/12/2026)

Cách quay, lịch và rủi ro: `video_plan.md`. Đây là danh sách cảnh: mỗi cảnh ghi mục của đề, thời lượng, những gì hiện trên màn hình, lệnh gõ thật, và lời thuyết minh nguyên văn.

Quy ước:
- `{...}` là số đọc từ chính lượt chạy trong video, điền khi dựng.
- Mọi lệnh chạy trong web terminal `ttyd` trên kernel Kaggle quay video (GPU T4), ở bản clone tại commit nộp bài.
- Lời thuyết minh nguyên văn để đọc nằm ở `video/narration.md` (giọng AI VieNeu-TTS, `video/make_audio.py`); các đoạn dưới đây là bản gốc.
- Làm mờ ảnh mặt NUAA ở cảnh 5 (`assemble.py --blur-faces`), giữ rõ điểm, ngưỡng và quyết định. Video chỉ gửi thầy và trợ giảng chấm.

Tổng thời lượng dự kiến: **9 phút 30 giây**.

---

## Cảnh 0. Mở đầu và mã commit (0:00-0:15)

**Màn hình:** terminal trống, gõ lệnh.

```bash
git clone -q $BUNDLE BioMetrics && cd BioMetrics
git log -1 --format='%h  %ad  %s' --date=short
```

**Thuyết minh:** "Nhóm 01, môn Sinh trắc học. Đây là video tái lập bài báo của Cao và Ma, hội nghị WACV 2025. Toàn bộ video quay trên kho mã của nhóm, tại commit đang hiện trên màn hình."

## Cảnh 1. Bài toán và phương pháp (0:15-1:05). Mục 1 của đề

**Màn hình:** trang trình bày gồm 3 hình lấy từ báo cáo: ví dụ ảnh thật, ảnh in, ảnh phát lại; sơ đồ FSL; bảng tóm tắt DFM và SIM. Mỗi hình khoảng 15 giây.

**Thuyết minh:** "Bài toán là chống giả mạo khuôn mặt: trước khi nhận diện, hệ thống phải biết người đứng trước camera là người thật, hay chỉ là ảnh in hoặc video phát lại. Mô hình thường học được một lối tắt: nó dựa vào dấu vết tần số của máy in hay màn hình ở bộ huấn luyện, nên đổi sang camera khác là hỏng. Bài báo đề xuất mô hình FSL, gồm hai khối thêm vào ResNet-18. Khối DFM che ngẫu nhiên một dải tần số của đặc trưng, để mô hình không dựa vào một dải duy nhất. Khối SIM giảm bớt các thành phần mang phong cách của ảnh, như màu và độ sáng."

## Cảnh 2. Môi trường và cài đặt (1:05-2:20). Mục 2 của đề

**Lệnh, gõ lần lượt:**

```bash
nvidia-smi -L ; lscpu | grep 'Model name' ; free -h | head -2 ; python --version
git submodule update --init docs/UniDefense
git -C docs/UniDefense log -1 --format='%h %ad' --date=short
python3 seminar2/patches/apply_compat.py docs/UniDefense
pip install -q -r requirements.txt          # tua nhanh, ghi "Đã tua nhanh {X} giây"
pip install -q --no-deps facenet-pytorch
python -m pytest -p no:cacheprovider -q seminar2/data/test_synthaspoof.py seminar2/eval/test_metrics.py \
       seminar2/models/test_fsl_core.py seminar2/test_train_synthaspoof.py   # đúng lệnh trong README
```

**Thuyết minh:** "Máy chạy là một máy Kaggle có GPU Tesla T4, cấu hình như trên màn hình. Nhóm cài theo đúng README: lấy kho mã, tải mã gốc của tác giả ở commit 6213c4e làm thư viện, rồi áp bốn bản vá tương thích. Mỗi bản vá chỉ sửa lỗi môi trường, như hàm next của Python 3 hay cách torchrun truyền rank, không đổi thuật toán. Sau đó cài thư viện và chạy bộ kiểm thử tự động. Bộ kiểm thử phải xanh hết trước khi chạy thực nghiệm. Kết quả: {số test pass} test đạt."

## Cảnh 3. Chạy thực nghiệm chính (2:20-4:20). Mục 3 của đề

Hai lượt huấn luyện thật, nối tiếp trong cùng terminal: (3a) FSL trên NUAA, seed 2022 (phương án A); (3b) E1 trên SynthASpoof, đúng lệnh của lane Minh, seed 2022. SynthASpoof được tải thẳng trên Kaggle (kernel `bm-synthaspoof-fetch`), không qua máy cá nhân.

**Lệnh:**

```bash
# 3a
python seminar2/data/prepare_nuaa.py --src $NUAA --root $DATA
python seminar2/lanes/quy/video/nuaa_config.py --repo docs/UniDefense --data $DATA --seed 2022   # in ra phần cấu hình khác mặc định
cd docs/UniDefense
torchrun --nproc_per_node=1 --master_port 10020 main.py --config config/ocim/model_nuaa.yml --engine OCIM --offline
cd ../..
# 3b
python seminar2/train_synthaspoof.py --model fsl_official --seed 2022 --split-seed 2022 --zip $ZIP --steps 4000 \
  --pretrained docs/UniDefense/ckpt/resnet18-5c106cde.pth --unidefense-repo docs/UniDefense \
  --out-dir runs/e1_fsl_official_s2022 --workers 4 --boxes seminar2/lanes/minh/data/synthaspoof_mtcnn_boxes.json.gz \
  --require-boxes --expected-box-keys 103797 --crossdata-root /kaggle/input --nuaa-dir $NUAA
```

**Màn hình:**
- Quay 20 giây log đầu: số ảnh train/test, mô hình FSL, các dòng loss.
- Đoạn huấn luyện chạy nhanh gấp {k} lần, góc trên có dòng **"Đã tua nhanh {X} phút {Y} giây"**.
- Quay thật 15 giây cuối: các dòng `Eval Step ..., HTER ..., AUC ...`.

**Thuyết minh:** "Thực nghiệm chính chạy mã gốc của tác giả, không sửa thuật toán. Nhóm chuyển bộ NUAA sang định dạng mà mã gốc đọc được: tập train chính thức của NUAA vào vị trí train, tập test chính thức vào vị trí test. Đây là lệnh huấn luyện của chính tác giả. Phần huấn luyện mất {X} phút nên được tua nhanh, thời gian đã bỏ qua ghi ở góc trên. Kết thúc, mô hình đạt AUC {AUC} và HTER {HTER} phần trăm trên tập test NUAA. Trong báo cáo, cùng seed 2022 với 8 lần chạy, HTER trung bình theo cách chọn của mã là 7,65 phần trăm. Chạy lại trên GPU không ra giống từng chữ số, nên chỉ so sánh gần đúng."

## Cảnh 4. Kết quả (4:20-5:50). Mục 4 của đề

**Lệnh:**

```bash
python seminar2/lanes/quy/video/show_results.py --nuaa docs/UniDefense/runs/FSL/NUAA_s2022/records.txt \
       --e1 runs/e1_fsl_official_s2022/results.json   # số của hai lượt vừa chạy, cạnh lượt cùng seed nhóm đã lưu
python seminar2/repro/recompute_from_release.py --out tmp/recompute     # tính lại bảng NUAA 8 seed, kiểm từng byte, xuất ROC/DET chéo miền
ls tmp/recompute runs/e1_fsl_official_s2022/plots
```

ROC/DET của lượt E1 vừa chạy do chính `train_synthaspoof.py` vẽ (`runs/e1_fsl_official_s2022/plots/`). Không chạy `aggregate_m4.py` trong video: nó cần các file `predictions.json.gz` mà lane Minh không commit (bị `.gitignore`), nên bảng E1 ba seed lấy từ báo cáo.

**Màn hình:**
- Dòng báo "byte-identical" của bước tính lại, rồi ROC và DET vừa xuất ra.
- Bảng NUAA 8 seed và bảng E1 SynthASpoof, đặt cạnh bảng tương ứng trong báo cáo.
- Bảng 4 của bài báo, chỉ để nói vì sao không so trực tiếp được.

**Thuyết minh:** "Lệnh này tính lại các bảng trong báo cáo từ kết quả nhóm đã lưu, và kiểm từng byte xem có trùng với bản đã commit không. Đường ROC và DET vừa được mã xuất ra từ điểm số chéo miền đã lưu. Trên NUAA, qua 8 seed, FSL và ResNet-18 ngang nhau: HTER 7,65 so với 7,57 phần trăm. Trên SynthASpoof, AUC trong cùng bộ đã bão hòa ở mức xấp xỉ 1 cho cả hai mô hình, nên con số đáng xem là chéo miền: sang Unidata và NUAA, AUC của cả hai đều dưới mức ngẫu nhiên, 0,41 so với 0,43 trên Unidata. Nhóm không xin được bộ OCIM mà bài báo dùng, nên không đặt số này cạnh Bảng 4 của bài báo như một phép so sánh trực tiếp."

## Cảnh 5. Đăng ký, xác thực, định danh (5:50-8:10). Mục 5 của đề

**Lệnh mở demo (đã chạy sẵn trong kernel, chỉ quay trang web):**

```bash
python seminar2/demo/run_demo.py --check
python seminar2/demo/run_demo.py --device auto      # http://127.0.0.1:8000
```

Ảnh lấy theo `video/pick/samples.json` do `pick_samples.py` chọn trước, cùng máy chủ demo, cùng checkpoint: người 0004, 0006, 0007 (ba người có ảnh thật ở cả train và test, Q1), mỗi người đăng ký 2 ảnh. Ảnh mặt được làm mờ khi dựng.

| Bước | Ảnh (NUAA `ClientFace/`) | Kết quả khi chọn |
|---|---|---|
| genuine | `0007/0007_01_05_03_432.jpg`, xưng `nguoi_0007` | chấp nhận, cosine 0,913 |
| impostor | `0004/0004_01_06_03_448.jpg`, xưng `nguoi_0006` | từ chối, cosine 0,148 |
| quyết định sai | `0004/0004_01_06_03_410.jpg`, xưng `nguoi_0004` | **từ chối nhầm người thật**, cosine 0,697 < 0,70 |
| định danh | ảnh genuine ở trên, không xưng tên | |

Lúc chọn: 23/36 lượt genuine được chấp nhận, 0/36 impostor lọt, 36/36 ảnh in bị cổng PAD chặn. Vì không ảnh in nào lọt, lỗi đem ra giải thích là từ chối nhầm, nguyên nhân là ngưỡng cosine 0,70 chưa hiệu chỉnh.

| Bước | Thao tác Playwright | Thuyết minh |
|---|---|---|
| 5a | Nhập tên `nguoi_A`, tải ảnh phiên 01 của người A, bấm Đăng ký. Làm lại với ảnh thứ hai | "Đăng ký người A bằng hai ảnh thật. Trước khi lưu, cổng chống giả mạo kiểm ảnh có phải ảnh thật không, rồi mới lưu mẫu khuôn mặt 512 chiều." |
| 5b | Tương tự, đăng ký `nguoi_B` | "Đăng ký thêm người B." |
| 5c | **Genuine:** ảnh phiên 03 của A, xưng là `nguoi_A`, bấm Xác thực | "Cặp genuine: ảnh khác của chính người A, chụp ở phiên khác. Xác suất giả là {p}, độ tương đồng cosine là {c}, trên ngưỡng 0,70, nên hệ thống chấp nhận." |
| 5d | **Impostor:** ảnh của B, xưng là `nguoi_A` | "Cặp impostor: người B xưng là A. Cosine chỉ {c}, dưới ngưỡng, nên hệ thống từ chối." |
| 5e | **Quyết định sai:** trường hợp đã chọn trước | Viết theo trường hợp thực tế, ví dụ (a): "Đây là ảnh in của người A. Cổng chống giả mạo cho xác suất giả {p}, thấp hơn ngưỡng {t}, nên ảnh in lọt qua và được chấp nhận là A. Đây là lỗi nguy hiểm nhất: tấn công thành công. Nguyên nhân: ngưỡng được chọn trên tập train NUAA và không mang sang được ảnh này; ngưỡng cosine 0,70 lấy từ thư viện DeepFace, chưa chỉnh trên dữ liệu của nhóm." |
| 5f | **Định danh 1:N:** ảnh của A, không nhập tên | "Định danh một-nhiều: không cần xưng tên, hệ thống so với cả gallery và trả về người giống nhất, kèm cosine của từng ứng viên." |

## Cảnh 6. Phần mở rộng (8:10-9:15). Mục 6 của đề

**Màn hình:** `seminar2/lanes/quy/q2/dfm_coverage.png`; bảng Q3 trong `seminar2/lanes/quy/RESULT.md`; bảng cải tiến và cắt bỏ trong báo cáo.

**Thuyết minh:** "Nhóm kiểm thêm ba hạn chế của phương pháp. Một: trên NUAA, mọi người ở tập train đều có mặt ở tập test, nhưng ở phiên chụp khác, và không ảnh nào trùng. Nghĩa là số trên NUAA đo người đã gặp ở phiên chụp mới, chưa đo được với người lạ. Hai: mặt nạ DFM chỉ che được 142 trên 256 ô tần số, còn 113 ô tần số cao ở bốn góc không bao giờ bị che. Ba: khối SIM chia cho giá trị lớn nhất của cả batch, nên điểm của một ảnh phụ thuộc các ảnh đi cùng. Trên NUAA, điểm lệch tới 0,44 và làm đổi một đến hai quyết định trên một trăm ảnh. Sửa đúng một dòng để chia theo từng ảnh thì độ lệch biến mất. Nhóm còn chạy thêm trên SynthASpoof, mỗi cấu hình ba seed. Tắt lần lượt từng thành phần của FSL: chưa thấy khác biệt nào vượt mức nhiễu. Tính SIM theo từng ảnh: điểm hết phụ thuộc batch, AUC trong cùng bộ vẫn là 99,99 phần trăm. Bản gọn nhẹ: bớt 35 phần trăm số tham số mà không kém trong cùng bộ. Nhưng khi đổi sang bộ khác, chưa bản nào tốt hơn rõ rệt."

## Cảnh 7. Kết (9:15-9:30)

**Màn hình:** bảng phân công trong báo cáo.

**Thuyết minh:** "Mã nguồn, lệnh chạy và kết quả đều có trong kho của nhóm tại commit ở đầu video. Cảm ơn thầy cô đã theo dõi."

---

## Đối chiếu với 6 mục bắt buộc

| Mục của đề | Cảnh |
|---|---|
| 1. Giới thiệu bài toán và phương pháp (tối đa 1 phút) | 1 (50 giây) |
| 2. Môi trường và cài đặt | 2 |
| 3. Chạy thực nghiệm chính, có log, tua nhanh có ghi chú | 3 |
| 4. Bảng số và ROC/DET xuất từ mã, đối chiếu báo cáo và bài báo | 4 |
| 5. Đăng ký rồi xác thực hoặc định danh: genuine, impostor, một quyết định sai kèm giải thích | 5 |
| 6. Phần mở rộng | 6 |
