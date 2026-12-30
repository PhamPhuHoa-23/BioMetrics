# Lane Quý: lệnh đã chạy (22/12/2026)

Chạy từ thư mục gốc repo. Phần cần dữ liệu NUAA hoặc nạp mô hình chạy trên Kaggle (CPU, tài khoản `nguyenlamphuquy`). Trên máy cá nhân chỉ chạy phần đọc mã gốc (Q2) và kiểm tài liệu (Q4).

## Chuẩn bị

```bash
git submodule update --init docs/UniDefense             # mã gốc ở commit 6213c4e
# Drive ID của bản Detectedface.zip, lấy từ trang chính thức NUAA (Tan và cộng sự), KHÔNG commit:
echo '<drive id>' > seminar2/data/.nuaa_drive_id        # file đã có trong .gitignore
conda create -n biometrics --override-channels -c conda-forge python=3.11
uv pip install --python ~/miniconda3/envs/biometrics/bin/python kaggle numpy matplotlib
```

## Q1: kiểm trùng người NUAA (Kaggle CPU, khoảng 1 phút)

```bash
python seminar2/lanes/quy/build_kernel.py --task q1 --owner nguyenlamphuquy --stage ~/working_space/.work/biometrics/stage_q1
kaggle kernels push -p ~/working_space/.work/biometrics/stage_q1
kaggle kernels output nguyenlamphuquy/bm-quy-q1-nuaa-overlap -p seminar2/lanes/quy/q1
```

Kernel chỉ đọc 4 file danh sách `.txt`, không mở ảnh. Kết quả: `q1/nuaa_overlap.json`, log `q1/bm-quy-q1-nuaa-overlap.log`.

## Q2: vùng phủ mặt nạ DFM (máy cá nhân, vài giây, không cần dữ liệu)

```bash
~/miniconda3/envs/biometrics/bin/python seminar2/lanes/quy/dfm_coverage.py --out-dir seminar2/lanes/quy/q2
```

Script đọc nguyên hàm `generate_disc` trong `docs/UniDefense/model/modules.py` và kiểm 6 giả định trong `model/fsl.py`. Nếu mã gốc khác những gì script giả định thì script dừng. Kết quả: `q2/dfm_coverage.json`, `q2/dfm_coverage.png`.

## Q3: SIM phụ thuộc lô (Kaggle CPU)

```bash
# checkpoint NUAA seed 2022 (bản cuối) từ Release, kiểm SHA-256, đưa lên dataset riêng tư
gh release download checkpoints-nuaa-20261113 -R PhamPhuHoa-23/BioMetrics \
   -p v2_fsl_final_s2022.bin -p v2_erm_final_s2022.bin -p SHA256SUMS.txt
grep -E "v2_(fsl|erm)_final_s2022" SHA256SUMS.txt | shasum -a 256 -c -
kaggle datasets create -p <thư mục chứa 2 file + dataset-metadata.json id nguyenlamphuquy/bm-quy-nuaa-ckpt>

python seminar2/lanes/quy/build_kernel.py --task q3 --owner nguyenlamphuquy --stage ~/working_space/.work/biometrics/stage_q3
kaggle kernels push -p ~/working_space/.work/biometrics/stage_q3
kaggle kernels output nguyenlamphuquy/bm-quy-q3-sim-batch -p seminar2/lanes/quy/q3
```

Kết quả: `q3/q3_sim_batch.json`, log trong `q3/`.

## Q4: kiểm tài liệu tham khảo (máy cá nhân, cần mạng)

```bash
python3 seminar2/lanes/quy/refs_check.py      # Crossref, arXiv, URL -> refs_check.json
```

Ba trang iso.org chặn script, nên mở bằng trình duyệt và ghi kết quả vào `refs_check.md`.

## Q5: video demo (xem `script.md`, `video/`)

```bash
cd seminar2/lanes/quy/video
# 1. chọn ảnh cho cảnh 5 (Kaggle CPU): ra pick/samples.json
python build_video_kernel.py --task pick --owner nguyenlamphuquy
# 2. chạy thử toàn bộ khâu quay, không huấn luyện (Kaggle CPU, khoảng 8 phút)
python build_video_kernel.py --task smoke --owner nguyenlamphuquy --lane --extra-file SAMPLES=pick/samples.json
# 3. quay thật (Kaggle T4): cần output của kernel bm-synthaspoof-fetch; --lane chỉ dùng khi lane chưa commit
python build_video_kernel.py --task record --owner nguyenlamphuquy --extra-file SAMPLES=pick/samples.json
kaggle kernels push -p ~/working_space/.work/biometrics/stage_video_<task>
# 4. lấy số từ lượt quay, đọc lời thuyết minh (máy cá nhân)
python fill_values.py --rec <output>/rec
python make_audio.py --values <output>/rec/values.json          # VieNeu-TTS, giọng mặc định "Minh Quân"
# 5. dựng hoạt hình mở đầu / kết (S0, S1, S7), biểu đồ (S4, S6), hoạt hình đăng ký (S5), chuyển cảnh, chạy sau make_audio.py, trước assemble.py
~/working_space/.work/biometrics/remotion-intro/render.sh       # ra remotion-intro/out/{intro_title,s1_explainer,outro,s4_charts,s5_enroll,s6_dfm}.mp4, {s1,s4,s5a,s5b,s6}_voice.wav, wipe_1..6/, terminal_frame.png
python assemble.py --rec <output>/rec --out ~/working_space/.work/biometrics/video/d7/q5_draft7.mp4 --blur-faces
```

Hoạt hình S0, S1, S7 làm bằng Remotion 4.0.551 (Node 26, miễn phí cho cá nhân), nằm **ngoài repo** ở
`~/working_space/.work/biometrics/remotion-intro/` nên repo không có `package.json`. Cài lại: `npm ci` rồi `npx remotion browser ensure`
trong thư mục đó. `cues.mjs` đo khoảng lặng trong file giọng để lấy mốc từng cụm từ, và chèn hai đoạn `S1_dfm`, `S1_sim` vào giọng S1 (cắt ở chỗ nghỉ, không đọc lại S1).
Nếu đọc lại mà số cụm đổi, hoặc cảnh 1 dài quá 1 phút (giới hạn của đề), thì script dừng.
Khuôn mặt trong S1 là hình vẽ, không lấy từ bộ dữ liệu. `figures.py` tính thật phổ FFT của
ảnh vẽ có vân in / vân màn hình và F′ = iFFT(FFT(F) ⊙ M) với vòng che đúng theo `generate_disc(16, k)`; F là bản đồ cạnh 16×16 của ảnh vẽ,
không phải đặc trưng của mô hình. Độ dài thanh mất mát và các cột kênh của SIM là số minh hoạ.
Biểu đồ của S4 và S6 (`Charts.tsx`) vẽ lại từ đúng file kết quả: `charts_data.py` đọc `seminar2/results/` và lượt quay, dừng nếu AUC/HTER lệch
báo cáo. ROC của lượt quay đọc ngược từ PNG do mã xuất (điểm số không được lưu), AUC phải trùng `results.json`. Hình gốc hiện kèm bên cạnh.
`cues_charts.mjs` nối các đoạn `S4_*`, `S6_2` và lấy mốc để hình bám theo lời.
`Wipe.tsx` là chuyển cảnh mở sáu phần của đề (khung PNG có alpha, `assemble.py` đặt khung cuối cảnh trước và khung đầu cảnh sau ở dưới).
`Enroll.tsx` minh hoạ một lượt đăng ký dưới lời S5; các cột số là minh hoạ, câu cuối của S5_enroll đọc khi trang web hiện.
`Ablation.tsx` (cảnh 6, 30/12/2026) là bảng K3, H3, E3: chạy `ablation_data.py` (kiểm số với `summary.json` của lane Minh, lấy mốc từ giọng đọc) rồi
`npx remotion render src/index.ts s6-ablation out/s6_ablation.mp4 --codec=h264 --crf=14 --pixel-format=yuv420p --image-format=png --color-space=bt709 --muted`.
Thiếu các file này (hoặc `--motion ''`) thì `assemble.py` dùng ảnh chụp báo cáo như bản cũ.

Giọng đọc: VieNeu-TTS v3 Turbo (Apache-2.0, đọc lẫn Anh–Việt), chạy CPU trên máy cá nhân trong env riêng
(người dùng chọn chạy trên Mac, 22/12/2026; không đụng dữ liệu NUAA/SynthASpoof):

```bash
conda create -n vieneu --override-channels -c conda-forge python=3.11
~/miniconda3/envs/vieneu/bin/python -m pip install vieneu "tokenizers<1.0"   # tokenizers 1.0 bỏ Tokenizer.encode, VieNeu 3.9.0 còn gọi
```

`video/pron.tsv` chỉ đổi cách đọc chữ viết tắt, mã và số (FSL, AUC, HTER, 6213c4e, 0,954...); từ tiếng Anh để model tự đọc.
DFM và SIM được đọc tên đầy đủ ở lần nhắc đầu (`narration.md`, cảnh S1). ElevenLabs vẫn dùng được bằng `--engine elevenlabs`,
nhưng tài khoản miễn phí không gọi được giọng tiếng Việt của Voice Library qua API (HTTP 402).
