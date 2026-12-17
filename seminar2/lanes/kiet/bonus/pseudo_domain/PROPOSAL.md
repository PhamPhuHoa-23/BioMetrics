# Đề xuất cải tiến: bộ ba bất đối xứng theo "miền giả" cho FSL trên SynthASpoof

Người soạn: Kiệt (cùng Claude Code), 17/12/2026. Đây là **đề xuất để Hòa quyết** (việc H2), chưa phải kết quả. Mã đã sẵn và đã chạy thử 200 bước; chưa chạy lượt dài nào.

## 1. Hạn chế nhắm tới và bằng chứng

**(a) FSL gần như không tổng quát hóa sang bộ khác khi chỉ học trên một nguồn.**
`seminar2/results/crossdata_allseeds_20261113/RESULTS.md` (mô hình học trên NUAA, chấm trên Unidata/Axon, 75 mẫu thật, 62 mẫu giả, 6 seed): AUC gộp của FSL là 0,475 (khoảng tin cậy 95%: 0,37 đến 0,58), ResNet-18 là 0,521; FSL không hơn ResNet-18 ở seed nào (0/6). Lưu ý: đó là học trên NUAA. Với SynthASpoof, nhóm chưa có số chạy dài (E1 của Minh chưa chạy). Smoke K2 (200 bước, chỉ 40 mẫu khác bộ, không phải kết quả) cho AUC Unidata/Axon từ 0,315 đến 0,355 ở cả 4 cấu hình.

**(b) Số trong miền đã bão hòa.** Smoke K2 (`seminar2/lanes/kiet/ablation/smoke/`): AUC test SynthASpoof từ 0,99997 đến 1,0 trên 1.000 ảnh sau 200 bước, ở cả 4 cấu hình. Vì vậy test trong miền không thể dùng làm thước đo chính cho bất kỳ cải tiến nào.

**(c) Số hạng bộ ba của FSL tắt rất nhanh trên dữ liệu này.** Trong log smoke `fsl_official_nolf_s2022/train.log`, giá trị bộ ba là 0,2346 ở bước 1, 0,0007 ở bước 60, 0,0005 ở bước 100 (nhân thêm trọng số 0,1). Nghĩa là sau vài chục bước, số hạng này gần như không còn tạo gradient.

**(d) Đọc mã gốc: bộ ba của FSL không dùng thông tin miền, kể cả trên OCIM.** Mã gốc huấn luyện FSL bằng `engine/abstract_engine.py::train_fsl_model` (bản vá 1 trong `seminar2/patches/apply_compat.py` dẫn FSL vào hàm này), hàm gọi `loss_criterion["ori_triplet"]`, tức `loss/triplet_loss.py::OriginalTripletLoss`, trên đặc trưng `ext_feat3.mean([-2, -1])` (512 chiều, không chuẩn hóa) với **nhãn nhị phân** 0 thật, 1 giả. Hàm `original_triplet_mining` lấy mọi mẫu làm mỏ neo, cộng **tổng** khoảng cách tới mọi mẫu cùng nhãn và **tổng** khoảng cách tới mọi mẫu khác nhãn, rồi đưa hiệu vào soft margin. Trên OCIM, miền chỉ quyết định cách ghép batch (mỗi miền một loader thật, một loader giả), không vào hàm mất mát. Hệ quả: mọi loại tấn công, dù in hay phát lại qua màn hình nào, đều bị kéo vào **một cụm duy nhất**, giống như mặt thật. SSDG (Jia và cộng sự, CVPR 2020) lập luận rằng tấn công đến từ nhiều phương tiện khác nhau nên không nên ép chúng gom lại; chỉ mặt thật mới cần gom chặt.

**(e) SynthASpoof có sẵn 4 phương tiện tấn công.** Thư mục `PAs/` có `PrintAttack`, `iPad_ReplayAttack`, `Samsung_ReplayAttack`, `Webcam_ReplayAttack`. Đây là "miền giả" tự nhiên cho phía tấn công.

**Điều chỉnh so với ý tưởng ban đầu.** Ý tưởng gồm hai phần: (1) batch cân bằng theo miền giả, (2) bộ ba bất đối xứng. Phần (1) **đã có sẵn** trong `seminar2/train_synthaspoof.py`: `SpeciesBalancedBatchSampler` cho mỗi batch 40 ảnh gồm 20 ảnh thật rồi 5 ảnh cho mỗi loại tấn công (test `test_wrapper_and_sampler_give_every_pseudo_domain_in_every_batch` kiểm điều này trên 50 batch). Cả mốc so sánh lẫn đề xuất đều dùng cùng bộ lấy mẫu, nên đề xuất chỉ đổi **một chỗ**: hàm mất mát bộ ba.

## 2. Giả thuyết

Nếu chỉ gom chặt mặt thật và để các loại tấn công tách nhau (thay vì gom mọi tấn công vào một cụm), ranh giới quyết định sẽ bám vào "thế nào là mặt thật" thay vì "giống một trong 4 kiểu tấn công đã thấy". Khi đó tấn công lạ ở bộ khác (in cắt rời, ma nơ canh 3D, màn hình khác) dễ rơi ra ngoài cụm thật hơn, nên AUC gộp khác bộ tăng và APCER của loại tấn công tệ nhất giảm.

## 3. Thay đổi chính xác

Bật bằng cờ `--pseudo-domain-triplet` (chỉ cho `--model fsl_official`, mặc định tắt). Mã: `seminar2/lanes/kiet/bonus/pseudo_domain/pseudo_domain.py`, nối vào `seminar2/train_synthaspoof.py`.

| | FSL gốc (`OriginalTripletLoss`) | Đề xuất (`PseudoDomainTripletLoss`) |
|---|---|---|
| Nhãn cho bộ ba | 2 lớp: thật, giả | 5 lớp: thật = 0; print = 1, replay_ipad = 2, replay_samsung = 3, replay_webcam = 4 |
| Mỏ neo | mọi mẫu | mọi mẫu (bỏ mỏ neo không có mẫu dương hoặc âm) |
| Mẫu dương của mỏ neo giả | mọi ảnh giả khác | chỉ ảnh giả **cùng phương tiện** |
| Mẫu âm của mỏ neo giả | mọi ảnh thật | ảnh thật **và** ảnh giả khác phương tiện |
| Gộp khoảng cách | tổng | trung bình |
| Dạng mất mát | softplus(tổng dương trừ tổng âm) | softplus(trung bình dương trừ trung bình âm), lấy trung bình qua mỏ neo |
| Đặc trưng, trọng số | `ext_feat3` trung bình không gian, không chuẩn hóa, λ = 0,1 | giữ nguyên |

Đổi tổng thành trung bình là bắt buộc: khi nhãn có 5 lớp, mỏ neo thật có 19 mẫu dương và 20 mẫu âm, còn mỏ neo giả chỉ có 4 mẫu dương và 35 mẫu âm; dùng tổng thì mỏ neo giả luôn thỏa lề và không có gradient. Vì vậy đề xuất gồm hai thay đổi đi liền (nhãn và cách gộp), không tách được bằng một cờ.

Giữ nguyên tuyệt đối: chia 70/15/15 theo người (`split_seed 2022`), file hộp MTCNN, bộ lấy mẫu, 4.000 bước, batch 40, AdamW, λ_LF = 1, λ_triplet = 0,1, cách chọn ngưỡng trên dev, mọi bước đánh giá. Khi cờ tắt, mất mát **trùng từng bit** với mã trước khi có cờ (test `test_default_flag_off_loss_is_bit_identical`, so `torch.equal` trên một lượt forward thật của FSL gốc).

**Chi phí suy luận: không đổi** (hàm mất mát chỉ chạy khi huấn luyện; mô hình, tham số và đường forward lúc chấm giữ nguyên).

## 4. Chạy thử 200 bước (smoke)

Kernel `boymagic/bm-fin-pdtri-smoke`, 2 GPU Tesla T4, mã ở commit `67f26af`. Hai lượt chạy song song, cùng seed 2022, cùng cài đặt smoke như K2: lượt có cờ (`fsl_official_pdtri`) và lượt đối chứng FSL gốc (`fsl_official_ctrl`). Log và JSON ở `seminar2/lanes/kiet/bonus/pseudo_domain/smoke/`.

- Cả hai lượt chạy xong (rc 0), mỗi lượt 10,0 phút, đã ghi `results.json` và `predictions.json.gz`.
- Mọi batch có đủ 5 miền giả: 200/200 bước, log in `pd_counts=[20, 5, 5, 5, 5]`.
- Số hạng mới hữu hạn ở cả 200 bước và không về 0: 0,6451 ở bước 1, 0,3531 ở bước 100, 0,1808 ở bước 200. Trong cùng lượt, bộ ba gốc của FSL tính trên cùng đặc trưng (chỉ để ghi log) là 0,0000 ở các bước 100, 160, 180. Lượt đối chứng cho bộ ba gốc 0,0006 ở bước 60 và 100. Tức là số hạng mới còn tạo gradient khi số hạng cũ đã tắt.
- Tốc độ: 0,770 giây/bước ở bước 101 đến 200 cho **cả hai** lượt (đọc zip lần đầu, hai lượt chung một máy). Thêm số hạng mới không làm chậm thấy được; nút thắt là đọc dữ liệu.
- Chi phí suy luận trùng nhau: 12,024 triệu tham số, 6,416 GFLOPs ở ảnh 256×256.
- Quan sát, chưa phải kết quả (1 seed, 200 bước): AUC test 0,99945 so với 0,99988; AUC Unidata/Axon trên 40 mẫu 0,3025 so với 0,320; AUC NUAA 0,347 so với 0,477. Con số NUAA thấp hơn ở lượt có cờ là một dấu hiệu cần theo dõi (xem rủi ro 2), không đủ để kết luận gì.

## 5. Rủi ro

1. **Bão hòa trong miền.** AUC test SynthASpoof đã gần 1,0 sau 200 bước ở smoke K2. Đề xuất không thể "thắng" trong miền; đo chính phải là khác bộ.
2. **Mặt thật của SynthASpoof là mặt tổng hợp.** Gom chặt cụm "thật" quanh mặt tổng hợp có thể làm mặt người thật ở bộ khác bị đẩy ra ngoài cụm, tức BPCER khác bộ tăng. Vì vậy BPCER khác bộ là chỉ số phụ bắt buộc phải báo.
3. **Tập khác bộ nhỏ.** Unidata/Axon chỉ có 75 thật, 62 giả (theo `crossdata_allseeds_20261113`); khoảng tin cậy sẽ rộng, 3 seed có thể không đủ để thấy khác biệt nhỏ.
4. **Trọng số bộ ba nhỏ** (0,1). Có thể đổi bộ ba không đổi được gì đáng kể. Kết quả K2 cấu hình (b) "bỏ bộ ba" sẽ cho biết bộ ba gốc có ảnh hưởng hay không. Không tinh chỉnh λ sau khi thấy kết quả.
5. **Hai thay đổi đi liền** (nhãn 5 lớp và trung bình thay tổng). Nếu có khác biệt, không quy được riêng cho phần nào.
6. **Phụ thuộc E1 của Minh.** So sánh ghép cặp chỉ hợp lệ nếu E1 `fsl_official` dùng cùng revision mã (phần mặc định), cùng file hộp, cùng số bước và cùng seed. Nếu khác, phải chạy lại mốc với cùng cài đặt trước khi kết luận.
7. **Phép ánh xạ phương tiện sang "miền"** chỉ là giả định: 4 thư mục khác nhau về thiết bị chụp lại, không chắc khác nhau đủ để coi là miền.

## 6. Kế hoạch tiền đăng ký (ghi trước khi chạy dài)

- **So sánh:** `fsl_official_pdtri` (có cờ) với `fsl_official` E1 của Minh, seed 2022, 2023, 2024, checkpoint bước cuối, ngưỡng EER trên dev SynthASpoof áp nguyên sang khác bộ.
- **Chỉ số chính:** AUC gộp Unidata/Axon (thật so với mọi tấn công). **Đồng chính:** APCER của loại tấn công tệ nhất trên Unidata/Axon tại ngưỡng dev.
- **Chỉ số phụ:** AUC và HTER trên NUAA (nếu tải được), BPCER khác bộ, AUC từng loại tấn công; AUC test SynthASpoof chỉ để kiểm "không tệ hơn" với lề 0,010.
- **Thống kê:** hiệu ghép cặp theo seed và theo ảnh, khoảng tin cậy 95% bằng bootstrap hai tầng (seed rồi ảnh, 2.000 lần) trong `seminar2/eval/aggregate_runs.py`:

      python seminar2/eval/aggregate_runs.py <E1 fsl_official s2022> <s2023> <s2024> <pdtri s2022> <s2023> <s2024> --checkpoint final --split crossdata_unidata_axon

- **Quy tắc kết luận:** chỉ nói "đề xuất giúp" khi khoảng tin cậy của hiệu AUC gộp nằm hẳn trên 0 **và** AUC test không giảm quá 0,010 (cận dưới khoảng tin cậy trên −0,010). Khoảng tin cậy chứa 0 thì ghi "không phát hiện khác biệt". In số từng seed cạnh mọi trung bình.
- **Quy tắc dừng:** chạy đúng 3 seed một lần. Không thêm seed, không đổi λ, không đổi biến thể sau khi xem kết quả. Nếu không đạt quy tắc trên thì dừng hướng này và báo kết quả âm như vậy. Lượt hỏng vì hạ tầng (không có GPU, kernel bị giết, lỗi tải) chạy lại với cùng cấu hình và ghi lại.

## 7. Chi phí và lệnh chạy

- **Đã đo:** huấn luyện 0,770 giây/bước khi đọc zip lần đầu (smoke này) và 0,364 giây/bước khi zip đã nằm trong bộ nhớ đệm (smoke K2, cặp thứ hai). 4.000 bước vậy mất khoảng 0,4 đến 0,9 giờ huấn luyện mỗi lượt.
- **Chưa đo:** thời gian đánh giá ở cỡ đầy đủ (dev 4.000 ảnh × 8 lần, test đầy đủ, Unidata/Axon đầy đủ, NUAA 9.123 ảnh × 2 checkpoint). Ở smoke, phần ngoài huấn luyện mất khoảng 6,5 phút với tập đã cắt nhỏ. Ước lượng thô (chưa đo): 2 đến 3 giờ mỗi kernel, tổng khoảng 4 đến 6 giờ quota T4 cho 2 kernel. Mỗi kernel có hạn chót 11 giờ.
- **Quota:** tài khoản `boymagic` (acc2) còn 28,0 giờ T4 lúc 17/12, làm mới 19/12 00:00 UTC. Tài khoản này giữ file hộp `boymagic/bm-fin-boxes` nên không cần tải hộp lên lại.
- **Lệnh chạy (chỉ sau khi Hòa xác nhận):** 3 lượt = 2 kernel (seed 2022 và 2023 chung một kernel, mỗi GPU một lượt; seed 2024 một kernel):

      python seminar2/kaggle/synth/pdtri.py launch --nuaa-id-file seminar2/data/.nuaa_drive_id
      # thêm --dry để chỉ dựng thư mục kernel trong D:/tmp/bm-fin-stage mà không đẩy

  Kết quả kéo về bằng `seminar2/kaggle/synth/poll_and_pull.py` (lệnh launch ghi vào `campaign_20261217.tsv`). Trước khi chạy, kiểm lại với Minh rằng E1 `fsl_official` dùng cùng 4.000 bước, cùng file hộp và cùng revision cho phần mặc định; nếu không, ghi lại điều này trước lượt chạy đầu.


## Ghi chú sau khi chuyển vào lane Kiệt (17/12/2026, theo TASKS.md bản 2)
- Mã đã chuyển từ `seminar2/methods/` vào thư mục này; `seminar2/train_synthaspoof.py` (file dùng chung) đã trả về đúng bản trước commit `67f26af`. Cờ `--pseudo-domain-triplet` nay chỉ có trong bản sao riêng của lane: `train_pd.py` (giống hệt file dùng chung, chỉ thêm cờ này).
- Smoke đã chạy ở commit `67f26af` với đường dẫn cũ; kết quả vẫn đúng cho mã hiện tại vì nội dung không đổi, chỉ đổi chỗ để file.
- Theo TASKS.md bản 2, đối chứng là bản FSL đầy đủ của chính lane Kiệt (K3), không lấy lượt E1 của Minh. Đề xuất này là đầu vào cho bước H3 của Hòa; chỉ chạy dài khi Hòa gật đầu.
