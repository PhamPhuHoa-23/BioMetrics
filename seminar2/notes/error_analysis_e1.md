# Phân tích lỗi E1: vì sao AUC chéo miền dưới 50%

Nguồn số: `seminar2/lanes/minh/error_analysis/summary.json`, tạo bởi `seminar2/lanes/minh/error_analysis.py` từ 6 lượt E1 (ResNet-18 và FSL gốc, seed 2022 đến 2024, checkpoint `final`, ngưỡng EER trên dev). Số là trung bình 3 seed. Các seed dùng chung 137 mẫu Unidata/Axon, nên 3 seed không cho 3 lần lấy mẫu độc lập; mọi nhận định dưới đây là mô tả, chưa có khoảng tin cậy.

## 1. Trong miền: lỗi gần như bằng 0 và gom vào một loại tấn công
APCER theo loại trên tập thử SynthASpoof (phần trăm, ba seed): FSL ở `print` là 0,53, 5,98 và 0,53; ở ba loại phát lại tối đa 0,56. ResNet-18 ở `print` là 0, 0,53 và 0; ở loại phát lại tối đa 0,11. Một seed (FSL 2023) tạo ra gần hết sai số: nó giải thích vì sao HTER của FSL là 0,21 ± 0,27 còn ResNet-18 là 0,06 ± 0,05. Ảnh in chỉ có 3.800 trên 103.797 ảnh (3,7%).

## 2. Unidata/Axon: điểm giả bám theo định dạng, không bám theo việc có tấn công
| Nhóm mẫu (số mẫu mỗi seed) | ResNet-18: điểm giữa, tỉ lệ bị gọi là giả | FSL: điểm giữa, tỉ lệ bị gọi là giả |
|---|---|---|
| Thật, ảnh tĩnh (41) | 0,35 và 47% | 0,50 và 45% |
| **Thật, khung hình từ video (34)** | **0,997 và 76%** | **0,98 và 70%** |
| Giả: phát lại màn hình (24) | 0,87 và 82% | 0,90 và 61% |
| Giả: in A4 (9) | 0,09 và 15% | 0,08 và 0% |
| Giả: in cắt rời (9) | 0,47 và 44% | 0,51 và 11% |
| Giả: mặt nạ 3D (20, ảnh) | 0,37 và 40% | 0,74 và 48% |

AUC theo lát cắt: chỉ video 0,33 (ResNet-18) và 0,28 (FSL); chỉ ảnh tĩnh 0,48 và 0,54; mặt thật dạng video so với ảnh in 0,21 và 0,13; mặt thật dạng video so với phát lại 0,42 và 0,40.

Đọc: trong cùng định dạng video, mô hình xếp mặt thật cao hơn nhiều vật giả (AUC xuống tới 0,13). Trên ảnh tĩnh nó ở mức ngẫu nhiên. Mô hình đã học một tín hiệu "trông như khung hình video hoặc màn hình", và tín hiệu đó bật lên với mặt thật quay bằng video, tắt với ảnh in A4. Đó là lý do AUC gộp dưới 50%, không phải do ngưỡng hay nhãn bị đảo.

## 3. NUAA: mô hình gọi gần như mọi ảnh là giả, AUC không đọc được
Ở mọi seed, 100% ảnh thật và 99,6% đến 100% ảnh in có điểm giả trên 0,5. Điểm bị bão hòa: 99,5% ảnh thật của ResNet-18 đạt 0,9999 hoặc hơn (FSL: 86,5%). Thứ hạng giữa các điểm gần bằng 1 là nhiễu số học, nên AUC 0,20 đến 0,29 trên NUAA không nói gì về khả năng phân biệt. Số đọc được là BPCER 100% ở ngưỡng 0,5 (mọi người thật bị từ chối). NUAA là ảnh đã cắt sẵn mặt, nhỏ và mờ hơn ảnh tổng hợp sắc nét, nên đây là sai lệch miền rõ nhất.

## 4. Giả thuyết giải thích (chưa kiểm chứng)
1. Huấn luyện toàn ảnh PNG không nén; tấn công phát lại chiếm 75 nghìn ảnh nên "có dấu vết màn hình hoặc nén" là đường tắt rẻ nhất. Nó bật với khung video thật.
2. In A4 hiếm (3,7%) và không có dấu vết màn hình, nên bị xem là thật.
3. SIM chia theo cực đại của cả lô (`fsl.py:256`) có thể làm điểm FSL phụ thuộc lô; chờ kết quả Q3.

## 5. Phép thử tiếp theo (rẻ, có thể bác bỏ giả thuyết 1)
Nén lại tập thử SynthASpoof bằng JPEG và H.264 ở vài mức chất lượng rồi chấm lại bằng cùng checkpoint. Nếu điểm giả của ảnh thật tăng theo mức nén thì giả thuyết 1 đúng. Phép thứ hai: tăng mẫu ảnh in và chỉ đo lại APCER `print` và AUC "thật dạng video so với in A4".

## 6. Hệ quả cho báo cáo
Kết quả "FSL không hơn ResNet-18" nên đi cùng câu: cả hai chỉ học một đường tắt định dạng khi huấn luyện thuần tổng hợp, và đường tắt đó chính là loại mà bài gốc muốn loại bỏ. Câu này mạnh hơn "chéo miền thấp" vì có số theo từng loại mẫu. Giới hạn: 137 mẫu, ba seed không độc lập, giả thuyết cơ chế chưa kiểm.

## Check: is the cross-domain error a threshold shift? (2026-12-20)

Script `seminar2/lanes/minh/target_threshold.py`, output `seminar2/lanes/minh/target_threshold/summary.json`. HTER at the dev-EER threshold versus at the target set's own EER threshold (an oracle that no deployed system has), mean ± std over 3 seeds:

| model | set | HTER, dev threshold | HTER, target-EER threshold |
|---|---|---|---|
| erm | Unidata/Axon | 0.534 ± 0.025 | 0.565 ± 0.028 |
| fsl_official | Unidata/Axon | 0.576 ± 0.037 | 0.575 ± 0.015 |
| erm | NUAA | 0.501 ± 0.002 | 0.708 ± 0.095 |
| fsl_official | NUAA | 0.503 ± 0.004 | 0.762 ± 0.041 |

Even the oracle threshold leaves HTER above 0.5. So the cross-domain failure is in the ranking (AUC below 0.5), not in a shifted score scale: recalibrating the threshold on target data cannot repair it. Dev thresholds also vary widely across seeds (erm 0.27 to 0.71, fsl 0.50 to 0.999), a second sign that the score scale is unstable. This supports keeping cross-domain AUC and per-slice AUC as the H3 gate and dropping cross-domain HTER as a gate.
