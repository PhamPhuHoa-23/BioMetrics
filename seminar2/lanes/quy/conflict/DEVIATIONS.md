# Khác với PREREG.md (viết trước khi có kết quả nào)

1. **Đổi máy:** A100 trên Google Cloud (`run_vm.py`), mỗi seed một máy, thay cho T4 của Kaggle. Lý do chỉ là tốc độ. Lượt Kaggle `bm-quy-conflict` lúc đổi còn trong hàng chờ; nếu nó chạy ra số thì chỉ dùng để đối chiếu, không dùng để quyết định.
2. Checkpoint chỉ học Synth (để so) cũng học trên A100 nên cùng loại máy.
3. `verdict.py` gộp nhiều file `probe.json` (mỗi máy, mỗi mô hình một file). Các quy tắc không đổi.
