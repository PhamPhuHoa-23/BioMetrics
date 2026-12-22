# Lane Minh → final report: which file fills which slot

For whoever merges `final/report/` (H4, Hòa). Every number below comes from a JSON file in lane Minh written by a pre-registered aggregation; nothing is hand-copied. Status as of 2026-12-22.

| Report slot (`final/report/`) | Source in lane Minh | Status |
|---|---|---|
| `\syn*` macros, Table `tab:synth` rows ResNet-18 and FSL (E1) | `e1/summary.json`, `RESULT.md` | filled 2026-12-20 |
| Table `tab:remove`, rows "tắt riêng" (K3) and "SIM theo từng ảnh" (H3); `\kthree*`, `\hthree*`, `\noise*` | `k3/summary.json`, `k3/hter.json`, `h3/summary.json`, `h3/hter.json`, `e2/replicate_gap.json` | filled 2026-12-22 |
| Figure `fig:roc-synth` | `plot_synth_curves.py` → `final/report/figures/roc_synth.png`, `det_synth.png` | filled 2026-12-22 |
| `\synAblTestAuc`, `\synAblTestHter`, `\synAblCdAuc`, Table `tab:synth` row "FSL tắt ba thành phần" (E2) | `e2/summary.json`, `e2/hter.json` | filled 2026-12-22 |
| `\synImpTestAuc`, `\synImpTestHter`, `\synImpCdAuc`, `\synImpDiff`, row "Bản cải tiến gọn nhẹ" (E3) | `e3/summary.json`, `e3/hter.json` | filled 2026-12-22 |
| `\posthocBefore`, `\posthocAfter`, section `sec:res-posthoc` | `posthoc/out/` + `posthoc/RESULT.md` | filled 2026-12-22, Table `tab:posthoc` |
| New evidence for the format-shortcut paragraph in `sec:res-synth` (C1) | `c1/verdict.json`, `c1/TABLE.md` | filled 2026-12-22 |
| `\varBestName`, `\varBestAuc` (5-variant screen) | none | section removed from the final report 2026-12-22 |

Wording rule carried from the PREREGs: a paired difference smaller than the same-seed cross-kernel gap (0.139 AUC on Unidata/Axon, 0.097 on NUAA over four kernels, `e2/replicate_gap.json`; the E3 gate keeps its registered 0.093 and 0.085) is reported as inside the noise floor, even when a CI excludes 0.
