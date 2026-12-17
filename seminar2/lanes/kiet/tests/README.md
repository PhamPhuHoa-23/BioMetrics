# K1: test suites on a clean Kaggle CPU image (2026-12-17)

- **Commit tested:** `6e023f550f9f794b9fefee3f89ccb19c33a5dc2e` (every committed `.py` under
  `seminar2/` at that commit, plus `requirements.txt` and the two cross-data JSONs that
  `test_metrics.py` reads, bundled by `seminar2/kaggle/synth/build.py --mode tests`).
- **Kernel:** `hunhtrungkit/bm-fin-k1-tests` version 2, CPU only (no `nvidia-smi`), Internet on.
- **Setup in the kernel:** `pip install -r requirements.txt` (rc 0; it replaced the image's
  albumentations 2.0.8 with 1.4.2 and timm 1.0.30 with 0.9.16, and built lmdb 1.4.1), then
  `pip install --no-deps facenet-pytorch`; `docs/UniDefense` cloned from GitHub and checked
  out at `6213c4e7cf932c2bedd27711bac0df6a0fa08afb`, so the parity tests ran instead of skipping.
- **Environment** (`env.txt`): Python 3.13.18, torch 2.11.0+cpu, torchvision 0.26.0+cpu,
  numpy 2.1.3, scipy 1.16.3, scikit-learn 1.6.1, timm 0.9.16, albumentations 1.4.2,
  OpenCV 4.14.0, matplotlib 3.10.0, Pillow 13.0.0, pytest 8.4.2. facenet-pytorch was installed but has no
  `__version__` attribute, so `env.txt` shows "MISSING AttributeError" for it.
- **Command:** `python -m pytest -p no:cacheprovider -v -rs <files>` from the repo root.

| Log | Files | Passed | Failed | Skipped |
|---|---|---|---|---|
| `pytest.log` | `seminar2/eval/test_metrics.py`, `seminar2/data/test_synthaspoof.py`, `seminar2/models/test_fsl_core.py`, `seminar2/test_train_synthaspoof.py`, `seminar2/posthoc/test_posthoc.py` | 51 | 0 | 0 |
| `pytest_ablation_switches.log` | `seminar2/patches/test_ablation_switches.py` (K2) | 6 | 0 | 0 |

The 16 warnings are library deprecation warnings (pyparsing via matplotlib, old timm import paths), none raised by the code under test.

Version 1 of the kernel (commit `1548162`) gave the same 51/51 on the five main files. It also had
1 failure in `test_ablation_switches.py::test_sim_off_is_identity`. That was a bug in the test
itself: it built the SIM weight tensor with 256 channels, but the official `RFFT2` stacks the
real and imaginary parts into 512. The fix (commit `6e023f5`) touched only the test file.

Other files: `tests_status.json` (return codes, minutes per suite), `pip_requirements.log` (tail of the pip output).
