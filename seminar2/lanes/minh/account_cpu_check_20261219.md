# Kaggle account CPU check, 2026-12-19

Each account successfully queried quota, pushed its own private CPU-only kernel `account-cpu-check-dec19`, reached `COMPLETE`, and returned both an `ACCOUNT_CHECK_OK` log line and `account_check.txt` with that content. The kernels contain no competition or dataset sources.

| Account | API and CPU push | Output retrieved | GPU evidence |
|---|---|---|---|
| chiboiz | success | success | no current T4 probe; older inventory says CPU-only |
| chinguyentran | success | success | no current T4 probe; older inventory says CPU-only |
| huynhthitrang | success | success | no current T4 probe; older inventory says CPU-only |
| loanothyphng | success | success | no current T4 probe; older inventory says CPU-only |
| vkhoinguyen | success | success | `bm-minh-t4-device-check` reported two Tesla T4 GPUs |

GPU quota query reported 30.00 hours remaining for the first four and 29.99 hours for `vkhoinguyen`. Quota is not proof of GPU access. The private SynthASpoof source still requires separate access; the CPU kernels did not attempt to mount it.
