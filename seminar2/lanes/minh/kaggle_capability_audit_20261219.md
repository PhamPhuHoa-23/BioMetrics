# Kaggle pool capability audit — 2026-12-19

Read-only API check of 33 enumerated profiles plus `trnnguynchis`: five authenticated; 29 returned `Authentication required` with their saved credentials. Authentication failure is not proof of account suspension.

All five authenticated accounts previously pushed a separate private CPU kernel, reached COMPLETE, and returned `ACCOUNT_CHECK_OK`. The four T4 probes below were submitted with `NvidiaTeslaT4`, no competition sources, and their logs all show `FileNotFoundError: nvidia-smi` (the probes failed; no T4 was observed). The `vkhoinguyen` device-check log independently showed two Tesla T4 GPUs.

| Account | CPU push | T4 check | Benchmark auth | Benchmark quota (daily / monthly left) |
|---|---|---|---|---|
| chiboiz | complete + output | no nvidia-smi | HTTP 403 | $10 / $100 |
| chinguyentran | complete + output | no nvidia-smi | HTTP 403 | $10 / $100 |
| huynhthitrang | complete + output | no nvidia-smi | HTTP 403 | $10 / $100 |
| loanothyphng | complete + output | no nvidia-smi | HTTP 403 | $10 / $100 |
| vkhoinguyen | complete + output | two Tesla T4 | success | $10 / $98.91 |

The CLI suggests missing phone or identity verification as a possible reason for the four 403 responses; the exact reason is not confirmed. A Model Proxy chat completion on `vkhoinguyen` using `gemini-3.5-flash-lite` returned HTTP 200 and `OK`. The displayed quota is not by itself proof of access.

The 29 profiles with failed saved credentials are: boymagic, chisboiz, chunaiu, daosyduyminh, devivrejoie, foundnotkiet, hnhhctiliu, hunhtrungkit, kakagotto, kit567, lethikimanh, minh2duy, mlbang, mlinh776, mlinhbng, nguyendinhhaduong, nvviet05, osduyminh, thinthinudng, tnkiet, tntduong, tonngohan, trngbotrn, trngthtnhi, trnnguynchis, trungkiet, trunkdabest, vietnamdz39, vinhdinhthien.
