# RealSR V3 x2 Experiment Matrix

| ID | Arch | Size | Params | Best PSNR | Best SSIM | Note |
|----|------|------|--------|-----------|-----------|------|
| E1_swinir_light | swinir | light | 0.61M | 30.43 | 0.865 | L1, batch8 |
| E2_swinir_capmatch | swinir | largeish | 3.96M | 30.54 | 0.868 | L1, batch4 accum2 |
| E3_mod_base | mod | base | 4.12M | 29.69 | 0.853 | UWCL, reused prior |
| E4_mod_large | mod | large | 10.21M | 22.45 | 0.600 | UWCL, batch1 bf16 undertrained |
| E5_swinir_classical | swinir | classical | 11.75M | 28.73 | 0.833 | L1, batch1 undertrained |

Protocol: Canon+Nikon Train scale2 (406 pairs), Test tiled eval 4 pairs.\
See `research/realsr-param-matrix/REPORT.md` for full analysis.
