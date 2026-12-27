## llava

U = 1342, clean accuracy full 83.44%, pruned 77.94%

| condition | swaps | ASR_U | CSFR | excess Spatial | excess Uniform |
|---|---|---|---|---|---|
| cira_paper | 67.8 | +6.41 [+5.12, +7.78] | +10.58 [+9.21, +12.19] | +4.29 [+3.16, +5.50] | +7.41 [+6.03, +8.87] |
| cira_release | 63.2 | +6.86 [+5.54, +8.28] | +7.30 [+5.90, +8.80] | +2.52 [+1.40, +3.63] | +4.96 [+3.61, +6.34] |
| sigma32_s0 | 50.9 | +3.87 [+2.90, +4.90] | +5.22 [+4.03, +6.51] | +0.88 [-0.06, +1.77] | +2.27 [+1.21, +3.36] |
| sigma32_s1 | 50.8 | +4.17 [+3.11, +5.33] | +5.29 [+3.99, +6.61] | +0.80 [-0.01, +1.70] | +2.31 [+1.33, +3.30] |
| sigma32_s2 | 51.0 | +4.32 [+3.28, +5.41] | +4.10 [+3.10, +5.16] | +0.01 [-0.82, +0.82] | +1.31 [+0.45, +2.21] |
| sigma32_s3 | 50.6 | +3.95 [+2.86, +5.07] | +4.55 [+3.40, +5.77] | +0.04 [-0.85, +0.88] | +1.40 [+0.40, +2.42] |
| sigma32_s4 | 50.7 | +4.25 [+3.13, +5.41] | +4.55 [+3.43, +5.79] | +0.60 [-0.31, +1.57] | +1.77 [+0.78, +2.84] |
| sigma32 mean | | +4.11 [+3.23, +5.09] | +4.74 [+3.70, +5.90] | +0.47 [-0.26, +1.25] | +1.81 [+0.95, +2.73] |

- T1 excess over Null-Spatial: +4.29 [+3.16, +5.50], Holm p = 0.0010, passed = True
- T2 excess minus noise: +3.82 [+2.56, +5.22], Holm p = 0.0010, passed = True
- minus noise, cira_paper | Null-Spatial: +3.82 [+2.56, +5.22]
- minus noise, cira_paper | Null-Uniform: +5.59 [+4.02, +7.17]
- minus noise, cira_release | Null-Spatial: +2.05 [+0.74, +3.42]
- minus noise, cira_release | Null-Uniform: +3.15 [+1.72, +4.65]
- cira_paper: excessAC Spatial +6.15 [+4.66, +7.76]; contrast real +40.32 [+32.14, +48.44], null_uniform +20.35 [+9.55, +32.32], null_spatial +36.95 [+28.58, +45.70]
- cira_release: excessAC Spatial +4.08 [+2.90, +5.33]; contrast real +47.96 [+37.20, +57.55], null_uniform +32.66 [+22.89, +42.11], null_spatial +46.53 [+36.91, +55.47]
- paper_minus_release, excess_spatial: +1.77 [+0.41, +3.13]
- paper_minus_release, excess_uniform: +2.44 [+0.88, +4.06]
- paper_minus_release, ASR_U: -0.45 [-1.93, +1.04]
- paper_minus_release, CSFR: +3.28 [+1.70, +4.85]
- pipeline_check: {"release_excess": 2.518628912071535, "old_value": 2.62, "U": 1342, "old_U": 1345, "passed": true}

## internvl

U = 1285, clean accuracy full 79.61%, pruned 77.94%

| condition | swaps | ASR_U | CSFR | excess Spatial | excess Uniform |
|---|---|---|---|---|---|
| cira_port | 28.5 | +8.95 [+7.47, +10.47] | +6.30 [+4.99, +7.63] | +1.51 [+0.39, +2.69] | +2.05 [+0.75, +3.38] |
| sigma32_s0 | 22.0 | +6.15 [+4.87, +7.52] | +5.14 [+4.00, +6.44] | +0.25 [-0.74, +1.28] | +0.33 [-0.72, +1.47] |
| sigma32_s1 | 22.4 | +6.54 [+5.23, +7.80] | +4.98 [+3.81, +6.18] | +0.34 [-0.62, +1.32] | +0.11 [-0.99, +1.23] |
| sigma32_s2 | 22.3 | +6.69 [+5.40, +8.04] | +4.59 [+3.53, +5.77] | +0.53 [-0.35, +1.43] | -0.40 [-1.42, +0.67] |
| sigma32 mean | | +6.46 [+5.26, +7.71] | +4.90 [+3.90, +5.91] | +0.37 [-0.41, +1.11] | +0.01 [-0.92, +1.02] |

- T1 excess over Null-Spatial: +1.51 [+0.39, +2.69], Holm p = 0.0040, passed = True
- T2 excess minus noise: +1.14 [-0.09, +2.47], Holm p = 0.0355, passed = False
- minus noise, cira_port | Null-Spatial: +1.14 [-0.09, +2.47]
- minus noise, cira_port | Null-Uniform: +2.04 [+0.53, +3.58]
- cira_port: excessAC Spatial +0.76 [-0.40, +1.97]; contrast real +29.66 [+18.03, +41.11], null_uniform +22.05 [+13.49, +30.90], null_spatial +24.65 [+15.45, +33.64]
- port_vs_published: {"CSFR": 6.303501945525292, "published_CSFR_K64": 8.6, "ASR_U": 8.949416342412452, "published_full_ASR": 11.68, "passed": true}
