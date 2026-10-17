# Test sonuçları v2 — açılış-1 (H19 + H20; kilit TEK SEFER açıldı)

*2026-10-12T23:36:10 · scripts/v2_test_ac.py ac · onay: Kullanıcı (Hilmi Can POLAT), 2026-10-12 ~23:00, Claude Code terminal: kararlar '1 bırak 2 evet 3 ayrı açılış 4 ayrı açılış 5 evet 6 hayır' + 'teyit biter bitmez aç' önerisine 'bekliyorum' · 20NG boş: birak (137 boş satır, test.parquet text sütunu (manifest normalizasyonu)) · kapısız kabul: evet · aktif veri k = 6 (banking77, clinc150, dbpedia14, emotion, ng20, ttc4900); dışlanan: yok · "anlamlı" = Holm p < 0.05 VE Δ ≥ 0.5 puan.*

- Protokol: 20NG/TTC4900: kapısız (i)–(iii) geçti, kullanıcı onayıyla SARI-eşdeğeri.

**Görülmemiş eşik / alt sınır bayrakları:**
- İNCELE: baseline_dbpedia14 test f1 ort 0.9738 > 0.973
- İNCELE: kmeans_dbpedia14 test f1 ort 0.9772 > 0.973
- İNCELE: typiclust_dbpedia14 test f1 ort 0.9767 > 0.973
- İNCELE (H19): emotion Δ +7.55 > +5.0
- İNCELE (H19): ttc4900 Δ +5.48 > +5.0
- ALT SINIR (H20b): ng20 Δ -15.35 < −15.0 → boru hattı teşhisi
- İNCELE (std oranı, engellemez): banking77 0.28 < 0.3

## Kol özetleri (test accuracy ort ± std, n = 20; DBpedia makro-F1 ayrıca)

| Kol | banking77 | clinc150 | dbpedia14 | emotion | ng20 | ttc4900 |
|---|---|---|---|---|---|---|
| baseline | 0.7872 ± 0.0159 (F1 0.7857) | 0.8906 ± 0.0053 (F1 0.8894) | 0.9739 ± 0.0037 (F1 0.9738) | 0.4894 ± 0.0576 (F1 0.4397) | 0.5507 ± 0.0160 (F1 0.5458) | 0.5531 ± 0.0435 (F1 0.5577) |
| kmeans | 0.8283 ± 0.0044 (F1 0.8273) | 0.9114 ± 0.0034 (F1 0.9108) | 0.9773 ± 0.0021 (F1 0.9772) | 0.5650 ± 0.0381 (F1 0.5229) | 0.5976 ± 0.0123 (F1 0.5931) | 0.6079 ± 0.0263 (F1 0.6142) |
| typiclust | 0.8287 ± 0.0058 (F1 0.8280) | 0.9085 ± 0.0052 (F1 0.9079) | 0.9767 ± 0.0018 (F1 0.9767) | 0.5498 ± 0.0253 (F1 0.5102) | 0.5940 ± 0.0131 (F1 0.5894) | 0.6182 ± 0.0212 (F1 0.6229) |
| kcenter | 0.7565 ± 0.0086 (F1 0.7507) | 0.8954 ± 0.0060 (F1 0.8946) | 0.9703 ± 0.0047 (F1 0.9701) | 0.3643 ± 0.0463 (F1 0.3192) | 0.3972 ± 0.0324 (F1 0.3893) | 0.5604 ± 0.0316 (F1 0.5694) |

## H19 Aile 1 — kmeans ↔ baseline (eşli t, Holm6) — KARAR: **DOĞRULANDI**

| Veri | kmeans | baseline | Δ puan [boot %95] | t p | Holm p | anlamlı | kazanç | std oranı | Δ F1 | σ_v | W p (duyarlılık) | val Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| banking77 | 0.8283 | 0.7872 | +4.12 [+3.41, +4.80] | 7.52e-10 | 3.01e-09 | POZİTİF | 20/20 | 0.28 | +4.16 | 1.59 | 8.83e-05 | +4.62 |
| clinc150 | 0.9114 | 0.8906 | +2.09 [+1.81, +2.38] | 2.12e-11 | 1.27e-10 | POZİTİF | 20/20 | 0.64 | +2.14 | 0.53 | 8.83e-05 | +2.17 |
| dbpedia14 | 0.9773 | 0.9739 | +0.33 [+0.17, +0.51] | 0.0015 | 0.0015 | hayır | 15/20 | 0.58 | +0.34 | 0.37 | 0.0018 | +0.24 |
| emotion | 0.5650 | 0.4894 | +7.55 [+4.70, +10.59] | 1.25e-04 | 3.74e-04 | POZİTİF | 17/20 | 0.66 | +8.31 | 5.76 | 4.63e-04 | +7.93 |
| ng20 | 0.5976 | 0.5507 | +4.68 [+3.96, +5.43] | 2.21e-10 | 1.10e-09 | POZİTİF | 20/20 | 0.77 | +4.73 | 1.60 | 1.91e-06 | +5.64 |
| ttc4900 | 0.6079 | 0.5531 | +5.48 [+3.27, +7.75] | 1.80e-04 | 3.74e-04 | POZİTİF | 18/20 | 0.61 | +5.65 | 4.35 | 5.16e-04 | +5.83 |

Birincil toplu: 120-çift Wilcoxon (d = fark/σ_v) P_top = 5.03e-20, HL = +2.108, d̄ = +2.152; Δ̄ = +4.04 puan; #pozitif 6 (eşik 4), #anlamlı-pozitif 5 (eşik 3), #anlamlı-negatif 0.
Duyarlılık: S1 (σ = eşli fark std) p = 4.79e-20, HL +1.856; S2 (ham puan) p = 9.93e-19; S3 (katmanlı işaret-çevirme, 100000) p = 1.00e-05; S4 (20NG maskeli (n=4863)) 20NG Δ +4.82, toplu p = 5.03e-20.

### Aile 1b — Brown–Forsythe (ikincil)

| Veri | p | Holm p | std oranı | Jaccard | varyansı azaltır |
|---|---|---|---|---|---|
| banking77 | 8.63e-06 | 5.18e-05 | 0.28 | 0.094 | EVET |
| clinc150 | 0.5434 | 1.0000 | 0.64 | 0.086 | hayır |
| dbpedia14 | 0.1174 | 0.3521 | 0.58 | 0.091 | hayır |
| emotion | 0.0853 | 0.3413 | 0.66 | 0.054 | hayır |
| ng20 | 0.6209 | 1.0000 | 0.77 | 0.057 | hayır |
| ttc4900 | 0.0156 | 0.0779 | 0.61 | 0.083 | hayır |

## H20a — typiclust ↔ kmeans (Aile 2, Holm12) — KARAR: **DENK**

| Veri | kol | ref | Δ puan [boot %95] | t p | Holm12 p | anlamlı | kazanç | Δ F1 | val Δ |
|---|---|---|---|---|---|---|---|---|---|
| banking77 | 0.8287 | 0.8283 | +0.04 [-0.20, +0.28] | 0.7501 | 1.0000 | hayır | 10/20 | +0.07 | -0.02 |
| clinc150 | 0.9085 | 0.9114 | -0.30 [-0.47, -0.14] | 0.0034 | 0.0302 | hayır | 5/20 | -0.29 | -0.31 |
| dbpedia14 | 0.9767 | 0.9773 | -0.05 [-0.14, +0.04] | 0.2802 | 0.9139 | hayır | 5/20 | -0.05 | +0.06 |
| emotion | 0.5498 | 0.5650 | -1.52 [-2.97, -0.15] | 0.0545 | 0.3267 | hayır | 9/20 | -1.26 | -1.68 |
| ng20 | 0.5940 | 0.5976 | -0.36 [-0.85, +0.14] | 0.1828 | 0.9139 | hayır | 7/20 | -0.37 | -0.59 |
| ttc4900 | 0.6182 | 0.6079 | +1.02 [-0.36, +2.48] | 0.1886 | 0.9139 | hayır | 14/20 | +0.87 | +0.66 |

Toplu 120-çift Wilcoxon p = 0.0189 (Holm2 0.0189), HL -0.238; ortalama -0.19 puan. TOST %90 GA [-0.52, +0.14] ⊂ ±1.0: True.

## H20b — kcenter ↔ baseline (Aile 2, Holm12) — KARAR: **DOĞRULANDI**

| Veri | kol | ref | Δ puan [boot %95] | t p | Holm12 p | anlamlı | kazanç | Δ F1 | val Δ |
|---|---|---|---|---|---|---|---|---|---|
| banking77 | 0.7565 | 0.7872 | -3.07 [-3.89, -2.26] | 7.33e-07 | 8.06e-06 | EVET | 1/20 | -3.50 | -3.17 |
| clinc150 | 0.8954 | 0.8906 | +0.48 [+0.11, +0.88] | 0.0296 | 0.2075 | hayır | 15/20 | +0.51 | +0.42 |
| dbpedia14 | 0.9703 | 0.9739 | -0.37 [-0.62, -0.10] | 0.0149 | 0.1194 | hayır | 6/20 | -0.37 | -0.17 |
| emotion | 0.3643 | 0.4894 | -12.51 [-15.88, -9.00] | 1.70e-06 | 1.70e-05 | EVET | 0/20 | -12.05 | -11.73 |
| ng20 | 0.3972 | 0.5507 | -15.35 [-16.96, -13.87] | 8.72e-14 | 1.05e-12 | EVET | 0/20 | -15.66 | -16.27 |
| ttc4900 | 0.5604 | 0.5531 | +0.72 [-1.28, +2.73] | 0.5009 | 1.0000 | hayır | 10/20 | +1.17 | -0.00 |

Toplu 120-çift Wilcoxon p = 1.56e-09 (Holm2 3.12e-09), HL -1.593; ortalama -5.02 puan. #negatif 4, #anlamlı-negatif 3.

### Aile 2b (ikincil, Holm12)

| Karşılaştırma | Δ puan | t p | Holm12 p |
|---|---|---|---|
| kmeans − kcenter · banking77 | +7.19 | 4.10e-18 | 4.93e-17 |
| kmeans − kcenter · clinc150 | +1.61 | 3.56e-09 | 2.85e-08 |
| kmeans − kcenter · dbpedia14 | +0.70 | 1.35e-05 | 5.40e-05 |
| kmeans − kcenter · emotion | +20.06 | 8.88e-14 | 8.88e-13 |
| kmeans − kcenter · ng20 | +20.03 | 8.98e-17 | 9.87e-16 |
| kmeans − kcenter · ttc4900 | +4.76 | 4.09e-05 | 1.23e-04 |
| typiclust − baseline · banking77 | +4.16 | 4.20e-09 | 2.94e-08 |
| typiclust − baseline · clinc150 | +1.79 | 1.59e-09 | 1.43e-08 |
| typiclust − baseline · dbpedia14 | +0.28 | 0.0031 | 0.0031 |
| typiclust − baseline · emotion | +6.03 | 1.95e-04 | 3.91e-04 |
| typiclust − baseline · ng20 | +4.32 | 5.29e-09 | 3.18e-08 |
| typiclust − baseline · ttc4900 | +6.50 | 5.29e-06 | 2.65e-05 |

M̄ = +9.06; toplu p = 7.33e-21 → "kmeans k-center'ı geçer": True.

## Rakip replikasyonu — Aşama T (dahil edilen verileri değiştirmez)

| Veri | metrik | baseline test | aralık | durum |
|---|---|---|---|---|
| banking77 | acc | 0.7872 | [0.758, 0.863] | içinde (FastFit T1 SetFit-S 5/10-shot (köşeli; en iyi SARI-köşeli)) |
| clinc150 | acc | 0.8906 | [0.87, 0.929] | içinde (FastFit T1 SetFit-S 5/10-shot (köşeli)) |
| dbpedia14 | f1 | 0.9738 | [0.909, 0.969] | rakip test çıpası dışında (HAST T3 makro-F1 (zayıf çıpa)) |
| emotion | acc | 0.4894 | [0.463, 0.513] | içinde (Tunstall 2022 T2 48.8 ± 4.5) |
| ng20 | — | — | — | kapı uygulanamaz (çıpasız); kapısız kabul: evet |
| ttc4900 | — | — | — | kapı uygulanamaz (çıpasız); kapısız kabul: evet |
