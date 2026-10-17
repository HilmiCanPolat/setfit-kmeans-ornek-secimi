# Test leaderboard'u (K5 — test kilidi bir kez açıldı)

*Kaynak: `sonuclar/test-sonuclari.json` (2026-10-05T09:48:27, `scripts/k5_test_ac.py ac`). Üreten: `scripts/leaderboard_test.py`. Val sütunu aynı koşumların `val_accuracy` ortalamasıdır (`sonuclar/analiz_cache/k5_betimsel_cikti.json`). Sıralama test ortalamasına göre; **sıralama bir seçim değildir**: kazanan (kmeans) test açılmadan, yalnız val ile donduruldu. Δ, p ve Holm ön-kayıtlı ailelerden (Aile 1 kmeans↔R20 Holm4, Aile 2 vekil8↔R20 Holm4, Aile 3 ablasyon ↔ K0 Holm6). "anlamlı" = Holm-düzeltilmiş eşli t p < 0.05 VE Δ ≥ 0.5 puan. Son iki sütun test sonrası betimseldir.*

## SST-2

| # | Kol | n | test acc ort ± std | min | val ort (aynı koşumlar) | test macro-F1 | Δ test (puan) [boot %95] | kıyas | eşli t p (Holm) | anlamlı | std oranı | test < 0.70 (betimsel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | vekil8 (H02/H16; oracle-etiketli havuz bilgisi) | 20 | 89.67 ± 1.35 | 86.66 | 89.29 | 89.64 | +0.80 [-0.29, +1.89] | R20 (Aile 2) | 0.176 (0.529) | hayır | 0.77 | 0/20 |
| 2 | R20 = rakip SetFit rastgele (baseline s0–9 ∪ K0 s10–19) | 20 | 88.86 ± 1.76 | 85.50 | 88.58 | 88.83 | — | (referans) | — | — | — | 0/20 |
| 3 | kmeans (kazanan; H03/H03b) | 20 | 88.11 ± 1.33 | 85.72 | 88.66 | 88.09 | -0.75 [-1.62, +0.15] | R20 (Aile 1) | 0.117 (0.351) | hayır | 0.76 | 0/20 |

## CR

| # | Kol | n | test acc ort ± std | min | val ort (aynı koşumlar) | test macro-F1 | Δ test (puan) [boot %95] | kıyas | eşli t p (Holm) | anlamlı | std oranı | test < 0.70 (betimsel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | kmeans (kazanan; H03/H03b) | 20 | 90.81 ± 1.25 | 88.56 | 90.36 | 90.20 | +1.04 [-0.16, +2.54] | R20 (Aile 1) | 0.158 (0.351) | hayır | 0.44 | 0/20 |
| 2 | vekil8 (H02/H16; oracle-etiketli havuz bilgisi) | 20 | 90.59 ± 1.59 | 88.03 | 90.49 | 89.75 | +0.81 [-0.36, +2.19] | R20 (Aile 2) | 0.238 (0.529) | hayır | 0.56 | 0/20 |
| 3 | tipik8 (yalnız merkezlik; H10) | 10 | 89.89 ± 1.27 | 88.03 | 89.47 | 89.41 | -0.16 [-1.44, +1.06] | K0 (Aile 3) | 0.819 (1) | hayır | 0.82 | 0/10 |
| 4 | R20 = rakip SetFit rastgele (baseline s0–9 ∪ K0 s10–19) | 20 | 89.77 ± 2.82 | 79.26 | 89.01 | 89.06 | — | (referans) | — | — | — | 0/20 |
| 5 | kmeansrast (yalnız kapsama; H04) | 10 | 89.39 ± 1.22 | 87.77 | 88.20 | 88.61 | -0.66 [-2.02, +0.69] | K0 (Aile 3) | 0.389 (1) | hayır | 0.79 | 0/10 |

Literatür çıpası (rakip, N=8): R20 test 89.77 ± 2.82 ↔ 88.5 ± 1.9 (Tunstall 2022 T2 (10 bölme); Pauli 2023 T2: 89.6 ± 1.5); fark +1.27 → tolerans içinde: EVET.
CR betimsel (Holm dışı): kmeans N=8 test 90.81 ↔ SetFit N=64 90.4 ± 0.6 (Tunstall 2022 T2 SetFit_MPNet CR N=64). R20'nin de literatür N=8 değerinin +1.27 üstünde okunduğuna dikkat (seviye kayması); kazanç olarak kmeans−R20 = +1.04 (n.s.) < N=64−N=8 = +1.9 (Tunstall 2022 T2). "8 = 64" iddiası kurulmaz (`karar.md` §5).

## TREC

| # | Kol | n | test acc ort ± std | min | val ort (aynı koşumlar) | test macro-F1 | Δ test (puan) [boot %95] | kıyas | eşli t p (Holm) | anlamlı | std oranı | test < 0.70 (betimsel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | kmeans (kazanan; H03/H03b) | 20 | 84.51 ± 2.33 | 80.00 | 81.20 | 79.47 | +3.51 [-0.46, +7.96] | R20 (Aile 1) | 0.134 (0.351) | hayır | 0.25 | 0/20 |
| 2 | R20 = rakip SetFit rastgele (baseline s0–9 ∪ K0 s10–19) | 20 | 81.00 ± 9.17 | 58.40 | 78.38 | 77.01 | — | (referans) | — | — | — | 3/20 |
| 3 | vekil8 (H02/H16; oracle-etiketli havuz bilgisi) | 20 | 80.17 ± 7.69 | 63.80 | 78.60 | 75.34 | -0.83 [-6.45, +5.08] | R20 (Aile 2) | 0.788 (0.788) | hayır | 0.84 | 3/20 |
| 4 | tipik8 (yalnız merkezlik; H10) | 10 | 78.36 ± 4.50 | 71.20 | 70.90 | 76.07 | -2.06 [-8.96, +5.44] | K0 (Aile 3) | 0.613 (1) | hayır | 0.39 | 0/10 |
| 5 | kmeansrast (yalnız kapsama; H04) | 10 | 77.52 ± 7.93 | 65.20 | 78.58 | 73.42 | -2.90 [-9.58, +3.78] | K0 (Aile 3) | 0.444 (1) | hayır | 0.70 | 2/10 |

## AG News

| # | Kol | n | test acc ort ± std | min | val ort (aynı koşumlar) | test macro-F1 | Δ test (puan) [boot %95] | kıyas | eşli t p (Holm) | anlamlı | std oranı | test < 0.70 (betimsel) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | kmeans (kazanan; H03/H03b) | 20 | 85.92 ± 0.90 | 83.91 | 85.97 | 85.86 | +3.02 [+2.16, +3.99] | R20 (Aile 1) | 4.72e-06 (1.89e-05) | **EVET** | 0.42 | 0/20 |
| 2 | vekil8 (H02/H16; oracle-etiketli havuz bilgisi) | 20 | 84.56 ± 1.58 | 80.89 | 84.51 | 84.45 | +1.66 [+0.52, +2.82] | R20 (Aile 2) | 0.0131 (0.0525) | hayır | 0.75 | 0/20 |
| 3 | tipik8 (yalnız merkezlik; H10) | 10 | 84.32 ± 0.76 | 83.34 | 84.54 | 84.14 | +1.88 [+0.32, +3.57] | K0 (Aile 3) | 0.0631 (0.379) | hayır | 0.29 | 0/10 |
| 4 | kmeansrast (yalnız kapsama; H04) | 10 | 83.84 ± 1.46 | 81.42 | 84.08 | 83.69 | +1.41 [+0.25, +2.78] | K0 (Aile 3) | 0.0685 (0.379) | hayır | 0.56 | 0/10 |
| 5 | R20 = rakip SetFit rastgele (baseline s0–9 ∪ K0 s10–19) | 20 | 82.90 ± 2.12 | 77.08 | 82.90 | 82.69 | — | (referans) | — | — | — | 0/20 |

Literatür çıpası (rakip, N=8): R20 test 82.90 ± 2.12 ↔ 82.9 ± 2.8 (Tunstall 2022 T2 (10 bölme); Pauli 2023 T2: 82.8 ± 2.4); fark -0.00 → tolerans içinde: EVET.

## Özet satırları

- Aile 1 Δ̄ (4 veri) = +1.70 puan; toplu 80-çift z-Wilcoxon p = 0.0059 (kazanç 47/80). Val'de: Δ̄ +1.83, p = 4.1e−6.
- Ön-kayıtlı etkileşim I_TREC (s10–19, n=10) = +9.72 [+2.78, +17.72], t p = 0.040, W p = 0.027 (val +9.91, p 1.1e−4).
- A+ determinizm teyidi GEÇTİ (8/8 hash aynı; `k5-hash-teyit.md`).
