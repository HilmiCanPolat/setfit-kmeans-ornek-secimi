# Test sonuçları (K5 — test kilidi TEK SEFER açıldı)

*2026-10-05T09:48:27 · scripts/k5_test_ac.py ac · onay: Kullanici onayi 2026-10-05 ~07:05 sohbet: test yontemi A+, oncelik 1+2 kollari; tutarliysa cikis A · metrik: test_accuracy (+ test_macro_f1) · "anlamlı" = Holm-düzeltilmiş eşli t p < 0.05 ve Δ ≥ 0.5 puan (D2).*

## Kol özetleri (test accuracy, ort ± std, n)

| Kol | sst2 | cr | trec | agnews |
|---|---|---|---|---|
| kmeans | 0.8811 ± 0.0133 (n=20) | 0.9081 ± 0.0125 (n=20) | 0.8451 ± 0.0233 (n=20) | 0.8592 ± 0.0090 (n=20) |
| R20 | 0.8886 ± 0.0176 (n=20) | 0.8977 ± 0.0282 (n=20) | 0.8100 ± 0.0917 (n=20) | 0.8290 ± 0.0212 (n=20) |
| vekil8 | 0.8967 ± 0.0135 (n=20) | 0.9059 ± 0.0159 (n=20) | 0.8017 ± 0.0769 (n=20) | 0.8456 ± 0.0158 (n=20) |
| kmeansrast | — | 0.8939 ± 0.0122 (n=10) | 0.7752 ± 0.0793 (n=10) | 0.8384 ± 0.0146 (n=10) |
| tipik8 | — | 0.8989 ± 0.0127 (n=10) | 0.7836 ± 0.0450 (n=10) | 0.8432 ± 0.0076 (n=10) |

## Aile 1 (birincil) — kmeans ↔ R20, n=20 seed-eşli, eşli t + Wilcoxon, Holm4; toplu 80-çift z-Wilcoxon

| Karşılaştırma | n | kol ort | ref ort | Δ puan [boot %95] | t p | t p Holm | W p | W p Holm | kazanç | std oranı | Δ F1 | anlamlı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kmeans↔R20|sst2 | 20 | 0.8811 | 0.8886 | -0.75 [-1.62, +0.15] | 0.1171 | 0.3514 | 0.1506 | 0.4517 | 6/20 | 0.76 | -0.75 | hayır |
| kmeans↔R20|cr | 20 | 0.9081 | 0.8977 | +1.04 [-0.16, +2.54] | 0.1583 | 0.3514 | 0.2117 | 0.4517 | 12/20 | 0.44 | +1.13 | hayır |
| kmeans↔R20|trec | 20 | 0.8451 | 0.8100 | +3.51 [-0.46, +7.96] | 0.1338 | 0.3514 | 0.3702 | 0.4517 | 10/20 | 0.25 | +2.45 | hayır |
| kmeans↔R20|agnews | 20 | 0.8592 | 0.8290 | +3.02 [+2.16, +3.99] | 4.72e-06 | 1.89e-05 | 1.03e-04 | 4.13e-04 | 19/20 | 0.42 | +3.17 | EVET |

Δ̄ = +1.70 puan.
Toplu 80-çift z-Wilcoxon p = 0.0059 (kazanç 47/80).
Yarılar (Δ puan): kmeans↔R20|sst2: s0–9 vs R20 -0.62, s10–19 vs K0 -0.88; kmeans↔R20|cr: s0–9 vs R20 +1.84, s10–19 vs K0 +0.24; kmeans↔R20|trec: s0–9 vs R20 +2.26, s10–19 vs K0 +4.76; kmeans↔R20|agnews: s0–9 vs R20 +2.35, s10–19 vs K0 +3.69

## Aile 2 (ikincil) — vekil8 ↔ R20, n=20 seed-eşli, Holm4

| Karşılaştırma | n | kol ort | ref ort | Δ puan [boot %95] | t p | t p Holm | W p | W p Holm | kazanç | std oranı | Δ F1 | anlamlı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vekil8↔R20|sst2 | 20 | 0.8967 | 0.8886 | +0.80 [-0.29, +1.89] | 0.1764 | 0.5291 | 0.1730 | 0.5189 | 13/20 | 0.77 | +0.81 | hayır |
| vekil8↔R20|cr | 20 | 0.9059 | 0.8977 | +0.81 [-0.36, +2.19] | 0.2376 | 0.5291 | 0.3410 | 0.6820 | 12/20 | 0.56 | +0.68 | hayır |
| vekil8↔R20|trec | 20 | 0.8017 | 0.8100 | -0.83 [-6.45, +5.08] | 0.7877 | 0.7877 | 0.4221 | 0.6820 | 7/20 | 0.84 | -1.67 | hayır |
| vekil8↔R20|agnews | 20 | 0.8456 | 0.8290 | +1.66 [+0.52, +2.82] | 0.0131 | 0.0525 | 0.0107 | 0.0428 | 15/20 | 0.75 | +1.75 | hayır |

Δ̄ = +0.61 puan.
Yarılar (Δ puan): vekil8↔R20|sst2: s0–9 vs R20 +0.54, s10–19 vs K0 +1.07; vekil8↔R20|cr: s0–9 vs R20 +1.57, s10–19 vs K0 +0.05; vekil8↔R20|trec: s0–9 vs R20 -0.68, s10–19 vs K0 -0.98; vekil8↔R20|agnews: s0–9 vs R20 +1.13, s10–19 vs K0 +2.20

## Aile 3 (ablasyon) — kmeansrast, tipik8 ↔ K0 (s10–19) {CR, TREC, AG}, Holm6

| Karşılaştırma | n | kol ort | ref ort | Δ puan [boot %95] | t p | t p Holm | W p | W p Holm | kazanç | std oranı | Δ F1 | anlamlı |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| kmeansrast↔K0|cr | 10 | 0.8939 | 0.9005 | -0.66 [-2.02, +0.69] | 0.3890 | 1.0000 | 0.4180 | 1.0000 | 3/10 | 0.79 | -0.76 | hayır |
| kmeansrast↔K0|trec | 10 | 0.7752 | 0.8042 | -2.90 [-9.58, +3.78] | 0.4444 | 1.0000 | 0.4453 | 1.0000 | 4/10 | 0.70 | -2.89 | hayır |
| kmeansrast↔K0|agnews | 10 | 0.8384 | 0.8243 | +1.41 [+0.25, +2.78] | 0.0685 | 0.3787 | 0.0645 | 0.3867 | 7/10 | 0.56 | +1.47 | hayır |
| tipik8↔K0|cr | 10 | 0.8989 | 0.9005 | -0.16 [-1.44, +1.06] | 0.8188 | 1.0000 | 0.9023 | 1.0000 | 6/10 | 0.82 | +0.03 | hayır |
| tipik8↔K0|trec | 10 | 0.7836 | 0.8042 | -2.06 [-8.96, +5.44] | 0.6132 | 1.0000 | 0.6953 | 1.0000 | 3/10 | 0.39 | -0.24 | hayır |
| tipik8↔K0|agnews | 10 | 0.8432 | 0.8243 | +1.88 [+0.32, +3.57] | 0.0631 | 0.3787 | 0.1309 | 0.6543 | 6/10 | 0.29 | +1.93 | hayır |

Δ̄ = -0.42 puan.

## Ön-kayıtlı tek test — 2×2 etkileşim I_TREC (Holm dışı)

I = (kmeans − tipik8) − (kmeansrast − K0), s10–19, n=10: **+9.72** puan [+2.78, +17.72], eşli t: (kmeans−tipik8) vs (kmeansrast−K0) p = 0.0401, Wilcoxon p = 0.0273. G (kmeans−K0) +4.76, R (kmeansrast−K0) -2.90, T (tipik8−kmeans) -6.82. Val: H10 kartı (val: I_TREC +9.91, p 1.1e−4).

## Literatür çıpası — R20 (rakip, rastgele seçim) test değeri

| Veri | R20 test (n=20) | Literatür (N=8) | Fark | ±1 std toleransı içinde mi | Kaynak |
|---|---|---|---|---|---|
| cr | 89.77 ± 2.82 | 88.5 ± 1.9 | +1.27 | EVET | Tunstall 2022 T2 (10 bölme); Pauli 2023 T2: 89.6 ± 1.5 |
| agnews | 82.90 ± 2.12 | 82.9 ± 2.8 | -0.00 | EVET | Tunstall 2022 T2 (10 bölme); Pauli 2023 T2: 82.8 ± 2.4 |

CR "8 = 64" (betimsel, Holm dışı): kmeans CR test ort 90.81 ↔ 90.4 ± 0.6 (Tunstall 2022 T2 SetFit_MPNet CR N=64 (k5-hazirlik §4; Holm dışı, betimsel)).
