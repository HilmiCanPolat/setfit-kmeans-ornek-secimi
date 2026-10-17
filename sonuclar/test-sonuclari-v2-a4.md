# Test sonuçları v2 — açılış-4 (H24, 7B ICL; Holm ailesi 5; kilit TEK SEFER açıldı)

*2026-10-17T10:26:54 · scripts/v2_test_ac_h24.py ac --ac · onay: kullanıcı 2026-10-17 00:03 koşullu onay ('kapılar temizse açılış-4'ü onaylıyorum') + 'A' (teyit tekrarı); kapılar temiz · betik sha256 be36d634cb06fb92… · icl_analiz sha 165ff11b9a505555… · kart sha 9d7059923ce0… · test yolu B (açılış-4, tek sefer) · k = 3 (emotion, ttc4900, dbpedia14) · puan = 100 × doğruluk (geçersiz = yanlış) · test indeksleri: emotion 2000 (494b1510…); ttc4900 908 (76f438cb…); dbpedia14 1000 (578bdce8…).*

(0e) test hash (beyan, engelleyici değil): icl_kmeans_emotion_s3: False; icl_baseline_ttc4900_s7: False.

Val ↔ test (S4; aynı hesap val'de): GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR) · P_top 0.6037, HL +0.151; Δ_v val emotion +0.16, ttc4900 -1.13, dbpedia14 +0.68.

## Kapılar

| Veri | sıfır-atış | baseline ort (n) | (0a) | geçersiz ort | (0b) | kernel kapı | (0d) b/k/t/c/sıfır | durum |
|---|---|---|---|---|---|---|---|---|
| emotion | 0.5180 | 0.5540 (10) | True | 0.0266 | True | True | 10/10/10/10/1 | k içinde |
| ttc4900 | 0.6694 | 0.7744 (10) | True | 0.0143 | True | True | 10/10/10/10/1 | k içinde |
| dbpedia14 | 0.9500 | 0.9662 (10) | True | 0.0030 | True | True | 10/10/10/10/1 | k içinde |

(0d) eksik hücre-seed toplamı: **0** · k = 3 (emotion, ttc4900, dbpedia14)

(0c) tek değişken: emotion: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0']; ttc4900: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0']; dbpedia14: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0'].

(0e) A+ determinizm: icl_kmeans_emotion_s3: **GEÇTİ** (val uyuşma 1.0000, n 1000; teyitk GEÇTİ); icl_baseline_ttc4900_s7: **GEÇTİ** (val uyuşma 1.0000, n 363; teyitk GEÇTİ).

## H24a (Aile 5, birincil; split test): **AKTARILIR**

k = 3 (emotion, ttc4900, dbpedia14); P_top = 0.0399 (n = 30), HL = +0.428, d̄ = +0.419; TOST δ_s %90 GA [-0.06, +0.69] ⊂ ±1.0? True; #{Δ_v > 0} = 2/3 (eşik 2); anlamlı (Holm-k p < 0.05 VE |Δ| ≥ 0.5) 1.

| Veri | kmeans | baseline | Δ_v puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | 55.97 | 55.52 | +0.45 [-0.16, +1.16] | 0.2395 | 0.4789 | hayır | 6/10 | 0.87 | +0.518 | 1.10 | 1.0000 |
| ttc4900 | 74.09 | 74.20 | -0.11 [-1.49, +1.26] | 0.8842 | 0.8842 | hayır | 5/10 | 1.80 | -0.061 | 0.83 | 1.0000 |
| dbpedia14 | 96.88 | 96.27 | +0.61 [+0.27, +0.94] | 0.0090 | 0.0271 | EVET | 8/10 | 0.76 | +0.799 | 0.85 | 1.0000 |

Aile 5-var (Brown–Forsythe, Holm-k; 'ICL'de de varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1): emotion: gösterilemedi; ttc4900: gösterilemedi; dbpedia14: gösterilemedi.

Duyarlılık (karar vermez): S1 geçerli-yalnız doğruluk → AKTARILIR (P 4.60e-04); S2 σ = eşli fark std → P 0.0290, HL +0.443; S3 ilk-token etiket-kısıtlı [KEŞİF] → AKTARILIR (P 0.0012); S4 val → GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR) (P 0.6037, HL +0.151; Δ_v emotion +0.16, ttc4900 -1.13, dbpedia14 +0.68). **Duyarlı:** S4.

## H24b (Aile 5b, ikincil): Y = **DENK [doğrulayıcı-ikincil, düşük güç: n = 10]** · K = **NÖTR [doğrulayıcı-ikincil, düşük güç: n = 10]**

k = 3 (emotion, ttc4900, dbpedia14); Ȳ = +0.05, P^Y Holm2 0.4518 (HL +0.197), TOST ȳ_s [-0.29, +0.39] ⊂ ±1.0? True; K̄ = -0.82, P^K Holm2 0.4518 (HL -0.350); #{K_v < 0} 2 (eşik 2), anlamlı-negatif 0 (eşik 2).

| Veri | Y_v typ − km [GA] | Holm-2k p | anl. | K_v kc − bs [GA] | Holm-2k p | anl. | std oranı kc/bs |
|---|---|---|---|---|---|---|---|
| emotion | -0.69 [-1.53, +0.07] | 0.5896 | - | -0.12 [-1.10, +0.83] | 0.9135 | - | 1.31 |
| ttc4900 | +0.45 [-0.12, +1.02] | 0.5896 | - | -2.50 [-3.94, -0.98] | 0.0727 | - | 0.83 |
| dbpedia14 | +0.38 [+0.10, +0.65] | 0.1621 | - | +0.17 [-0.25, +0.57] | 0.9135 | - | 0.49 |

## H24c (Aile 5c, ikincil; ICL − SetFit aynı satırlar, Holm-6)

| Veri | m | ICL | SetFit | E puan [GA] | t p | Holm p | hüküm |
|---|---|---|---|---|---|---|---|
| emotion | baseline | 55.52 | 49.35 | +6.17 [+2.77, +9.91] | 0.0114 | 0.0228 | **ICL ÜSTÜN** |
| emotion | kmeans | 55.97 | 58.16 | -2.19 [-4.25, -0.25] | 0.0749 | 0.0749 | **FARK GÖSTERİLEMEDİ** |
| ttc4900 | baseline | 74.20 | 54.23 | +19.97 [+17.00, +23.27] | 9.05e-07 | 4.52e-06 | **ICL ÜSTÜN** |
| ttc4900 | kmeans | 74.09 | 60.56 | +13.52 [+11.82, +15.25] | 1.35e-07 | 8.13e-07 | **ICL ÜSTÜN** |
| dbpedia14 | baseline | 96.27 | 97.92 | -1.65 [-2.19, -1.13] | 2.67e-04 | 0.0011 | **SetFit ÜSTÜN** |
| dbpedia14 | kmeans | 96.88 | 98.25 | -1.37 [-1.80, -0.92] | 2.75e-04 | 0.0011 | **SetFit ÜSTÜN** |

Etkileşim I_v = Δ_SetFit − Δ_ICL (betimsel, karar değil): emotion +8.35 (Δ_SF +8.80, Δ_ICL +0.45, 9/10); ttc4900 +6.44 (Δ_SF +6.33, Δ_ICL -0.11, 9/10); dbpedia14 -0.28 (Δ_SF +0.33, Δ_ICL +0.61, 3/10); toplu Wilcoxon p 8.72e-04 (n 30).

En iyi seçim yöntemi (betimsel): emotion: ICL kmeans 55.97 ↔ SetFit kmeans 58.16 (fark -2.19); ttc4900: ICL typiclust 74.54 ↔ SetFit typiclust 61.71 (fark +12.83); dbpedia14: ICL typiclust 97.26 ↔ SetFit kmeans 98.25 (fark -0.99).

Maliyet (betimsel; donanımlar farklı): emotion: ICL 153.3 ms/sorgu, 472 T4-s/koşum, önek 1355 tok ↔ SetFit eğitim 91 s + 3.74 ms/sorgu (cuda:0 / NVIDIA GeForce GTX 1650); ms oranı 41×, param oranı 70×; ttc4900: ICL 1681.8 ms/sorgu, 2203 T4-s/koşum, önek 7715 tok ↔ SetFit eğitim 653 s + 40.95 ms/sorgu (cuda:0 / NVIDIA GeForce GTX 1650); ms oranı 41×, param oranı 70×; dbpedia14: ICL 1053.8 ms/sorgu, 1634 T4-s/koşum, önek 9116 tok ↔ SetFit eğitim 532 s + 12.24 ms/sorgu (cuda:0 / NVIDIA GeForce GTX 1650); ms oranı 86×, param oranı 70×.

## İkincil (betimsel)

| Veri | kol | doğruluk ort ± std | min | makro-F1 | geçersiz ort (maks) | etiket yanlılığı | geçerli-yalnız | ilk-token |
|---|---|---|---|---|---|---|---|---|
| emotion | baseline | 55.52 ± 0.87 | 54.05 | 0.5015 | 0.0326 (0.046) | +0.021 | 57.39 | 57.06 |
| emotion | kmeans | 55.96 ± 0.96 | 54.30 | 0.5168 | 0.0512 (0.060) | -0.002 | 58.99 | 58.26 |
| emotion | typiclust | 55.27 ± 1.39 | 53.50 | 0.5115 | 0.0485 (0.061) | -0.012 | 58.09 | 57.45 |
| emotion | kcenter | 55.39 ± 1.14 | 53.75 | 0.4943 | 0.0319 (0.043) | +0.066 | 57.21 | 56.95 |
| emotion | sıfır-atış | 53.60 | - | 0.5071 | 0.0315 | +0.035 | - | - |
| ttc4900 | baseline | 74.20 ± 1.80 | 70.15 | 0.7412 | 0.0164 (0.024) | +0.065 | 75.43 | 74.97 |
| ttc4900 | kmeans | 74.09 ± 1.49 | 71.81 | 0.7435 | 0.0217 (0.026) | +0.063 | 75.73 | 75.20 |
| ttc4900 | typiclust | 74.54 ± 1.52 | 72.80 | 0.7460 | 0.0193 (0.026) | +0.067 | 76.00 | 75.31 |
| ttc4900 | kcenter | 71.70 ± 1.50 | 69.16 | 0.7099 | 0.0213 (0.030) | +0.088 | 73.25 | 72.49 |
| ttc4900 | sıfır-atış | 66.30 | - | 0.6453 | 0.0110 | +0.093 | - | - |
| dbpedia14 | baseline | 96.27 ± 0.76 | 94.60 | 0.9653 | 0.0027 (0.006) | +0.017 | 96.53 | 96.36 |
| dbpedia14 | kmeans | 96.88 ± 0.65 | 96.00 | 0.9710 | 0.0026 (0.005) | +0.012 | 97.13 | 97.00 |
| dbpedia14 | typiclust | 97.26 ± 0.66 | 96.00 | 0.9745 | 0.0029 (0.007) | +0.006 | 97.54 | 97.42 |
| dbpedia14 | kcenter | 96.44 ± 0.37 | 95.70 | 0.9673 | 0.0039 (0.009) | +0.015 | 96.82 | 96.62 |
| dbpedia14 | sıfır-atış | 94.80 | - | 0.9507 | 0.0020 | +0.012 | - | - |

Emotion sınıf doğrulukları (love = 2, surprise = 5): baseline love 0.495 / surprise 0.489; kmeans love 0.553 / surprise 0.542; typiclust love 0.559 / surprise 0.529; kcenter love 0.445 / surprise 0.459.
