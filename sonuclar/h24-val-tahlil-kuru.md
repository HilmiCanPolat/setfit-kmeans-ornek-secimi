# H24 VAL tahlili — ÖN-ÇALIŞTIRMA (kuru; karar değil)

*2026-10-17T00:12:50 · scripts/icl_analiz.py --kuru · betik sha256 165ff11b9a505555… · kart H24.md sha = 9d7059923ce0… · test_* anahtarı 0 · test dosyası okunmadı · dışlanan adlar: _teyit, _teyitasil, teyitk, duman_ (6 dizin) · teyit üçlüsü yalnız (0e).*

**(0d) EKSİK (29):** icl_kmeans_ttc4900 s5, icl_kmeans_ttc4900 s6, icl_kmeans_ttc4900 s7, icl_kmeans_ttc4900 s8, icl_kmeans_ttc4900 s9, icl_typiclust_ttc4900 s0, icl_typiclust_ttc4900 s1, icl_typiclust_ttc4900 s2, icl_typiclust_ttc4900 s3, icl_typiclust_ttc4900 s4, icl_typiclust_ttc4900 s5, icl_typiclust_ttc4900 s6, icl_typiclust_ttc4900 s7, icl_typiclust_ttc4900 s8, icl_typiclust_ttc4900 s9, icl_kcenter_ttc4900 s0, icl_kcenter_ttc4900 s1, icl_kcenter_ttc4900 s2, icl_kcenter_ttc4900 s3, icl_kcenter_ttc4900 s4, icl_kcenter_ttc4900 s5, icl_kcenter_ttc4900 s6, icl_kcenter_ttc4900 s7, icl_kcenter_ttc4900 s8, icl_kcenter_ttc4900 s9, icl_kcenter_dbpedia14 s6, icl_kcenter_dbpedia14 s7, icl_kcenter_dbpedia14 s8, icl_kcenter_dbpedia14 s9

**Karar satırı:** ÖN-ÇALIŞTIRMA, KARAR DEĞİL. (0e) TAMAM DEĞİL; tam = False.

## Kapılar

| Veri | sıfır-atış | baseline ort (n) | (0a) | geçersiz ort | (0b) | kernel kapı | (0d) b/k/t/c/sıfır | durum |
|---|---|---|---|---|---|---|---|---|
| emotion | 0.5180 | 0.5540 (10) | True | 0.0266 | True | True | 10/10/10/10/1 | k içinde |
| ttc4900 | 0.6694 | 0.7744 (10) | True | 0.0143 | True | True | 10/5/0/0/1 | DÜŞTÜ/BEKLİYOR: (0d) EKSİK (kmeans/baseline n < 10) |
| dbpedia14 | 0.9500 | 0.9662 (10) | True | 0.0030 | True | True | 10/10/10/6/1 | k içinde |

(0d) eksik hücre-seed toplamı: **29** · k = 2 (emotion, dbpedia14)

(0c) tek değişken: emotion: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0']; ttc4900: koşum 15, havuz_idx sha 15/15, dosya sha 15/15, kaynak 15/15, yerel_ok 15/15, val_idx 15/15, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0']; dbpedia14: koşum 36, havuz_idx sha 36/36, dosya sha 36/36, kaynak 36/36, yerel_ok 36/36, val_idx 36/36, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0'].

(0e) A+ determinizm: icl_kmeans_emotion_s3: **EKSİK** (teyitasil None, teyit None, teyitk None); icl_baseline_ttc4900_s7: **EKSİK** (teyitasil None, teyit None, teyitk None).

## H24a (Aile 5, birincil; split val): **[ÖN-ÇALIŞTIRMA, KARAR DEĞİL] GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR)**

k = 2 (emotion, dbpedia14); P_top = 0.1212 (n = 20), HL = +0.441, d̄ = +0.484; TOST δ_s %90 GA [-0.06, +0.90] ⊂ ±1.0? True; #{Δ_v > 0} = 2/2 (eşik 2); anlamlı (Holm-k p < 0.05 VE |Δ| ≥ 0.5) 0.

| Veri | kmeans | baseline | Δ_v puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | 55.56 | 55.40 | +0.16 [-0.65, +1.07] | 0.7417 | 0.7417 | hayır | 6/10 | 1.55 | +0.103 | 0.76 | 0.9285 |
| dbpedia14 | 97.30 | 96.62 | +0.68 [+0.18, +1.18] | 0.0322 | 0.0644 | hayır | 6/10 | 0.79 | +0.865 | 0.84 | 0.9285 |

Aile 5-var (Brown–Forsythe, Holm-k; 'ICL'de de varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1): emotion: gösterilemedi; dbpedia14: gösterilemedi.

Duyarlılık (karar vermez): S1 geçerli-yalnız doğruluk → AKTARILIR (P 0.0042); S2 σ = eşli fark std → P 0.1212, HL +0.420; S3 ilk-token etiket-kısıtlı [KEŞİF] → AKTARILIR (P 0.0138); S4 yalnız test modunda (açılış-4). **Duyarlı:** S1, S3.

## H24b (Aile 5b, ikincil): Y = **[ÖN-ÇALIŞTIRMA, KARAR DEĞİL] DENK [BETİMSEL: k = 1 < 2]** · K = **[ÖN-ÇALIŞTIRMA, KARAR DEĞİL] KARMA [BETİMSEL: k = 1 < 2]**

k = 1 (emotion); Ȳ = -0.31, P^Y Holm2 0.5566 (HL -0.211), TOST ȳ_s [-0.97, +0.35] ⊂ ±1.0? True; K̄ = -1.24, P^K Holm2 0.1797 (HL -0.772); #{K_v < 0} 1 (eşik 1), anlamlı-negatif 0 (eşik 1).

| Veri | Y_v typ − km [GA] | Holm-2k p | anl. | K_v kc − bs [GA] | Holm-2k p | anl. | std oranı kc/bs |
|---|---|---|---|---|---|---|---|
| emotion | -0.31 [-0.98, +0.34] | 0.4105 | - | -1.24 [-2.40, -0.14] | 0.1472 | - | 0.81 |

## H24c (Aile 5c, ikincil; ICL − SetFit aynı satırlar, Holm-5)

| Veri | m | ICL | SetFit | E puan [GA] | t p | Holm p | hüküm |
|---|---|---|---|---|---|---|---|
| emotion | baseline | 55.40 | 48.86 | +6.54 [+2.90, +10.74] | 0.0133 | 0.0400 | **ICL ÜSTÜN** |
| emotion | kmeans | 55.56 | 57.80 | -2.24 [-4.22, -0.39] | 0.0597 | 0.0780 | **FARK GÖSTERİLEMEDİ** |
| ttc4900 | baseline | 77.44 | 52.81 | +24.63 [+20.77, +28.79] | 1.48e-06 | 7.42e-06 | **ICL ÜSTÜN** |
| dbpedia14 | baseline | 96.62 | 97.60 | -0.98 [-1.56, -0.44] | 0.0093 | 0.0372 | **SetFit ÜSTÜN** |
| dbpedia14 | kmeans | 97.30 | 97.82 | -0.52 [-0.92, -0.12] | 0.0390 | 0.0780 | **FARK GÖSTERİLEMEDİ** |

Etkileşim I_v = Δ_SetFit − Δ_ICL (betimsel, karar değil): emotion +8.78 (Δ_SF +8.94, Δ_ICL +0.16, 9/10); dbpedia14 -0.46 (Δ_SF +0.22, Δ_ICL +0.68, 2/10); toplu Wilcoxon p 0.0534 (n 20).

En iyi seçim yöntemi (betimsel): emotion: ICL kmeans 55.56 ↔ SetFit kmeans 57.80 (fark -2.24); ttc4900: ICL baseline 77.44 ↔ SetFit baseline 52.81 (fark +24.63); dbpedia14: ICL typiclust 97.54 ↔ SetFit kmeans 97.82 (fark -0.28).

Maliyet (betimsel; donanımlar farklı): emotion: ICL 153.3 ms/sorgu, 472 T4-s/koşum, önek 1355 tok ↔ SetFit eğitim 91 s + 3.74 ms/sorgu (cuda:0 / NVIDIA GeForce GTX 1650); ms oranı 41×, param oranı 70×; ttc4900: ICL 1681.8 ms/sorgu, 2203 T4-s/koşum, önek 7715 tok ↔ SetFit eğitim 653 s + 40.95 ms/sorgu (cuda:0 / NVIDIA GeForce GTX 1650); ms oranı 41×, param oranı 70×; dbpedia14: ICL 1053.8 ms/sorgu, 1634 T4-s/koşum, önek 9116 tok ↔ SetFit eğitim 532 s + 12.24 ms/sorgu (cuda:0 / NVIDIA GeForce GTX 1650); ms oranı 86×, param oranı 70×.

## İkincil (betimsel)

| Veri | kol | doğruluk ort ± std | min | makro-F1 | geçersiz ort (maks) | etiket yanlılığı | geçerli-yalnız | ilk-token |
|---|---|---|---|---|---|---|---|---|
| emotion | baseline | 55.40 ± 1.55 | 52.70 | 0.5081 | 0.0266 (0.041) | +0.001 | 56.92 | 56.56 |
| emotion | kmeans | 55.56 ± 1.18 | 54.00 | 0.5159 | 0.0390 (0.048) | -0.013 | 57.81 | 56.90 |
| emotion | typiclust | 55.25 ± 1.40 | 53.10 | 0.5185 | 0.0392 (0.049) | -0.008 | 57.50 | 57.08 |
| emotion | kcenter | 54.16 ± 1.25 | 51.40 | 0.4900 | 0.0253 (0.036) | +0.075 | 55.57 | 55.45 |
| emotion | sıfır-atış | 51.80 | - | 0.4978 | 0.0350 | +0.043 | - | - |
| ttc4900 | baseline | 77.44 ± 2.34 | 71.63 | 0.7721 | 0.0143 (0.022) | +0.072 | 78.56 | 77.96 |
| ttc4900 | sıfır-atış | 66.94 | - | 0.6471 | 0.0028 | +0.088 | - | - |
| dbpedia14 | baseline | 96.62 ± 0.79 | 95.60 | 0.9676 | 0.0030 (0.008) | +0.015 | 96.91 | 96.76 |
| dbpedia14 | kmeans | 97.30 ± 0.66 | 96.00 | 0.9749 | 0.0046 (0.010) | +0.008 | 97.75 | 97.66 |
| dbpedia14 | typiclust | 97.54 ± 0.70 | 96.00 | 0.9774 | 0.0056 (0.014) | +0.004 | 98.09 | 97.96 |
| dbpedia14 | sıfır-atış | 95.00 | - | 0.9500 | 0.0020 | +0.010 | - | - |

Emotion sınıf doğrulukları (love = 2, surprise = 5): baseline love 0.344 / surprise 0.557; kmeans love 0.457 / surprise 0.593; typiclust love 0.461 / surprise 0.583; kcenter love 0.292 / surprise 0.528.
