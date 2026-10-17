# H24 VAL tahlili — Aile 5 / 5-var / 5b / 5c

*2026-10-17T10:25:17 · scripts/icl_analiz.py · betik sha256 165ff11b9a505555… · kart H24.md sha = 9d7059923ce0… · test_* anahtarı 0 · test dosyası okunmadı · dışlanan adlar: _teyit, _teyitasil, teyitk, duman_ (6 dizin) · teyit üçlüsü yalnız (0e).*

**Karar satırı:** VAL (yol B: karar TEST'te, açılış-4) — val eşdeğer etiketi, bağlayıcı değil. (0e) GEÇTİ ×2; tam = True.

## Kapılar

| Veri | sıfır-atış | baseline ort (n) | (0a) | geçersiz ort | (0b) | kernel kapı | (0d) b/k/t/c/sıfır | durum |
|---|---|---|---|---|---|---|---|---|
| emotion | 0.5180 | 0.5540 (10) | True | 0.0266 | True | True | 10/10/10/10/1 | k içinde |
| ttc4900 | 0.6694 | 0.7744 (10) | True | 0.0143 | True | True | 10/10/10/10/1 | k içinde |
| dbpedia14 | 0.9500 | 0.9662 (10) | True | 0.0030 | True | True | 10/10/10/10/1 | k içinde |

(0d) eksik hücre-seed toplamı: **0** · k = 3 (emotion, ttc4900, dbpedia14)

(0c) tek değişken: emotion: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0']; ttc4900: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0']; dbpedia14: koşum 40, havuz_idx sha 40/40, dosya sha 40/40, kaynak 40/40, yerel_ok 40/40, val_idx 40/40, etiket dizisi eşit 10/10 seed, şablon ['1ba88a83'], decoding tek True, motor ['0.11.0'].

(0e) A+ determinizm: icl_kmeans_emotion_s3: **GEÇTİ** (val uyuşma 1.0000, n 1000; teyitk GEÇTİ); icl_baseline_ttc4900_s7: **GEÇTİ** (val uyuşma 1.0000, n 363; teyitk GEÇTİ).

## H24a (Aile 5, birincil; split val): **[VAL (yol B: karar TEST'te, açılış-4) — val eşdeğer etiketi, bağlayıcı değil] GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR)**

k = 3 (emotion, ttc4900, dbpedia14); P_top = 0.6037 (n = 30), HL = +0.151, d̄ = +0.162; TOST δ_s %90 GA [-0.77, +0.58] ⊂ ±1.0? True; #{Δ_v > 0} = 2/3 (eşik 2); anlamlı (Holm-k p < 0.05 VE |Δ| ≥ 0.5) 0.

| Veri | kmeans | baseline | Δ_v puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| emotion | 55.56 | 55.40 | +0.16 [-0.65, +1.07] | 0.7417 | 0.7417 | hayır | 6/10 | 1.55 | +0.103 | 0.76 | 1.0000 |
| ttc4900 | 76.31 | 77.44 | -1.13 [-3.14, +1.02] | 0.3419 | 0.6838 | hayır | 3/10 | 2.34 | -0.483 | 0.88 | 1.0000 |
| dbpedia14 | 97.30 | 96.62 | +0.68 [+0.18, +1.18] | 0.0322 | 0.0965 | hayır | 6/10 | 0.79 | +0.865 | 0.84 | 1.0000 |

Aile 5-var (Brown–Forsythe, Holm-k; 'ICL'de de varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1): emotion: gösterilemedi; ttc4900: gösterilemedi; dbpedia14: gösterilemedi.

Duyarlılık (karar vermez): S1 geçerli-yalnız doğruluk → GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR) (P 0.1004); S2 σ = eşli fark std → P 0.5026, HL +0.155; S3 ilk-token etiket-kısıtlı [KEŞİF] → GÖSTERİLEMEDİ (İHMAL EDİLEBİLİR) (P 0.1580); S4 yalnız test modunda (açılış-4).

## H24b (Aile 5b, ikincil): Y = **[VAL (yol B: karar TEST'te, açılış-4) — val eşdeğer etiketi, bağlayıcı değil] DENK [doğrulayıcı-ikincil, düşük güç: n = 10]** · K = **[VAL (yol B: karar TEST'te, açılış-4) — val eşdeğer etiketi, bağlayıcı değil] KISMEN [doğrulayıcı-ikincil, düşük güç: n = 10]**

k = 3 (emotion, ttc4900, dbpedia14); Ȳ = +0.22, P^Y Holm2 0.4111 (HL +0.146), TOST ȳ_s [-0.20, +0.63] ⊂ ±1.0? True; K̄ = -2.16, P^K Holm2 0.0014 (HL -1.113); #{K_v < 0} 3 (eşik 2), anlamlı-negatif 1 (eşik 2).

| Veri | Y_v typ − km [GA] | Holm-2k p | anl. | K_v kc − bs [GA] | Holm-2k p | anl. | std oranı kc/bs |
|---|---|---|---|---|---|---|---|
| emotion | -0.31 [-0.98, +0.34] | 0.7338 | - | -1.24 [-2.40, -0.14] | 0.3679 | - | 0.81 |
| ttc4900 | +0.72 [-0.08, +1.57] | 0.5725 | - | -4.79 [-6.97, -2.73] | 0.0156 | E | 1.29 |
| dbpedia14 | +0.24 [-0.24, +0.70] | 0.7338 | - | -0.46 [-1.10, +0.24] | 0.7185 | - | 1.29 |

## H24c (Aile 5c, ikincil; ICL − SetFit aynı satırlar, Holm-6)

| Veri | m | ICL | SetFit | E puan [GA] | t p | Holm p | hüküm |
|---|---|---|---|---|---|---|---|
| emotion | baseline | 55.40 | 48.86 | +6.54 [+2.90, +10.74] | 0.0133 | 0.0400 | **ICL ÜSTÜN** |
| emotion | kmeans | 55.56 | 57.80 | -2.24 [-4.22, -0.39] | 0.0597 | 0.0780 | **FARK GÖSTERİLEMEDİ** |
| ttc4900 | baseline | 77.44 | 52.81 | +24.63 [+20.77, +28.79] | 1.48e-06 | 7.42e-06 | **ICL ÜSTÜN** |
| ttc4900 | kmeans | 76.31 | 59.67 | +16.64 [+14.41, +19.12] | 3.68e-07 | 2.21e-06 | **ICL ÜSTÜN** |
| dbpedia14 | baseline | 96.62 | 97.60 | -0.98 [-1.56, -0.44] | 0.0093 | 0.0372 | **SetFit ÜSTÜN** |
| dbpedia14 | kmeans | 97.30 | 97.82 | -0.52 [-0.92, -0.12] | 0.0390 | 0.0780 | **FARK GÖSTERİLEMEDİ** |

Etkileşim I_v = Δ_SetFit − Δ_ICL (betimsel, karar değil): emotion +8.78 (Δ_SF +8.94, Δ_ICL +0.16, 9/10); ttc4900 +7.99 (Δ_SF +6.86, Δ_ICL -1.13, 8/10); dbpedia14 -0.46 (Δ_SF +0.22, Δ_ICL +0.68, 2/10); toplu Wilcoxon p 0.0017 (n 30).

En iyi seçim yöntemi (betimsel): emotion: ICL kmeans 55.56 ↔ SetFit kmeans 57.80 (fark -2.24); ttc4900: ICL baseline 77.44 ↔ SetFit typiclust 60.52 (fark +16.91); dbpedia14: ICL typiclust 97.54 ↔ SetFit kmeans 97.82 (fark -0.28).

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
| ttc4900 | kmeans | 76.31 ± 2.07 | 71.63 | 0.7665 | 0.0190 (0.028) | +0.066 | 77.78 | 77.19 |
| ttc4900 | typiclust | 77.02 ± 1.66 | 74.93 | 0.7719 | 0.0160 (0.022) | +0.073 | 78.28 | 77.91 |
| ttc4900 | kcenter | 72.64 ± 3.03 | 68.04 | 0.7147 | 0.0152 (0.022) | +0.098 | 73.75 | 72.98 |
| ttc4900 | sıfır-atış | 66.94 | - | 0.6471 | 0.0028 | +0.088 | - | - |
| dbpedia14 | baseline | 96.62 ± 0.79 | 95.60 | 0.9676 | 0.0030 (0.008) | +0.015 | 96.91 | 96.76 |
| dbpedia14 | kmeans | 97.30 ± 0.66 | 96.00 | 0.9749 | 0.0046 (0.010) | +0.008 | 97.75 | 97.66 |
| dbpedia14 | typiclust | 97.54 ± 0.70 | 96.00 | 0.9774 | 0.0056 (0.014) | +0.004 | 98.09 | 97.96 |
| dbpedia14 | kcenter | 96.16 ± 1.01 | 94.60 | 0.9637 | 0.0028 (0.008) | +0.017 | 96.43 | 96.32 |
| dbpedia14 | sıfır-atış | 95.00 | - | 0.9500 | 0.0020 | +0.010 | - | - |

Emotion sınıf doğrulukları (love = 2, surprise = 5): baseline love 0.344 / surprise 0.557; kmeans love 0.457 / surprise 0.593; typiclust love 0.461 / surprise 0.583; kcenter love 0.292 / surprise 0.528.
