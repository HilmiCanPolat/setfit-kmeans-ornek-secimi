# H26 val tahlili — Aile 7 (hipotezler/H26.md; karar TEST'te)

*2026-10-16T10:50:19 · scripts/tahlil_h26.py · analiz yolu scripts/v2_test_ac_h26.py sha256 87fc87c5a4d9fac7… · yalnız val; test_* okunmadı · Aşama V: {'enron': 'YEŞİL', 'amzcf': 'YEŞİL'}*

## (0) mekanik / (0b) tek değişken / (0c) seed bağlılığı

- enron: komut 20/20, eğitim alanları 20/20, havuz_idx = CPU yeniden üretim 40/40, 8/sınıf 40/40, Jaccard kmeans 0.013957028277032957, baseline 0.0008488964346349745 → (0c) GEÇTİ
- amzcf: komut 20/20, eğitim alanları 20/20, havuz_idx = CPU yeniden üretim 40/40, 8/sınıf 40/40, Jaccard kmeans 0.061828228958256556, baseline 0.004086021505376342 → (0c) GEÇTİ
- imdb: komut 20/20, eğitim alanları 20/20, havuz_idx = CPU yeniden üretim 40/40, 8/sınıf 40/40, Jaccard kmeans 0.016440489432703, baseline 0.00033955857385398983 → (0c) GEÇTİ
- val çapraz (preds_val ↔ metrics): 0 uyuşmazlık

## Kip A — imdb betimsel (Aile 7 = enron + amzcf, k = 2)

*2026-10-16T10:50:19 · scripts/tahlil_h26.py (val) · onay: - · betik sha256 87fc87c5a4d9fac7… · imdb kipi: betimsel · Aile 7 = enron, amzcf (k = 2); Holm-2; sayım ⌈2k/3⌉ = 2, ⌈k/2⌉ = 1 · puan = 100 × metrik (enron: acc, amzcf: mcc).*

**Eşik bayrakları (kural 1):**
- İNCELE (a): amzcf Δ +20.62 / σ_lit 11.8 = +1.75 > +1.5
- İNCELE (b): amzcf kmeans ort 64.03 > 61.9 (SetFit N=64)

## Karar: **GENELLENİR [İNCELE: kart sırasıyla teşhis (sızıntı → boru hattı → Jaccard); eşik gevşetilmez]**

P_top = 2.12e-07 (n = 40), HL = +1.400, d̄ = +1.403; TOST d̄_s %90 GA [+1.107, +1.699] ⊂ (±0.5)? False; #{Δ > 0} = 2/2; #anlamlı-pozitif 2, #anlamlı-negatif 0.

| Veri | kmeans | baseline | Δ puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| enron (acc) | 92.43 | 88.19 | +4.24 [+2.42, +6.15] | 3.06e-04 | 3.06e-04 | POZİTİF | 16/20 | 4.07 | +1.041 | 0.53 | 0.0194 |
| amzcf (mcc) | 64.03 | 43.40 | +20.62 [+15.55, +25.67] | 2.64e-07 | 5.29e-07 | POZİTİF | 19/20 | 11.69 | +1.765 | 0.52 | 0.0194 |
| imdb (acc; BETİMSEL, aile dışı) | 89.16 | 83.14 | +6.02 [+2.64, +10.23] | 0.0074 | - | - | 19/20 | 8.71 | +0.691 | 0.13 | - |

Duyarlılık (karar vermez): S1 σ = eşli fark std → p 2.12e-07, HL +1.358; S2 ham puan → p 2.12e-07, HL +11.418 (iki metrik karışık; bilgi); S3 permütasyon p 1.00e-05 (T +2.806); S4 amzcf doğruluk → GENELLENİR (p 4.03e-07); S5 σ_lit → p 2.45e-07, HL +1.491.

Aile 7b (Brown–Forsythe, Holm-k; 'kmeans varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1 VE (0c)): enron: AZALTIR (Holm p 0.0194); amzcf: AZALTIR (Holm p 0.0194).

## İkincil (betimsel)

| Veri | kol | birincil ort ± std | acc | makro-F1 | MCC | ECE | tahmin pay(1) / gerçek | duyarlılık 0 / 1 | kesinlik 1 | min | en kötü 3 | felaket |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| enron | baseline | 88.19 ± 4.07 | 0.8819 | 0.8808 | 0.7705 | 0.0711 | 0.475 / 0.481 | 0.892 / 0.871 | 0.890 | 79.20 | 81.60 | 1 |
| enron | kmeans | 92.43 ± 2.17 | 0.9243 | 0.9242 | 0.8548 | 0.0753 | 0.528 / 0.481 | 0.882 / 0.970 | 0.886 | 87.80 | 89.03 | 0 |
| amzcf | baseline | 43.40 ± 11.69 | 0.7757 | 0.6617 | 0.4340 | 0.0836 | 0.292 / 0.106 | 0.770 / 0.820 | 0.351 | 19.20 | 25.72 | 1 |
| amzcf | kmeans | 64.03 ± 6.04 | 0.9126 | 0.8101 | 0.6403 | 0.0668 | 0.153 / 0.106 | 0.925 / 0.808 | 0.590 | 49.70 | 53.88 | 0 |
| imdb | baseline | 83.14 ± 8.71 | 0.8313 | 0.8271 | 0.6722 | 0.0556 | 0.480 / 0.502 | 0.852 / 0.811 | 0.851 | 56.90 | 64.23 | 3 |
| imdb | kmeans | 89.16 ± 1.11 | 0.8916 | 0.8913 | 0.7862 | 0.0373 | 0.513 / 0.502 | 0.880 / 0.903 | 0.886 | 86.50 | 87.20 | 0 |


## Kip B — imdb ailede (kart S-D: k = 3, Holm3, sayım 2/2)

*2026-10-16T10:50:19 · scripts/tahlil_h26.py (val) · onay: - · betik sha256 87fc87c5a4d9fac7… · imdb kipi: aile · Aile 7 = enron, amzcf, imdb (k = 3); Holm-3; sayım ⌈2k/3⌉ = 2, ⌈k/2⌉ = 2 · puan = 100 × metrik (enron: acc, amzcf: mcc, imdb: acc).*

**Eşik bayrakları (kural 1):**
- İNCELE (a): amzcf Δ +20.62 / σ_lit 11.8 = +1.75 > +1.5
- İNCELE (b): amzcf kmeans ort 64.03 > 61.9 (SetFit N=64)
- İNCELE (d, engelleyici değil): imdb std oranı 0.13 < 0.3

## Karar: **GENELLENİR [İNCELE: kart sırasıyla teşhis (sızıntı → boru hattı → Jaccard); eşik gevşetilmez]**

P_top = 2.81e-10 (n = 60), HL = +1.127, d̄ = +1.165; TOST d̄_s %90 GA [+0.926, +1.404] ⊂ (±0.5)? False; #{Δ > 0} = 3/3; #anlamlı-pozitif 3, #anlamlı-negatif 0.

| Veri | kmeans | baseline | Δ puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| enron (acc) | 92.43 | 88.19 | +4.24 [+2.42, +6.15] | 3.06e-04 | 6.12e-04 | POZİTİF | 16/20 | 4.07 | +1.041 | 0.53 | 0.0300 |
| amzcf (mcc) | 64.03 | 43.40 | +20.62 [+15.55, +25.67] | 2.64e-07 | 7.93e-07 | POZİTİF | 19/20 | 11.69 | +1.765 | 0.52 | 0.0290 |
| imdb (acc) | 89.16 | 83.14 | +6.02 [+2.64, +10.23] | 0.0074 | 0.0074 | POZİTİF | 19/20 | 8.71 | +0.691 | 0.13 | 0.0300 |

Duyarlılık (karar vermez): S1 σ = eşli fark std → p 2.81e-10, HL +1.082; S2 ham puan → p 2.68e-10, HL +8.606 (iki metrik karışık; bilgi); S3 permütasyon p 1.00e-05 (T +3.496); S4 amzcf doğruluk → GENELLENİR (p 3.91e-10); S5 σ_lit → p 3.73e-10, HL +1.201.

Aile 7b (Brown–Forsythe, Holm-k; 'kmeans varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1 VE (0c)): enron: AZALTIR (Holm p 0.0300); amzcf: AZALTIR (Holm p 0.0290); imdb: AZALTIR (Holm p 0.0300).

## İkincil (betimsel)

| Veri | kol | birincil ort ± std | acc | makro-F1 | MCC | ECE | tahmin pay(1) / gerçek | duyarlılık 0 / 1 | kesinlik 1 | min | en kötü 3 | felaket |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| enron | baseline | 88.19 ± 4.07 | 0.8819 | 0.8808 | 0.7705 | 0.0711 | 0.475 / 0.481 | 0.892 / 0.871 | 0.890 | 79.20 | 81.60 | 1 |
| enron | kmeans | 92.43 ± 2.17 | 0.9243 | 0.9242 | 0.8548 | 0.0753 | 0.528 / 0.481 | 0.882 / 0.970 | 0.886 | 87.80 | 89.03 | 0 |
| amzcf | baseline | 43.40 ± 11.69 | 0.7757 | 0.6617 | 0.4340 | 0.0836 | 0.292 / 0.106 | 0.770 / 0.820 | 0.351 | 19.20 | 25.72 | 1 |
| amzcf | kmeans | 64.03 ± 6.04 | 0.9126 | 0.8101 | 0.6403 | 0.0668 | 0.153 / 0.106 | 0.925 / 0.808 | 0.590 | 49.70 | 53.88 | 0 |
| imdb | baseline | 83.14 ± 8.71 | 0.8313 | 0.8271 | 0.6722 | 0.0556 | 0.480 / 0.502 | 0.852 / 0.811 | 0.851 | 56.90 | 64.23 | 3 |
| imdb | kmeans | 89.16 ± 1.11 | 0.8916 | 0.8913 | 0.7862 | 0.0373 | 0.513 / 0.502 | 0.880 / 0.903 | 0.886 | 86.50 | 87.20 | 0 |

