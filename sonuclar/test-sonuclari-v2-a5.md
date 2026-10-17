# Test sonuçları v2 — açılış-5 (H26 ikili veri doğrulayıcısı; Aile 7)

*2026-10-16T12:44:32 · scripts/v2_test_ac_h26.py ac · onay: 2026-10-16 12:44 kullanıcı 'Onay' (Claude Code oturumu, telefon) · betik sha256 87fc87c5a4d9fac7… · imdb kipi: aile · Aile 7 = enron, amzcf, imdb (k = 3); Holm-3; sayım ⌈2k/3⌉ = 2, ⌈k/2⌉ = 2 · puan = 100 × metrik (enron: acc, amzcf: mcc, imdb: acc).*

**Eşik bayrakları (kural 1):**
- İNCELE (a): amzcf Δ +19.43 / σ_lit 11.8 = +1.65 > +1.5
- İNCELE (b): amzcf kmeans ort 63.07 > 61.9 (SetFit N=64)
- İNCELE (d, engelleyici değil): imdb std oranı 0.14 < 0.3

## Karar: **GENELLENİR [İNCELE: kart sırasıyla teşhis (sızıntı → boru hattı → Jaccard); eşik gevşetilmez]**

P_top = 2.32e-10 (n = 60), HL = +1.031, d̄ = +1.106; TOST d̄_s %90 GA [+0.870, +1.342] ⊂ (±0.5)? False; #{Δ > 0} = 3/3; #anlamlı-pozitif 3, #anlamlı-negatif 0.

| Veri | kmeans | baseline | Δ puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ_v | d (Glass) | std oranı | BF Holm p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| enron (acc) | 93.47 | 89.56 | +3.91 [+2.18, +5.70] | 3.88e-04 | 7.76e-04 | POZİTİF | 18/20 | 3.64 | +1.074 | 0.55 | 0.0326 |
| amzcf (mcc) | 63.07 | 43.64 | +19.43 [+14.03, +24.91] | 1.65e-06 | 4.96e-06 | POZİTİF | 20/20 | 12.53 | +1.551 | 0.44 | 0.0082 |
| imdb (acc) | 89.07 | 83.23 | +5.83 [+2.53, +9.96] | 0.0078 | 0.0078 | POZİTİF | 19/20 | 8.42 | +0.693 | 0.14 | 0.0306 |

Duyarlılık (karar vermez): S1 σ = eşli fark std → p 2.21e-10, HL +0.968; S2 ham puan → p 1.51e-10, HL +7.468 (iki metrik karışık; bilgi); S3 permütasyon p 1.00e-05 (T +3.318); S4 amzcf doğruluk → GENELLENİR (p 3.92e-10); S5 σ_lit → p 2.32e-10, HL +1.095.

Aile 7b (Brown–Forsythe, Holm-k; 'kmeans varyansı azaltır' yalnız Holm p < 0.05 VE std oranı < 1 VE (0c)): enron: AZALTIR (Holm p 0.0326); amzcf: AZALTIR (Holm p 0.0082); imdb: AZALTIR (Holm p 0.0306).

Val ↔ test (aynı hesap, val): P_top 2.81e-10, HL +1.127, d̄ +1.165 → eşdeğer etiket GENELLENİR [İNCELE: kart sırasıyla teşhis (sızıntı → boru hattı → Jaccard); eşik gevşetilmez] (betimsel); veri başına val Δ: enron +4.24, amzcf +20.62, imdb +6.02.

Aşama T (test çıpası, tolerans 1×; aileyi değiştirmez): enron baseline 89.56 ∈ [87.6, 92.6]? EVET; amzcf baseline 43.64 ∈ [32.8, 47.8]? EVET

## İkincil (betimsel)

| Veri | kol | birincil ort ± std | acc | makro-F1 | MCC | ECE | tahmin pay(1) / gerçek | duyarlılık 0 / 1 | kesinlik 1 | min | en kötü 3 | felaket |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| enron | baseline | 89.56 ± 3.64 | 0.8956 | 0.8951 | 0.7973 | 0.0680 | 0.498 / 0.504 | 0.901 / 0.891 | 0.907 | 80.95 | 83.65 | 1 |
| enron | kmeans | 93.47 ± 2.02 | 0.9347 | 0.9344 | 0.8737 | 0.0780 | 0.543 / 0.504 | 0.895 / 0.974 | 0.906 | 88.05 | 90.22 | 0 |
| amzcf | baseline | 43.64 ± 12.53 | 0.7800 | 0.6618 | 0.4364 | 0.0707 | 0.287 / 0.101 | 0.774 / 0.831 | 0.343 | 18.70 | 23.61 | 1 |
| amzcf | kmeans | 63.07 ± 5.53 | 0.9135 | 0.8047 | 0.6307 | 0.0596 | 0.147 / 0.101 | 0.926 / 0.803 | 0.575 | 51.85 | 53.49 | 0 |
| imdb | baseline | 83.23 ± 8.42 | 0.8323 | 0.8287 | 0.6741 | 0.0465 | 0.483 / 0.500 | 0.849 / 0.815 | 0.848 | 58.38 | 65.05 | 2 |
| imdb | kmeans | 89.07 ± 1.22 | 0.8906 | 0.8904 | 0.7848 | 0.0313 | 0.512 / 0.500 | 0.878 / 0.903 | 0.884 | 85.84 | 86.99 | 0 |

Seçim/süre (val-dışı; test değil): enron: Jaccard km 0.013957028277032957, bs 0.0008488964346349745; amzcf: Jaccard km 0.061828228958256556, bs 0.004086021505376342; imdb: Jaccard km 0.016440489432703, bs 0.00033955857385398983

Moderatör [KEŞİF]: Glass d ↔ log C Spearman ρ = +0.648 (p 0.0166, n = 13).

Dört ikili veri tablosu [TSB, betimsel]: sst2 d -0.43, Δ -0.75 (v1 K5, açılış görmüş [TSB]); cr d +0.37, Δ +1.04 (v1 K5, açılış görmüş [TSB]); enron d +1.07, Δ +3.91 (H26 açılış-5); amzcf d +1.55, Δ +19.43 (H26 açılış-5); imdb d +0.69, Δ +5.83 (H26 açılış-5)
