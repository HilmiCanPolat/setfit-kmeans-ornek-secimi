# Test sonuçları v2 — açılış-2 (H21 gövde aktarımı; kilit TEK SEFER açıldı)

*2026-10-13T18:48:13 · scripts/v2_test_ac_h21.py ac · onay: kullanıcı 'H21 onay' — 2026-10-13 sohbet (Remote Control) · betik sha256 80f154aae8b893d7… · k = 5 (bge_banking77, bge_dbpedia14, e5_banking77, e5_dbpedia14, mminilm_ttc4900); Holm-5; sayım eşiği ⌈0.7·5⌉ = 4 · "anlamlı" = Holm p < 0.05 VE |G| ≥ 0.5 puan (yalnız rapor).*

- Düşen hücreler (kural 0a, kmeans görülmeden): bge_emotion: gövde-veri uyumsuz (kural 0a: ön-uçuş val < çoğunluk + 0.05; kmeans görülmeden); e5_emotion: gövde-veri uyumsuz (kural 0a: ön-uçuş val < çoğunluk + 0.05; kmeans görülmeden)
- Hücre başına G = ort_s[kmeans − baseline] × 100 (eşli, s0–9). Toplu: d = fark / σ (σ = baseline 10 test doğruluğu std, ddof = 1; Glass Δ), 50 değer `wilcoxon(two-sided, zero_method="wilcox", correction=False)`; yön = HL sözde-medyanı.

**Görülmemiş eşik bayrakları (kural 1):**
- İNCELE: e5_dbpedia14 baseline test f1 ort 0.9802 > 0.973
- İNCELE: e5_dbpedia14 kmeans test f1 ort 0.9824 > 0.973
- İNCELE: mminilm_ttc4900 baseline ort 0.7481 > MPNet kmeans (s0–9) 0.6056 + 3.0 puan
- İNCELE: mminilm_ttc4900 baseline ort 0.7481 > MPNet kmeans (s0–19) 0.6079 + 3.0 puan
- İNCELE: mminilm_ttc4900 kmeans ort 0.7528 > MPNet kmeans (s0–9) 0.6056 + 3.0 puan
- İNCELE: mminilm_ttc4900 kmeans ort 0.7528 > MPNet kmeans (s0–19) 0.6079 + 3.0 puan

## Karar: **AKTARILIR**

P_top^G = 8.06e-07 (n = 50), HL^G = +1.363, d̄ = +1.432; Ḡ = +1.37 puan; #{G > 0} = 5/5 (eşik 4); #anlamlı-pozitif 2, #anlamlı-negatif 0.

| Hücre | kmeans | baseline | G puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ (puan) | G F1 | val G | ECE Δ (puan) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bge_banking77 | 0.8203 | 0.7973 | +2.31 [+1.51, +2.88] | 1.64e-04 | 6.54e-04 | POZİTİF | 9/10 | 1.10 | +2.21 | +3.20 | +2.54 |
| bge_dbpedia14 | 0.9715 | 0.9674 | +0.41 [+0.06, +0.80] | 0.0715 | 0.2144 | hayır | 7/10 | 0.59 | +0.44 | +1.10 | -0.54 |
| e5_banking77 | 0.8042 | 0.7697 | +3.45 [+2.78, +4.21] | 8.11e-06 | 4.05e-05 | POZİTİF | 10/10 | 0.97 | +3.45 | +4.28 | +3.56 |
| e5_dbpedia14 | 0.9824 | 0.9802 | +0.22 [+0.01, +0.50] | 0.1357 | 0.2715 | hayır | 7/10 | 0.39 | +0.22 | -0.04 | -0.02 |
| mminilm_ttc4900 | 0.7528 | 0.7481 | +0.46 [-0.47, +1.40] | 0.3871 | 0.3871 | hayır | 7/10 | 1.79 | +0.53 | +1.07 | -0.02 |

Duyarlılık (karar vermez): S1 σ = eşli fark std → p = 8.06e-07, HL +1.220; S2 ham puan → p = 1.80e-06, HL +1.357; S3 gövde başına: bge (n = 20) p = 3.22e-04, HL +1.378; e5 (n = 20) p = 4.63e-04, HL +1.970; mminilm (n = 10) p = 0.3340, HL +0.246.

Val (aynı hesap): P_top = 2.08e-06, HL +1.580, #{G > 0} = 4/5 → eşdeğer etiket AKTARILIR (betimsel).

## İkincil (betimsel)

- H19 (MPNet, s0–19) Δ_v ile işaret uyumu: 5/5; Spearman ρ = +0.632 (p 0.2522; 5 hücre, bağlı Δ_v).
- Rastgele (baseline) düzeyi ↔ G Spearman ρ = -0.700 (p 0.1881) [KEŞİF].

| Hücre | kol | test acc ort ± std | F1 ort | val ort | ECE ort | govde_son_loss | egitim_sure_sn | max_vram_mb |
|---|---|---|---|---|---|---|---|---|
| bge_banking77 | baseline | 0.7973 ± 0.0110 | 0.7931 | 0.7845 | 0.5991 | 0.0352 | 352 | 664 |
| bge_banking77 | kmeans | 0.8203 ± 0.0057 | 0.8152 | 0.8165 | 0.6245 | 0.0376 | 368 | 663 |
| bge_dbpedia14 | baseline | 0.9674 ± 0.0059 | 0.9670 | 0.9591 | 0.4324 | 0.0184 | 160 | 676 |
| bge_dbpedia14 | kmeans | 0.9715 ± 0.0014 | 0.9714 | 0.9701 | 0.4270 | 0.0162 | 173 | 683 |
| e5_banking77 | baseline | 0.7697 ± 0.0097 | 0.7652 | 0.7541 | 0.5609 | 0.0315 | 362 | 663 |
| e5_banking77 | kmeans | 0.8042 ± 0.0058 | 0.7998 | 0.7969 | 0.5965 | 0.0341 | 377 | 663 |
| e5_dbpedia14 | baseline | 0.9802 ± 0.0039 | 0.9802 | 0.9767 | 0.3969 | 0.0047 | 163 | 678 |
| e5_dbpedia14 | kmeans | 0.9824 ± 0.0008 | 0.9824 | 0.9763 | 0.3967 | 0.0034 | 175 | 684 |
| mminilm_ttc4900 | baseline | 0.7481 ± 0.0179 | 0.7522 | 0.7380 | 0.0475 | 0.0138 | 98 | 2285 |
| mminilm_ttc4900 | kmeans | 0.7528 ± 0.0164 | 0.7575 | 0.7488 | 0.0473 | 0.0075 | 99 | 2285 |
