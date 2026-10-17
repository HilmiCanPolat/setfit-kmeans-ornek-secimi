# Replikasyon Kapısı — YEŞİL
*2026-10-16 05:53* · metrik `val_mcc` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.403 – 0.403 |
| Kaynak | Tunstall 2022 SetFit T2 Amazon CF MCC N=8 40.3±11.8; H26 Aşama V: 0.075 ×1.5 (val) |
| Tolerans (mutlak) | ±0.1125 → kabul aralığı [0.2905, 0.5155] |
| Bizim baseline (baseline_amzcf) | **0.434 ± 0.117** (n=20 seed: 0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2, 3, 4, 5, 6, 7, 8, 9) |
| Seed değerleri | 0.521, 0.3099, 0.3949, 0.6214, 0.313, 0.3575, 0.5008, 0.5154, 0.192, 0.4912, 0.5163, 0.3904, 0.4652, 0.2698, 0.5729, 0.5587, 0.3469, 0.5298, 0.3154, 0.4983 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
