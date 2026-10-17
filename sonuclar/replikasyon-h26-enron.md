# Replikasyon Kapısı — YEŞİL
*2026-10-16 05:53* · metrik `val_accuracy` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.901 – 0.901 |
| Kaynak | Tunstall 2022 SetFit T2 Enron N=8 90.1±3.4; H26 Aşama V: 2·3.4/√10→0.025 ×1.5 (val) |
| Tolerans (mutlak) | ±0.0375 → kabul aralığı [0.8635, 0.9385] |
| Bizim baseline (baseline_enron) | **0.8819 ± 0.0407** (n=20 seed: 0, 1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 2, 3, 4, 5, 6, 7, 8, 9) |
| Seed değerleri | 0.839, 0.951, 0.862, 0.916, 0.833, 0.856, 0.792, 0.925, 0.92, 0.861, 0.873, 0.889, 0.875, 0.936, 0.879, 0.898, 0.899, 0.916, 0.823, 0.895 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
