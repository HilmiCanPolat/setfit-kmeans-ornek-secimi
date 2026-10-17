# Replikasyon Kapısı — YEŞİL
*2026-10-03 20:30* · metrik `val_accuracy` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.828 – 0.829 |
| Kaynak | Tunstall ve ark. 2022 arXiv:2209.11055 Tablo 2 AG News N=8 82.9±2.8 / Pauli ve ark. 2023 EMNLP Tablo 2 82.8±2.4 (test; kapı val, 1.5×tol) |
| Tolerans (mutlak) | ±0.03 → kabul aralığı [0.798, 0.859] |
| Bizim baseline (baseline_agnews) | **0.8362 ± 0.0157** (n=10 seed: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9) |
| Seed değerleri | 0.847, 0.85, 0.803, 0.843, 0.832, 0.836, 0.837, 0.834, 0.821, 0.859 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
