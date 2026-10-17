# Replikasyon Kapısı — YEŞİL
*2026-10-03 20:30* · metrik `val_accuracy` (yüksek iyi)

| | değer |
|---|---|
| Literatür değeri/aralığı | 0.885 – 0.896 |
| Kaynak | Tunstall ve ark. 2022 arXiv:2209.11055 Tablo 2 CR N=8 88.5±1.9 / Pauli ve ark. 2023 EMNLP Tablo 2 89.6±1.5 (test; kapı val, 1.5×tol) |
| Tolerans (mutlak) | ±0.0225 → kabul aralığı [0.8625, 0.9185] |
| Bizim baseline (baseline_cr) | **0.8831 ± 0.0401** (n=10 seed: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9) |
| Seed değerleri | 0.9112, 0.8964, 0.8817, 0.9024, 0.8964, 0.9142, 0.8846, 0.9053, 0.7781, 0.8609 |

**Karar:** YEŞİL — Baseline literatür aralığını tolerans içinde tekrarlıyor. Manipülasyon fazı açılabilir.

Bu tablo makalenin Deneysel Kurulum bölümüne "baseline replikasyonu" olarak girer
(literatür değeri `kaynak: literatur` etiketiyle evidence.json'a alınır).
