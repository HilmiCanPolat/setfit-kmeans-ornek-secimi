# Beklenti Kapısı — kuyruk `h26-r` aşama 1 → **GEÇTİ**
*2026-10-16 01:25* · metrik `val_accuracy` (max) · beklenti: `h26-r.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_baseline_enron | 1 | 0.845 | 0.845 | 49.6 |
| duman_baseline_amzcf | 1 | 0.78 | 0.78 | 22.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | duman_baseline_enron: ort 0.845 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_baseline_amzcf: ort 0.78 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_baseline_enron/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_baseline_amzcf/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_baseline_enron/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_baseline_amzcf/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_baseline_enron/s0 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_baseline_amzcf/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_baseline_enron/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_baseline_amzcf/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_baseline_enron/s0 sinif_sayisi=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | duman_baseline_amzcf/s0 sinif_sayisi=2 ∈ [2,2] |
