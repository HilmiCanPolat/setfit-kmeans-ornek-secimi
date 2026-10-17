# Beklenti Kapısı — kuyruk `v2-rakip-kaggle` aşama 1 → **GEÇTİ (uyarılı)**
*2026-10-07 22:06* · metrik `val_accuracy` (max) · beklenti: `v2-rakip-kaggle.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_banking77 | 1 | 0.82 | 0.82 | 80.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_banking77: ort 0.82 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟡 UYARI | min_kosum | 1 başarılı koşum (en az 2) |
| 🟢 OK | ikincil_aralik | duman_banking77/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_banking77/s0 max_vram_mb=2116 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_banking77/s0 max_seq_length=256 ∈ [256,256] |
