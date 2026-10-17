# Beklenti Kapısı — kuyruk `tur4f` aşama 1 → **GEÇTİ**
*2026-10-05 00:34* · metrik `val_accuracy` (max) · beklenti: `tur4f.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| regr_minilm_kmeans_cr | 1 | 0.7544 | 0.7544 | 23.6 |
| duman_minilm_lr_kmeans_cr | 1 | 0.685 | 0.685 | 17.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | regr_minilm_kmeans_cr: ort 0.7544 ∈ [0.7544378688224852, 0.7544378708224851] (H13b uygulama notu: --body-lr varsayılanı eski davranış bit-bit → 20261004-222612_minilm_kmeans_cr_s10 val_accuracy (±1e-9)) |
| 🟢 OK | aralik | duman_minilm_lr_kmeans_cr: ort 0.685 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | regr_minilm_kmeans_cr/s10 hizli=0 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_minilm_lr_kmeans_cr/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | regr_minilm_kmeans_cr/s10 body_lr=2e-05 ∈ [2e-05,0.0001] |
| 🟢 OK | ikincil_aralik | duman_minilm_lr_kmeans_cr/s10 body_lr=0.0001 ∈ [2e-05,0.0001] |
| 🟢 OK | ikincil_aralik | regr_minilm_kmeans_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_minilm_lr_kmeans_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | regr_minilm_kmeans_cr/s10 max_vram_mb=451.7 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_minilm_lr_kmeans_cr/s10 max_vram_mb=451.5 ∈ [100,4096] |
