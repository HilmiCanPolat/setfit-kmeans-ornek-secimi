# Beklenti Kapısı — kuyruk `tur4b` aşama 1 → **GEÇTİ**
*2026-10-04 22:12* · metrik `val_accuracy` (max) · beklenti: `tur4b.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| regr_mpnet_kmeans_cr | 1 | 0.9172 | 0.9172 | 47.7 |
| duman_minilm_rastgele_cr | 1 | 0.685 | 0.685 | 15.6 |
| duman_minilm_kmeans_cr | 1 | 0.665 | 0.665 | 16.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | regr_mpnet_kmeans_cr: ort 0.9172 ∈ [0.9171597623136095, 0.9171597643136095] (H13 uygulama notu: --govde mpnet varsayılan davranışla bit-bit aynı → 20261004-125105_kmeans_cr_s10 val_accuracy (±1e-9)) |
| 🟢 OK | aralik | duman_minilm_rastgele_cr: ort 0.685 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_minilm_kmeans_cr: ort 0.665 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | regr_mpnet_kmeans_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_minilm_rastgele_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_minilm_kmeans_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | regr_mpnet_kmeans_cr/s10 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_minilm_rastgele_cr/s10 max_vram_mb=449 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_minilm_kmeans_cr/s10 max_vram_mb=451.5 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | regr_mpnet_kmeans_cr/s10 hizli=0 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_minilm_rastgele_cr/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_minilm_kmeans_cr/s10 hizli=1 ∈ [0,1] |
