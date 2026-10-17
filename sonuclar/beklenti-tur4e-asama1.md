# Beklenti Kapısı — kuyruk `tur4e` aşama 1 → **GEÇTİ**
*2026-10-05 02:00* · metrik `val_accuracy` (max) · beklenti: `tur4e.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_varayr_kmeans_cr | 1 | 0.88 | 0.88 | 20.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | duman_varayr_kmeans_cr: ort 0.88 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_varayr_kmeans_cr/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_varayr_kmeans_cr/s110 max_vram_mb=2114 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_varayr_kmeans_cr/s110 hizli=1 ∈ [0,1] |
