# Beklenti Kapısı — kuyruk `tur4e` aşama 2 → **GEÇTİ**
*2026-10-05 02:07* · metrik `val_accuracy` (max) · beklenti: `tur4e.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_varayr_kmeans_cr | 1 | 0.9172 | 0.9172 | 45.9 |
| onucus_varayr_kmeans_trec | 1 | 0.8116 | 0.8116 | 70.2 |
| onucus_varayr_kmeans_agnews | 1 | 0.856 | 0.856 | 276.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | onucus_varayr_kmeans_cr: ort 0.9172 ∈ [0.9171597623136095, 0.9171597643136095] (H15 kırmızı bayrak (b): secim-seed = seed = 10 → 20261004-125105_kmeans_cr_s10 ile birebir (±1e-9)) |
| 🟢 OK | aralik | onucus_varayr_kmeans_trec: ort 0.8116 ∈ [0.8115671631791045, 0.8115671651791044] (H15 kırmızı bayrak (b): secim-seed = seed = 10 → 20261004-125155_kmeans_trec_s10 ile birebir (±1e-9)) |
| 🟢 OK | aralik | onucus_varayr_kmeans_agnews: ort 0.856 ∈ [0.855999999, 0.856000001] (H15 kırmızı bayrak (b): secim-seed = seed = 10 → 20261004-125308_kmeans_agnews_s10 ile birebir (±1e-9)) |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_cr/s10 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_trec/s10 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_agnews/s10 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_varayr_kmeans_agnews/s10 n_egitim=32 ∈ [16,48] |
