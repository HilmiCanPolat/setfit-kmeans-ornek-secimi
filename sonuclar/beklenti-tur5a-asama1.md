# Beklenti Kapısı — kuyruk `tur5a` aşama 1 → **GEÇTİ**
*2026-10-05 03:19* · metrik `val_accuracy` (max) · beklenti: `tur5a.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_kmeans_n4_trec | 1 | 0.675 | 0.675 | 21.8 |
| duman_kmeans_n16_trec | 1 | 0.785 | 0.785 | 28.1 |
| duman_kmeans_n4_agnews | 1 | 0.835 | 0.835 | 32.7 |
| duman_kmeans_n16_agnews | 1 | 0.84 | 0.84 | 49.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | aralik | duman_kmeans_n4_trec: ort 0.675 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kmeans_n16_trec: ort 0.785 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kmeans_n4_agnews: ort 0.835 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kmeans_n16_agnews: ort 0.84 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_kmeans_n4_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n16_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n4_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n16_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n4_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n16_trec/s10 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n4_agnews/s10 max_vram_mb=2114 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n16_agnews/s10 max_vram_mb=2116 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n4_trec/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n16_trec/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n4_agnews/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_n16_agnews/s10 hizli=1 ∈ [0,1] |
