# Beklenti Kapısı — kuyruk `h26-k` aşama 1 → **GEÇTİ**
*2026-10-16 05:54* · metrik `val_accuracy` (max) · beklenti: `h26-k.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_kmeans_enron | 1 | 0.93 | 0.93 | 51.3 |
| duman_kmeans_amzcf | 1 | 0.815 | 0.815 | 22.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | duman_kmeans_enron: ort 0.93 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kmeans_amzcf: ort 0.815 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_kmeans_enron/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_amzcf/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_enron/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_amzcf/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeans_enron/s0 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeans_amzcf/s0 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeans_enron/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_kmeans_amzcf/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_kmeans_enron/s0 sinif_sayisi=2 ∈ [2,2] |
| 🟢 OK | ikincil_aralik | duman_kmeans_amzcf/s0 sinif_sayisi=2 ∈ [2,2] |
