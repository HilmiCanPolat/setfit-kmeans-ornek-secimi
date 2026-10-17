# Beklenti Kapısı — kuyruk `tur5c` aşama 1 → **GEÇTİ**
*2026-10-05 08:16* · metrik `val_accuracy` (max) · beklenti: `tur5c.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_kmeanstam_cr | 1 | 0.865 | 0.865 | 20.7 |
| duman_kmeanstam_trec | 1 | 0.725 | 0.725 | 23.5 |
| duman_kmeanstam_agnews | 1 | 0.82 | 0.82 | 36.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | duman_kmeanstam_cr: ort 0.865 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kmeanstam_trec: ort 0.725 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kmeanstam_agnews: ort 0.82 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_cr/s10 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_trec/s10 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_agnews/s10 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_cr/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_trec/s10 hizli=1 ∈ [0,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstam_agnews/s10 hizli=1 ∈ [0,1] |
