# Beklenti Kapısı — kuyruk `tur3b` aşama 1 → **GEÇTİ**
*2026-10-04 18:47* · metrik `val_accuracy` (max) · beklenti: `tur3b.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_belirsiz4_sst2 | 1 | 0.82 | 0.82 | 21.8 |
| duman_belirsiz4_cr | 1 | 0.835 | 0.835 | 20.0 |
| duman_belirsiz4_trec | 1 | 0.625 | 0.625 | 23.3 |
| duman_belirsiz4_agnews | 1 | 0.755 | 0.755 | 33.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_belirsiz4_sst2: ort 0.82 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_belirsiz4_cr: ort 0.835 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_belirsiz4_trec: ort 0.625 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_belirsiz4_agnews: ort 0.755 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_sst2/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_cr/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_trec/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_agnews/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_sst2/s10 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_cr/s10 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_trec/s10 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_agnews/s10 max_vram_mb=2123 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_sst2/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_sst2/s10 secim_sure_sn=0.08 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_cr/s10 secim_sure_sn=0.057 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_trec/s10 secim_sure_sn=0.085 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_belirsiz4_agnews/s10 secim_sure_sn=3.814 ∈ [0,120] |
