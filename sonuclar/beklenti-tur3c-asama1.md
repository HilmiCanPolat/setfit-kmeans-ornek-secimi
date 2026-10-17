# Beklenti Kapısı — kuyruk `tur3c` aşama 1 → **GEÇTİ**
*2026-10-04 20:10* · metrik `val_accuracy` (max) · beklenti: `tur3c.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_kmeanstemiz_sst2 | 1 | 0.88 | 0.88 | 21.6 |
| duman_kmeanstemiz_cr | 1 | 0.845 | 0.845 | 20.4 |
| duman_kmeanstemiz_trec | 1 | 0.73 | 0.73 | 22.5 |
| duman_kmeanstemiz_agnews | 1 | 0.825 | 0.825 | 31.1 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_kmeanstemiz_sst2: ort 0.88 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_kmeanstemiz_cr: ort 0.845 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_kmeanstemiz_trec: ort 0.73 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_kmeanstemiz_agnews: ort 0.825 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_sst2/s15 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_cr/s15 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_trec/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_agnews/s11 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_sst2/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_sst2/s15 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_cr/s15 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_trec/s10 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_agnews/s11 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_sst2/s15 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_cr/s15 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_sst2/s15 secim_sure_sn=0.439 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_cr/s15 secim_sure_sn=0.413 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_trec/s10 secim_sure_sn=0.459 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_kmeanstemiz_agnews/s11 secim_sure_sn=0.688 ∈ [0,120] |
