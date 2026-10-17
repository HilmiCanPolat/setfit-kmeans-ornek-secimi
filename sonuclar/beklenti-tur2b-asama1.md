# Beklenti Kapısı — kuyruk `tur2b` aşama 1 → **GEÇTİ**
*2026-10-04 14:04* · metrik `val_accuracy` (max) · beklenti: `tur2b.beklenti.json` · 5 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_kmeansrast_cr | 1 | 0.855 | 0.855 | 22.1 |
| duman_kmeansrast_trec | 1 | 0.63 | 0.63 | 22.8 |
| duman_kmeansrast_agnews | 1 | 0.835 | 0.835 | 36.9 |
| duman_temizrast10_cr | 1 | 0.85 | 0.85 | 21.5 |
| duman_temizrast10_agnews | 1 | 0.785 | 0.785 | 31.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_kmeansrast_cr: ort 0.855 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_kmeansrast_trec: ort 0.63 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_kmeansrast_agnews: ort 0.835 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_temizrast10_cr: ort 0.85 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_temizrast10_agnews: ort 0.785 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | min_kosum | 5 başarılı koşum (en az 5) |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_cr/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_trec/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_agnews/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_cr/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_agnews/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_cr/s10 max_vram_mb=2110 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_agnews/s10 max_vram_mb=2117 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_cr/s0 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_agnews/s0 max_vram_mb=2130 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_cr/s10 secim_sure_sn=0.463 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_trec/s10 secim_sure_sn=0.397 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_kmeansrast_agnews/s10 secim_sure_sn=0.625 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_cr/s0 secim_sure_sn=0.047 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_temizrast10_agnews/s0 secim_sure_sn=3.878 ∈ [0,120] |
