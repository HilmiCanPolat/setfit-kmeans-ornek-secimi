# Beklenti Kapısı — kuyruk `tur2c` aşama 1 → **GEÇTİ**
*2026-10-04 16:13* · metrik `val_accuracy` (max) · beklenti: `tur2c.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_vekil8min_sst2 | 1 | 0.775 | 0.775 | 22.1 |
| duman_vekil8min_cr | 1 | 0.79 | 0.79 | 20.6 |
| duman_vekil8min_trec | 1 | 0.6 | 0.6 | 22.4 |
| duman_vekil8min_agnews | 1 | 0.75 | 0.75 | 37.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_vekil8min_sst2: ort 0.775 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_vekil8min_cr: ort 0.79 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_vekil8min_trec: ort 0.6 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_vekil8min_agnews: ort 0.75 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | ikincil_aralik | duman_vekil8min_sst2/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_cr/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_trec/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_agnews/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_sst2/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_cr/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_trec/s0 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_agnews/s0 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_sst2/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_trec/s0 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_sst2/s0 secim_sure_sn=0.227 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_cr/s0 secim_sure_sn=0.154 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_trec/s0 secim_sure_sn=0.28 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_vekil8min_agnews/s0 secim_sure_sn=7.221 ∈ [0,120] |
