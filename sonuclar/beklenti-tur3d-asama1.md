# Beklenti Kapısı — kuyruk `tur3d` aşama 1 → **GEÇTİ**
*2026-10-04 23:05* · metrik `val_accuracy` (max) · beklenti: `tur3d.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_tipik8_cr | 1 | 0.885 | 0.885 | 23.1 |
| duman_tipik8_trec | 1 | 0.68 | 0.68 | 22.5 |
| duman_tipik8_agnews | 1 | 0.835 | 0.835 | 42.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_tipik8_cr: ort 0.885 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_tipik8_trec: ort 0.68 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_tipik8_agnews: ort 0.835 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | ikincil_aralik | duman_tipik8_cr/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_tipik8_trec/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_tipik8_agnews/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_tipik8_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_tipik8_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_tipik8_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_tipik8_cr/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_tipik8_trec/s10 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_tipik8_agnews/s10 max_vram_mb=2117 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_tipik8_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_tipik8_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_tipik8_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | duman_tipik8_cr/s10 secim_sure_sn=0.161 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_tipik8_trec/s10 secim_sure_sn=0.129 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | duman_tipik8_agnews/s10 secim_sure_sn=0.235 ∈ [0,120] |
