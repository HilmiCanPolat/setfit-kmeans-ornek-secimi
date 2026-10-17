# Beklenti Kapısı — kuyruk `v2-rakip-yerel` aşama 1 → **GEÇTİ**
*2026-10-07 21:34* · metrik `val_accuracy` (max) · beklenti: `v2-rakip-yerel.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_emotion | 1 | 0.345 | 0.345 | 27.3 |
| duman_dbpedia14 | 1 | 0.945 | 0.945 | 76.3 |
| duman_ng20 | 1 | 0.595 | 0.595 | 218.2 |
| duman_ttc4900 | 1 | 0.345 | 0.345 | 99.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | aralik | duman_emotion: ort 0.345 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_dbpedia14: ort 0.945 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_ng20: ort 0.595 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | aralik | duman_ttc4900: ort 0.345 ∈ [0.0, 1.0] (metrik tanımı gereği [0,1]) |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | ikincil_aralik | duman_emotion/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_dbpedia14/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_ng20/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_ttc4900/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_emotion/s0 max_vram_mb=2116 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_dbpedia14/s0 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_ng20/s0 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_ttc4900/s0 max_vram_mb=2319 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_ng20/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_ttc4900/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_emotion/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_dbpedia14/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_ng20/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_ttc4900/s0 max_seq_length=256 ∈ [256,256] |
