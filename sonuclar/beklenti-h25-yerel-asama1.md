# Beklenti Kapısı — kuyruk `h25-yerel` aşama 1 → **GEÇTİ**
*2026-10-14 08:38* · metrik `val_accuracy` (max) · beklenti: `h25-yerel.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_havuzkm_emotion | 1 | 0.555 | 0.555 | 28.4 |
| duman_havuztc_emotion | 1 | 0.505 | 0.505 | 25.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | duman_havuzkm_emotion: ort 0.555 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_havuztc_emotion: ort 0.505 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_havuzkm_emotion/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_havuztc_emotion/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_havuzkm_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_havuztc_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_havuzkm_emotion/s0 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_havuztc_emotion/s0 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_havuzkm_emotion/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | duman_havuztc_emotion/s0 max_seq_length=256 ∈ [256,256] |
