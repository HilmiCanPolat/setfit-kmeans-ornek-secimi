# Beklenti Kapısı — kuyruk `v2-t2-yerel` aşama 1 → **GEÇTİ**
*2026-10-12 22:52* · metrik `val_accuracy` (max) · beklenti: `v2-t2-yerel.beklenti.json` · 1 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_kcenter_emotion | 1 | 0.29 | 0.29 | 28.3 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 1 başarılı koşum (en az 1) |
| 🟢 OK | aralik | duman_kcenter_emotion: ort 0.29 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_kcenter_emotion/s0 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kcenter_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kcenter_emotion/s0 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kcenter_emotion/s0 max_seq_length=256 ∈ [256,256] |
