# Beklenti Kapısı — kuyruk `tur6` aşama 1 → **GEÇTİ**
*2026-10-06 00:00* · metrik `val_accuracy` (max) · beklenti: `tur6.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| duman_typiclust_cr | 1 | 0.865 | 0.865 | 20.7 |
| duman_kcenter_cr | 1 | 0.815 | 0.815 | 21.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | duman_typiclust_cr: ort 0.865 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | aralik | duman_kcenter_cr: ort 0.815 ∈ [0.0, 1.0] (metrik tanımı [0,1]) |
| 🟢 OK | ikincil_aralik | duman_typiclust_cr/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kcenter_cr/s10 hizli=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_typiclust_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_kcenter_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | duman_typiclust_cr/s10 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | duman_kcenter_cr/s10 max_vram_mb=2116 ∈ [100,4096] |
