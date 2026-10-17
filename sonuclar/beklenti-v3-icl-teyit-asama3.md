# Beklenti Kapısı — kuyruk `v3-icl-teyit` aşama 3 → **GEÇTİ**
*2026-10-17 10:25* · metrik `val_accuracy` (max) · beklenti: `v3-icl-teyit.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| icl_baseline_ttc4900_teyitasil | 1 | 0.7163 | 0.7163 | 1984.4 |
| icl_baseline_ttc4900_teyit | 1 | 0.7163 | 0.7163 | 1973.4 |
| icl_kmeans_emotion_teyitasil | 1 | 0.543 | 0.543 | 278.6 |
| icl_kmeans_emotion_teyit | 1 | 0.543 | 0.543 | 363.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 2) |
| 🟢 OK | ikincil_aralik | icl_baseline_ttc4900_teyitasil/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_baseline_ttc4900_teyit/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion_teyitasil/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion_teyit/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
