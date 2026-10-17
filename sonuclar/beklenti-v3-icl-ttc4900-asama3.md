# Beklenti Kapısı — kuyruk `v3-icl-ttc4900` aşama 3 → **GEÇTİ**
*2026-10-17 09:53* · metrik `val_accuracy` (max) · beklenti: `v3-icl-ttc4900.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| icl_kmeans_ttc4900 | 10 | 0.7631 | 0.7521, 0.7631, 0.7163, 0.7493, 0.7769, 0.7603, 0.7741, 0.7769, 0.7713, 0.7906 | 2363.8 |
| icl_typiclust_ttc4900 | 10 | 0.7702 | 0.7576, 0.7879, 0.7521, 0.7824, 0.7741, 0.7961, 0.7493, 0.7658, 0.7824, 0.7548 | 1932.3 |
| icl_kcenter_ttc4900 | 10 | 0.7264 | 0.6997, 0.7052, 0.697, 0.7245, 0.6804, 0.7355, 0.7438, 0.7521, 0.7769, 0.7493 | 1846.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |
| 🟢 OK | farkli_seedler_farkli | icl_kmeans_ttc4900: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | icl_typiclust_ttc4900: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | icl_kcenter_ttc4900: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | icl_kmeans_ttc4900: ort 0.7631 ∈ [0.252, 0.934] (kart (d) alt sınır çoğunluk+0.10 = 0.252 (boru hattı) · üst: kart (b): Yıldırım 2024 tam veri BERT F1 0.934 (görülmemiş → İNCELE)) |
| 🟢 OK | aralik | icl_typiclust_ttc4900: ort 0.7702 ∈ [0.252, 0.934] (kart (d) alt sınır çoğunluk+0.10 = 0.252 (boru hattı) · üst: kart (b): Yıldırım 2024 tam veri BERT F1 0.934 (görülmemiş → İNCELE)) |
| 🟢 OK | aralik | icl_kcenter_ttc4900: ort 0.7264 ∈ [0.252, 0.934] (kart (d) alt sınır çoğunluk+0.10 = 0.252 (boru hattı) · üst: kart (b): Yıldırım 2024 tam veri BERT F1 0.934 (görülmemiş → İNCELE)) |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_ttc4900/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_ttc4900/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_ttc4900/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
