# Beklenti Kapısı — kuyruk `v3-icl-emotion` aşama 3 → **GEÇTİ**
*2026-10-17 09:53* · metrik `val_accuracy` (max) · beklenti: `v3-icl-emotion.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| icl_kmeans_emotion | 10 | 0.5556 | 0.567, 0.557, 0.561, 0.543, 0.567, 0.54, 0.567, 0.541, 0.567, 0.546 | 520.0 |
| icl_typiclust_emotion | 10 | 0.5525 | 0.546, 0.539, 0.552, 0.546, 0.568, 0.556, 0.571, 0.531, 0.572, 0.544 | 551.1 |
| icl_kcenter_emotion | 10 | 0.5416 | 0.555, 0.514, 0.54, 0.537, 0.537, 0.557, 0.553, 0.547, 0.54, 0.536 | 474.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |
| 🟢 OK | farkli_seedler_farkli | icl_kmeans_emotion: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | icl_typiclust_emotion: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | icl_kcenter_emotion: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | icl_kmeans_emotion: ort 0.5556 ∈ [0.448, 0.88] (kart (d) alt sınır çoğunluk+0.10 = 0.448 (boru hattı) · üst: kart (b): Mistral-7B LoRA tam veri F1 88.02 (arXiv 2512.17630 T2); KIRMIZI 0.926 Tunstall 2022 (görülmemiş → İNCELE)) |
| 🟢 OK | aralik | icl_typiclust_emotion: ort 0.5525 ∈ [0.448, 0.88] (kart (d) alt sınır çoğunluk+0.10 = 0.448 (boru hattı) · üst: kart (b): Mistral-7B LoRA tam veri F1 88.02 (arXiv 2512.17630 T2); KIRMIZI 0.926 Tunstall 2022 (görülmemiş → İNCELE)) |
| 🟢 OK | aralik | icl_kcenter_emotion: ort 0.5416 ∈ [0.448, 0.88] (kart (d) alt sınır çoğunluk+0.10 = 0.448 (boru hattı) · üst: kart (b): Mistral-7B LoRA tam veri F1 88.02 (arXiv 2512.17630 T2); KIRMIZI 0.926 Tunstall 2022 (görülmemiş → İNCELE)) |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_emotion/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_emotion/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_emotion/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
