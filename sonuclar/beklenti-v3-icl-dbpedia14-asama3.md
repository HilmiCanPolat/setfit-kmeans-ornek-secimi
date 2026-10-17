# Beklenti Kapısı — kuyruk `v3-icl-dbpedia14` aşama 3 → **GEÇTİ**
*2026-10-17 09:53* · metrik `val_accuracy` (max) · beklenti: `v3-icl-dbpedia14.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| icl_kmeans_dbpedia14 | 10 | 0.973 | 0.982, 0.972, 0.968, 0.974, 0.97, 0.982, 0.96, 0.978, 0.972, 0.972 | 2271.6 |
| icl_typiclust_dbpedia14 | 10 | 0.9754 | 0.978, 0.96, 0.976, 0.98, 0.982, 0.982, 0.972, 0.976, 0.98, 0.968 | 1997.7 |
| icl_kcenter_dbpedia14 | 10 | 0.9616 | 0.95, 0.954, 0.954, 0.968, 0.972, 0.976, 0.964, 0.97, 0.962, 0.946 | 1699.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |
| 🟢 OK | farkli_seedler_farkli | icl_kmeans_dbpedia14: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | icl_typiclust_dbpedia14: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | icl_kcenter_dbpedia14: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | icl_kmeans_dbpedia14: ort 0.973 ∈ [0.171, 0.99] (kart (d) alt sınır çoğunluk+0.10 = 0.171 (boru hattı) · üst: kart (b): [ÖNERİ, kaynak yok] 0.990 (görülmemiş → İNCELE)) |
| 🟢 OK | aralik | icl_typiclust_dbpedia14: ort 0.9754 ∈ [0.171, 0.99] (kart (d) alt sınır çoğunluk+0.10 = 0.171 (boru hattı) · üst: kart (b): [ÖNERİ, kaynak yok] 0.990 (görülmemiş → İNCELE)) |
| 🟢 OK | aralik | icl_kcenter_dbpedia14: ort 0.9616 ∈ [0.171, 0.99] (kart (d) alt sınır çoğunluk+0.10 = 0.171 (boru hattı) · üst: kart (b): [ÖNERİ, kaynak yok] 0.990 (görülmemiş → İNCELE)) |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kmeans_dbpedia14/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_typiclust_dbpedia14/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s0 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s1 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s2 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s3 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s4 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s5 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s7 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s6 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s8 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
| 🟢 OK | ikincil_aralik | icl_kcenter_dbpedia14/s9 tek_degisken_yerel_ok=1 ∈ [1.0,1.0] |
