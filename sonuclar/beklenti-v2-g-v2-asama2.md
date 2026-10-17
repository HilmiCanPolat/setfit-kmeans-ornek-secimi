# Beklenti Kapısı — kuyruk `v2-g-v2` aşama 2 → **GEÇTİ**
*2026-10-13 01:16* · metrik `val_accuracy` (max) · beklenti: `v2-g-v2.beklenti.json` · 10 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| bge_baseline_banking77 | 1 | 0.7748 | 0.7748 | 381.1 |
| bge_kmeans_banking77 | 1 | 0.8178 | 0.8178 | 389.5 |
| bge_baseline_dbpedia14 | 1 | 0.956 | 0.956 | 195.3 |
| bge_kmeans_dbpedia14 | 1 | 0.967 | 0.967 | 244.1 |
| e5_baseline_banking77 | 1 | 0.7347 | 0.7347 | 395.3 |
| e5_kmeans_banking77 | 1 | 0.8058 | 0.8058 | 398.1 |
| e5_baseline_dbpedia14 | 1 | 0.977 | 0.977 | 199.7 |
| e5_kmeans_dbpedia14 | 1 | 0.975 | 0.975 | 246.5 |
| mminilm_baseline_ttc4900 | 1 | 0.7025 | 0.7025 | 123.1 |
| mminilm_kmeans_ttc4900 | 1 | 0.7741 | 0.7741 | 125.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 10 başarılı koşum (en az 10) |
| 🟢 OK | aralik | bge_baseline_banking77: ort 0.7748 ∈ [0.069, 0.9057] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0190 + 0.05); üst v2-plan §3 KIRMIZI 0.9057 → DUR) |
| 🟢 OK | aralik | bge_kmeans_banking77: ort 0.8178 ∈ [0.069, 0.9057] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0190 + 0.05); üst v2-plan §3 KIRMIZI 0.9057 → DUR) |
| 🟢 OK | yon_vs | bge_kmeans_banking77 vs bge_baseline_banking77: yönlü fark +0.04304, beklenen + (en az -0.0172) |
| 🟢 OK | tavan | bge_kmeans_banking77 vs bge_baseline_banking77: kazanç +0.04304 ≤ tavan 0.0822  |
| 🟢 OK | aralik | bge_baseline_dbpedia14: ort 0.956 ∈ [0.122, 0.99] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0720 + 0.05); üst v2-plan §3 KIRMIZI 0.99 → DUR) |
| 🟢 OK | aralik | bge_kmeans_dbpedia14: ort 0.967 ∈ [0.122, 0.99] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0720 + 0.05); üst v2-plan §3 KIRMIZI 0.99 → DUR) |
| 🟢 OK | yon_vs | bge_kmeans_dbpedia14 vs bge_baseline_dbpedia14: yönlü fark +0.011, beklenen + (en az -0.02) |
| 🟢 OK | tavan | bge_kmeans_dbpedia14 vs bge_baseline_dbpedia14: kazanç +0.011 ≤ tavan 0.08  |
| 🟢 OK | aralik | e5_baseline_banking77: ort 0.7347 ∈ [0.069, 0.9057] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0190 + 0.05); üst v2-plan §3 KIRMIZI 0.9057 → DUR) |
| 🟢 OK | aralik | e5_kmeans_banking77: ort 0.8058 ∈ [0.069, 0.9057] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0190 + 0.05); üst v2-plan §3 KIRMIZI 0.9057 → DUR) |
| 🟢 OK | yon_vs | e5_kmeans_banking77 vs e5_baseline_banking77: yönlü fark +0.07107, beklenen + (en az -0.0172) |
| 🟢 OK | tavan | e5_kmeans_banking77 vs e5_baseline_banking77: kazanç +0.07107 ≤ tavan 0.0822  |
| 🟢 OK | aralik | e5_baseline_dbpedia14: ort 0.977 ∈ [0.122, 0.99] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0720 + 0.05); üst v2-plan §3 KIRMIZI 0.99 → DUR) |
| 🟢 OK | aralik | e5_kmeans_dbpedia14: ort 0.975 ∈ [0.122, 0.99] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.0720 + 0.05); üst v2-plan §3 KIRMIZI 0.99 → DUR) |
| 🟢 OK | yon_vs | e5_kmeans_dbpedia14 vs e5_baseline_dbpedia14: yönlü fark -0.002, beklenen + (en az -0.02) |
| 🟢 OK | tavan | e5_kmeans_dbpedia14 vs e5_baseline_dbpedia14: kazanç -0.002 ≤ tavan 0.08  |
| 🟢 OK | aralik | mminilm_baseline_ttc4900: ort 0.7025 ∈ [0.2015, 0.97] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.1515 + 0.05); üst v2-plan §3 KIRMIZI 0.97 → DUR) |
| 🟢 OK | aralik | mminilm_kmeans_ttc4900: ort 0.7741 ∈ [0.2015, 0.97] (tek seed (s0): alt H21 kural 0a (çoğunluk 0.1515 + 0.05); üst v2-plan §3 KIRMIZI 0.97 → DUR) |
| 🟢 OK | yon_vs | mminilm_kmeans_ttc4900 vs mminilm_baseline_ttc4900: yönlü fark +0.07163, beklenen + (en az -0.14) |
| 🟢 OK | tavan | mminilm_kmeans_ttc4900 vs mminilm_baseline_ttc4900: kazanç +0.07163 ≤ tavan 0.19  |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 val_tek_sinif_orani=0.02503 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 val_tek_sinif_orani=0.02503 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 val_tek_sinif_orani=0.08 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 val_tek_sinif_orani=0.075 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 val_tek_sinif_orani=0.03303 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 val_tek_sinif_orani=0.02603 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 val_tek_sinif_orani=0.074 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 val_tek_sinif_orani=0.075 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 val_tek_sinif_orani=0.2562 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 val_tek_sinif_orani=0.2204 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 secim_sure_sn=0.126 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 secim_sure_sn=0.744 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 secim_sure_sn=0.547 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 secim_sure_sn=1.741 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 secim_sure_sn=0.125 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 secim_sure_sn=0.622 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 secim_sure_sn=0.526 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 secim_sure_sn=1.905 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 secim_sure_sn=0.019 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 secim_sure_sn=0.328 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 max_vram_mb=664.3 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 max_vram_mb=663.3 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 max_vram_mb=675.1 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 max_vram_mb=750.6 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 max_vram_mb=660.1 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 max_vram_mb=665 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 max_vram_mb=673.8 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 max_vram_mb=748.3 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 max_vram_mb=2285 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 max_vram_mb=2285 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | bge_baseline_banking77/s0 egitim_sure_sn=361 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | bge_kmeans_banking77/s0 egitim_sure_sn=369.4 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | bge_baseline_dbpedia14/s0 egitim_sure_sn=158.6 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | bge_kmeans_dbpedia14/s0 egitim_sure_sn=206.4 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | e5_baseline_banking77/s0 egitim_sure_sn=375.8 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | e5_kmeans_banking77/s0 egitim_sure_sn=377.7 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | e5_baseline_dbpedia14/s0 egitim_sure_sn=162.9 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | e5_kmeans_dbpedia14/s0 egitim_sure_sn=208.3 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | mminilm_baseline_ttc4900/s0 egitim_sure_sn=98.01 ∈ [1,805.7] |
| 🟢 OK | ikincil_aralik | mminilm_kmeans_ttc4900/s0 egitim_sure_sn=98.69 ∈ [1,805.7] |
