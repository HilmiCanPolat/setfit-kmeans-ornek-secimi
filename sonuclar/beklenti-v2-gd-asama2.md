# Beklenti Kapısı — kuyruk `v2-gd` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-13 00:29* · metrik `val_accuracy` (max) · beklenti: `v2-gd.beklenti.json` · 7 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_bge_baseline_banking77 | 1 | 0.7748 | 0.7748 | 379.1 |
| onucus_bge_baseline_emotion | 1 | 0.379 | 0.379 | 47.4 |
| onucus_bge_baseline_dbpedia14 | 1 | 0.956 | 0.956 | 194.2 |
| onucus_e5_baseline_banking77 | 1 | 0.7347 | 0.7347 | 395.2 |
| onucus_e5_baseline_emotion | 1 | 0.353 | 0.353 | 48.9 |
| onucus_e5_baseline_dbpedia14 | 1 | 0.977 | 0.977 | 200.1 |
| onucus_mminilm_baseline_ttc4900 | 1 | 0.7025 | 0.7025 | 122.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 7 başarılı koşum (en az 7) |
| 🟢 OK | aralik | onucus_bge_baseline_banking77: ort 0.7748 ∈ [0.069, 0.9057] (alt: H21 kart kural 0a (val < çoğunluk 0.0190 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.9057 → DUR) |
| 🔴 İHLAL | aralik | onucus_bge_baseline_emotion: ort 0.379 ∉ [0.402, 0.926] (alt: H21 kart kural 0a (val < çoğunluk 0.3520 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.926 → DUR) |
| 🟢 OK | aralik | onucus_bge_baseline_dbpedia14: ort 0.956 ∈ [0.122, 0.99] (alt: H21 kart kural 0a (val < çoğunluk 0.0720 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.99 → DUR) |
| 🟢 OK | aralik | onucus_e5_baseline_banking77: ort 0.7347 ∈ [0.069, 0.9057] (alt: H21 kart kural 0a (val < çoğunluk 0.0190 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.9057 → DUR) |
| 🔴 İHLAL | aralik | onucus_e5_baseline_emotion: ort 0.353 ∉ [0.402, 0.926] (alt: H21 kart kural 0a (val < çoğunluk 0.3520 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.926 → DUR) |
| 🟢 OK | aralik | onucus_e5_baseline_dbpedia14: ort 0.977 ∈ [0.122, 0.99] (alt: H21 kart kural 0a (val < çoğunluk 0.0720 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.99 → DUR) |
| 🟢 OK | aralik | onucus_mminilm_baseline_ttc4900: ort 0.7025 ∈ [0.2015, 0.97] (alt: H21 kart kural 0a (val < çoğunluk 0.1515 + 0.05 → gövde-veri uyumsuz, hücre v2-g'ye girmez); üst: v2-plan §3 tek koşum KIRMIZI sızıntı tavanı 0.97 → DUR) |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 num_iterations=20 ∈ [20,20] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 val_tek_sinif_orani=0.02503 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 val_tek_sinif_orani=0.253 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 val_tek_sinif_orani=0.08 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 val_tek_sinif_orani=0.03303 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 val_tek_sinif_orani=0.34 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 val_tek_sinif_orani=0.074 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 val_tek_sinif_orani=0.2562 ∈ [0.0,0.9] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 secim_sure_sn=0.124 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 secim_sure_sn=0.016 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 secim_sure_sn=0.534 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 secim_sure_sn=0.131 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 secim_sure_sn=0.017 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 secim_sure_sn=0.526 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 secim_sure_sn=0.019 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 max_vram_mb=664.3 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 max_vram_mb=661.6 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 max_vram_mb=675.1 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 max_vram_mb=660.1 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 max_vram_mb=662.6 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 max_vram_mb=673.8 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 max_vram_mb=2285 ∈ [100,3800] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_banking77/s0 egitim_sure_sn=359.4 ∈ [1,782.2] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_emotion/s0 egitim_sure_sn=29.17 ∈ [1,782.2] |
| 🟢 OK | ikincil_aralik | onucus_bge_baseline_dbpedia14/s0 egitim_sure_sn=158 ∈ [1,782.2] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_banking77/s0 egitim_sure_sn=374.9 ∈ [1,782.2] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_emotion/s0 egitim_sure_sn=30.55 ∈ [1,782.2] |
| 🟢 OK | ikincil_aralik | onucus_e5_baseline_dbpedia14/s0 egitim_sure_sn=163.3 ∈ [1,782.2] |
| 🟢 OK | ikincil_aralik | onucus_mminilm_baseline_ttc4900/s0 egitim_sure_sn=97.89 ∈ [1,782.2] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
