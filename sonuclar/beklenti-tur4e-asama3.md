# Beklenti Kapısı — kuyruk `tur4e` aşama 3 → **GEÇTİ**
*2026-10-05 03:16* · metrik `val_accuracy` (max) · beklenti: `tur4e.beklenti.json` · 36 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| varayr_rastgele_cr | 6 | 0.9029 | 0.926, 0.9231, 0.8787, 0.8876, 0.9024, 0.8994 | 47.2 |
| varayr_kmeans_cr | 6 | 0.9098 | 0.9112, 0.9053, 0.9083, 0.9053, 0.9172, 0.9112 | 45.8 |
| varayr_rastgele_trec | 6 | 0.7901 | 0.8172, 0.8004, 0.7966, 0.8097, 0.7537, 0.7631 | 74.3 |
| varayr_kmeans_trec | 6 | 0.8106 | 0.8153, 0.8022, 0.7985, 0.7985, 0.8228, 0.8265 | 69.1 |
| varayr_rastgele_agnews | 6 | 0.8325 | 0.849, 0.845, 0.78, 0.799, 0.857, 0.865 | 197.6 |
| varayr_kmeans_agnews | 6 | 0.8648 | 0.869, 0.862, 0.847, 0.863, 0.875, 0.873 | 232.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 36 başarılı koşum (en az 36) |
| 🟢 OK | aralik | varayr_rastgele_cr: ort 0.9029 ∈ [0.8169, 0.924] (alt: H15 Bütçe: ebeveyn (rastgele_taze s10–19) min 0.8669 − 5 puan; ust: kesin sızıntı tavanı 0.924 (ortalamaya; tek koşum maks+3 _tek_kosum'da)) |
| 🟢 OK | aralik | varayr_kmeans_cr: ort 0.9098 ∈ [0.8198, 0.924] (alt: H15 Bütçe: ebeveyn (kmeans s10–19) min 0.8698 − 5 puan; ust: kesin sızıntı tavanı 0.924 (ortalamaya; tek koşum maks+3 _tek_kosum'da)) |
| 🟢 OK | aralik | varayr_rastgele_trec: ort 0.7901 ∈ [0.6571, 0.8882] (alt: H15 Bütçe: ebeveyn (rastgele_taze s10–19) min 0.7071 − 5 puan; ust: tek-koşum sızıntı 0.8882) |
| 🟢 OK | aralik | varayr_kmeans_trec: ort 0.8106 ∈ [0.7373, 0.8882] (alt: H15 Bütçe: ebeveyn (kmeans s10–19) min 0.7873 − 5 puan; ust: tek-koşum sızıntı 0.8882) |
| 🟢 OK | aralik | varayr_rastgele_agnews: ort 0.8325 ∈ [0.705, 0.906] (alt: H15 Bütçe: ebeveyn (rastgele_taze s10–19) min 0.7550 − 5 puan; ust: kesin sızıntı tavanı 0.938 (ortalamaya; tek koşum maks+3 _tek_kosum'da)) |
| 🟢 OK | aralik | varayr_kmeans_agnews: ort 0.8648 ∈ [0.793, 0.906] (alt: H15 Bütçe: ebeveyn (kmeans s10–19) min 0.8430 − 5 puan; ust: kesin sızıntı tavanı 0.938 (ortalamaya; tek koşum maks+3 _tek_kosum'da)) |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s210 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s111 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s211 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s112 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s212 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s210 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s111 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s211 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s112 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s212 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s210 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s111 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s211 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s112 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s212 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s210 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s111 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s211 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s112 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s212 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s210 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s111 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s211 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s112 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s212 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s110 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s210 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s111 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s211 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s112 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s212 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s110 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s210 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s111 max_vram_mb=2113 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s211 max_vram_mb=2110 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s112 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s212 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s110 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s210 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s111 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s211 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s112 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s212 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s110 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s210 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s111 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s211 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s112 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s212 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s110 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s210 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s111 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s211 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s112 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s212 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s110 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s210 max_vram_mb=2133 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s111 max_vram_mb=2132 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s211 max_vram_mb=2134 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s112 max_vram_mb=2130 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s212 max_vram_mb=2141 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s110 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s210 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s111 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s211 max_vram_mb=2132 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s112 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s212 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s110 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s210 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s111 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s211 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s112 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s212 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s110 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s210 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s111 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s211 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s112 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s212 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s110 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s210 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s111 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s211 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s112 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s212 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s110 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s210 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s111 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s211 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s112 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s212 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s110 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s210 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s111 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s211 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s112 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s212 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s110 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s210 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s111 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s211 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s112 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s212 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s110 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s210 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s111 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s211 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s112 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s212 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s110 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s210 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s111 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s211 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s112 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s212 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s110 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s210 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s111 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s211 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s112 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s212 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s110 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s210 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s111 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s211 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s112 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s212 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s110 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s210 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s111 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s211 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s112 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s212 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s110 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s210 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s111 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s211 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s112 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s212 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s110 egitim_sure_sn=26.76 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s210 egitim_sure_sn=26.49 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s111 egitim_sure_sn=32.25 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s211 egitim_sure_sn=32.15 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s112 egitim_sure_sn=29.3 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_cr/s212 egitim_sure_sn=29.24 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s110 egitim_sure_sn=28.2 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s210 egitim_sure_sn=28.08 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s111 egitim_sure_sn=30.71 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s211 egitim_sure_sn=30.25 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s112 egitim_sure_sn=24.41 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_cr/s212 egitim_sure_sn=24.68 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s110 egitim_sure_sn=62.99 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s210 egitim_sure_sn=62.28 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s111 egitim_sure_sn=54.6 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s211 egitim_sure_sn=54.92 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s112 egitim_sure_sn=52.84 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_trec/s212 egitim_sure_sn=52.49 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s110 egitim_sure_sn=52.31 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s210 egitim_sure_sn=52.1 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s111 egitim_sure_sn=50.81 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s211 egitim_sure_sn=50.95 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s112 egitim_sure_sn=50.47 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_trec/s212 egitim_sure_sn=50.47 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s110 egitim_sure_sn=95.84 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s210 egitim_sure_sn=96.13 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s111 egitim_sure_sn=120.1 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s211 egitim_sure_sn=117.4 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s112 egitim_sure_sn=100.3 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_rastgele_agnews/s212 egitim_sure_sn=100.4 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s110 egitim_sure_sn=183.3 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s210 egitim_sure_sn=178.6 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s111 egitim_sure_sn=107.2 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s211 egitim_sure_sn=105.6 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s112 egitim_sure_sn=133.2 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | varayr_kmeans_agnews/s212 egitim_sure_sn=130 ∈ [1,413.14] |

yazıldı: <WS>\sonuclar\beklenti-tur4e-asama3.md
