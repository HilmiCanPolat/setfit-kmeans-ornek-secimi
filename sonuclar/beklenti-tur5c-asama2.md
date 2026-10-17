# Beklenti Kapısı — kuyruk `tur5c` aşama 2 → **GEÇTİ**
*2026-10-05 08:28* · metrik `val_accuracy` (max) · beklenti: `tur5c.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_kmeanstam_cr | 2 | 0.9068 | 0.9142, 0.8994 | 44.5 |
| onucus_kmeanstam_trec | 2 | 0.8209 | 0.8116, 0.8302 | 74.8 |
| onucus_kmeanstam_agnews | 2 | 0.855 | 0.84, 0.87 | 236.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | aralik | onucus_kmeanstam_cr: ort 0.9068 ∈ [0.8198, 0.962] (alt: H11 Bütçe: kmeans s10–19 min 0.8698 − 5 puan; ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.9320 (kmeans_cr s5) + 3 puan) |
| 🟢 OK | aralik | onucus_kmeanstam_trec: ort 0.8209 ∈ [0.7373, 0.8882] (alt: H11 Bütçe: kmeans s10–19 min 0.7873 − 5 puan; ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8582 (rastgele_taze_trec s19) + 3 puan) |
| 🟢 OK | aralik | onucus_kmeanstam_agnews: ort 0.855 ∈ [0.793, 0.906] (alt: H11 Bütçe: kmeans s10–19 min 0.8430 − 5 puan; ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8760 (kmeans_agnews s14) + 3 puan) |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s10 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s11 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s11 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s10 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s11 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s10 secim_sure_sn=0.413 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s11 secim_sure_sn=0.599 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s10 secim_sure_sn=0.763 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s11 secim_sure_sn=2.441 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s10 secim_sure_sn=1.523 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s11 secim_sure_sn=1.644 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s10 egitim_sure_sn=23.97 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_cr/s11 egitim_sure_sn=27.04 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s10 egitim_sure_sn=52.72 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_trec/s11 egitim_sure_sn=51.57 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s10 egitim_sure_sn=145.3 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstam_agnews/s11 egitim_sure_sn=139 ∈ [1,374.4] |
