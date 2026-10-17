# Beklenti Kapısı — kuyruk `tur3c` aşama 2 → **GEÇTİ**
*2026-10-04 20:23* · metrik `val_accuracy` (max) · beklenti: `tur3c.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_kmeanstemiz_sst2 | 2 | 0.8853 | 0.8865, 0.8842 | 53.0 |
| onucus_kmeanstemiz_cr | 2 | 0.9172 | 0.9172, 0.9172 | 45.7 |
| onucus_kmeanstemiz_trec | 2 | 0.8078 | 0.8097, 0.806 | 70.8 |
| onucus_kmeanstemiz_agnews | 2 | 0.8725 | 0.869, 0.876 | 211.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | onucus_kmeanstemiz_sst2: ort 0.8853 ∈ [0.8204, 0.9348] (alt: H08 Bütçe: kmeans s10–19 min 0.8704 − 5 puan (beklenen zarar ≤ 1 puan); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.9048 (temiz10_sst2 s8) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_kmeanstemiz_cr: ort 0.9172 ∈ [0.8198, 0.962] (alt: H08 Bütçe: kmeans s10–19 min 0.8698 − 5 puan (beklenen zarar ≤ 1 puan); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.932 (kmeans_cr s5) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_kmeanstemiz_trec: ort 0.8078 ∈ [0.7373, 0.8882] (alt: H08 Bütçe: kmeans s10–19 min 0.7873 − 5 puan (beklenen zarar ≤ 1 puan); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.8582 (rastgele_taze_trec s19) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_kmeanstemiz_agnews: ort 0.8725 ∈ [0.793, 0.906] (alt: H08 Bütçe: kmeans s10–19 min 0.843 − 5 puan (beklenen zarar ≤ 1 puan); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.876 (kmeans_agnews s14) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s15 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s10 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s15 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s10 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s11 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s11 max_vram_mb=2135 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s12 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s15 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s15 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s12 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s10 egitim_sure_sn=24.57 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s15 egitim_sure_sn=27.51 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s10 egitim_sure_sn=28.17 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s15 egitim_sure_sn=26.67 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s10 egitim_sure_sn=52.38 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s11 egitim_sure_sn=52.48 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s11 egitim_sure_sn=104.4 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s12 egitim_sure_sn=130.8 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s10 secim_sure_sn=0.402 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_sst2/s15 secim_sure_sn=0.38 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s10 secim_sure_sn=0.311 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_cr/s15 secim_sure_sn=0.404 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s10 secim_sure_sn=0.431 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_trec/s11 secim_sure_sn=0.451 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s11 secim_sure_sn=0.709 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeanstemiz_agnews/s12 secim_sure_sn=0.746 ∈ [0,120] |
