# Beklenti Kapısı — kuyruk `tur3d` aşama 2 → **GEÇTİ**
*2026-10-04 23:20* · metrik `val_accuracy` (max) · beklenti: `tur3d.beklenti.json` · 6 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_tipik8_cr | 2 | 0.9038 | 0.8935, 0.9142 | 54.8 |
| onucus_tipik8_trec | 2 | 0.7015 | 0.7351, 0.6679 | 76.2 |
| onucus_tipik8_agnews | 2 | 0.841 | 0.839, 0.843 | 289.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 6 başarılı koşum (en az 6) |
| 🟢 OK | aralik | onucus_tipik8_cr: ort 0.9038 ∈ [0.7869, 0.962] (alt: H10 Bütçe: K0 min 0.8669 − 8 puan (beklenen zararı kapsar: PATRON TPC TREC −7…−10); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.932 (kmeans_cr s5) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_tipik8_trec: ort 0.7015 ∈ [0.6271, 0.8882] (alt: H10 Bütçe: K0 min 0.7071 − 8 puan (beklenen zararı kapsar: PATRON TPC TREC −7…−10); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.8582 (rastgele_taze_trec s19) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_tipik8_agnews: ort 0.841 ∈ [0.675, 0.906] (alt: H10 Bütçe: K0 min 0.755 − 8 puan (beklenen zararı kapsar: PATRON TPC TREC −7…−10); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.876 (kmeans_agnews s14) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s10 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s11 max_vram_mb=2119 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s10 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s11 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s10 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s11 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s10 egitim_sure_sn=30.31 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s11 egitim_sure_sn=34.54 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s10 egitim_sure_sn=54.8 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s11 egitim_sure_sn=52.72 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s10 egitim_sure_sn=198.3 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s11 egitim_sure_sn=159.9 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s10 secim_sure_sn=0.123 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_cr/s11 secim_sure_sn=0.194 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s10 secim_sure_sn=0.197 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_trec/s11 secim_sure_sn=0.149 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s10 secim_sure_sn=0.408 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_tipik8_agnews/s11 secim_sure_sn=0.82 ∈ [0,120] |
