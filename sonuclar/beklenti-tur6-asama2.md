# Beklenti Kapısı — kuyruk `tur6` aşama 2 → **GEÇTİ**
*2026-10-06 00:09* · metrik `val_accuracy` (max) · beklenti: `tur6.beklenti.json` · 4 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_typiclust_cr | 1 | 0.9201 | 0.9201 | 39.7 |
| onucus_kcenter_cr | 1 | 0.8787 | 0.8787 | 50.3 |
| onucus_typiclust_agnews | 1 | 0.837 | 0.837 | 219.6 |
| onucus_kcenter_agnews | 1 | 0.726 | 0.726 | 219.0 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 4 başarılı koşum (en az 4) |
| 🟢 OK | aralik | onucus_typiclust_cr: ort 0.9201 ∈ [0.8169, 0.962] (alt: H17 Bütçe: tek koşum ≥ min(K0, kmeans, tipik8 s10–19 min) − 5 puan; ust: tek-koşum sızıntı tavanı maks 0.9320 (kmeans_cr s5) + 3 puan (n=1: ortalama = tek koşum)) |
| 🟢 OK | aralik | onucus_typiclust_agnews: ort 0.837 ∈ [0.705, 0.906] (alt: H17 Bütçe: tek koşum ≥ min(K0, kmeans, tipik8 s10–19 min) − 5 puan; ust: tek-koşum sızıntı tavanı maks 0.8760 (kmeans_agnews s14) + 3 puan (n=1: ortalama = tek koşum)) |
| 🟢 OK | aralik | onucus_kcenter_cr: ort 0.8787 ∈ [0.7169, 0.962] (alt: H18 Bütçe: tek koşum ≥ max(çoğunluk oranı, K0 s10–19 min − 15 puan) (k-center beklenen zararı −6/−8, 2× pay); ust: tek-koşum sızıntı tavanı maks 0.9320 (kmeans_cr s5) + 3 puan (n=1: ortalama = tek koşum)) |
| 🟢 OK | aralik | onucus_kcenter_agnews: ort 0.726 ∈ [0.605, 0.906] (alt: H18 Bütçe: tek koşum ≥ max(çoğunluk oranı, K0 s10–19 min − 15 puan) (k-center beklenen zararı −6/−8, 2× pay); ust: tek-koşum sızıntı tavanı maks 0.8760 (kmeans_agnews s14) + 3 puan (n=1: ortalama = tek koşum)) |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 max_vram_mb=2119 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 n_shot=8 ∈ [8,8] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 secim_sure_sn=0.5 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 secim_sure_sn=0.217 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 secim_sure_sn=0.784 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 secim_sure_sn=0.431 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_cr/s10 egitim_sure_sn=20.53 ∈ [1,468.0] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_cr/s10 egitim_sure_sn=31.84 ∈ [1,468.0] |
| 🟢 OK | ikincil_aralik | onucus_typiclust_agnews/s10 egitim_sure_sn=125.6 ∈ [1,468.0] |
| 🟢 OK | ikincil_aralik | onucus_kcenter_agnews/s10 egitim_sure_sn=124.9 ∈ [1,468.0] |
