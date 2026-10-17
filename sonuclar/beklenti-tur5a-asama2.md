# Beklenti Kapısı — kuyruk `tur5a` aşama 2 → **GEÇTİ**
*2026-10-05 03:32* · metrik `val_accuracy` (max) · beklenti: `tur5a.beklenti.json` · 2 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_rastgele_n16_agnews | 1 | 0.864 | 0.864 | 400.2 |
| onucus_kmeans_n16_agnews | 1 | 0.88 | 0.88 | 381.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 2 başarılı koşum (en az 2) |
| 🟢 OK | aralik | onucus_rastgele_n16_agnews: ort 0.864 ∈ [0.675, 0.906] (alt: H14 Bütçe: K0 s10–19 min 0.7550 − 8 puan (N=16); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8760 (kmeans_agnews s14) + 3 puan) |
| 🟢 OK | aralik | onucus_kmeans_n16_agnews: ort 0.88 ∈ [0.675, 0.906] (alt: H14 Bütçe: K0 s10–19 min 0.7550 − 8 puan (N=16); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8760 (kmeans_agnews s14) + 3 puan) |
| 🟢 OK | ikincil_aralik | onucus_rastgele_n16_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_n16_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_n16_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_n16_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_n16_agnews/s10 max_vram_mb=2206 ∈ [100,3500] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_n16_agnews/s10 max_vram_mb=2118 ∈ [100,3500] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_n16_agnews/s10 n_shot=16 ∈ [16,16] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_n16_agnews/s10 n_shot=16 ∈ [16,16] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_n16_agnews/s10 govde_adim=160 ∈ [160,160] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_n16_agnews/s10 govde_adim=160 ∈ [160,160] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_n16_agnews/s10 egitim_sure_sn=307 ∈ [1,1032.85] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_n16_agnews/s10 egitim_sure_sn=287.6 ∈ [1,1032.85] |
