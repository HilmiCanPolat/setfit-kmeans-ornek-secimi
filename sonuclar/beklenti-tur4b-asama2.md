# Beklenti Kapısı — kuyruk `tur4b` aşama 2 → **GEÇTİ**
*2026-10-04 22:17* · metrik `val_accuracy` (max) · beklenti: `tur4b.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_minilm_rastgele_sst2 | 1 | 0.7328 | 0.7328 | 21.9 |
| onucus_minilm_kmeans_sst2 | 1 | 0.7408 | 0.7408 | 22.2 |
| onucus_minilm_rastgele_cr | 1 | 0.7396 | 0.7396 | 20.3 |
| onucus_minilm_kmeans_cr | 1 | 0.7544 | 0.7544 | 20.7 |
| onucus_minilm_rastgele_trec | 1 | 0.7892 | 0.7892 | 29.7 |
| onucus_minilm_kmeans_trec | 1 | 0.8116 | 0.8116 | 28.9 |
| onucus_minilm_rastgele_agnews | 1 | 0.836 | 0.836 | 43.4 |
| onucus_minilm_kmeans_agnews | 1 | 0.855 | 0.855 | 55.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | onucus_minilm_rastgele_sst2: ort 0.7328 ∈ [0.7009, 0.9348] (alt: H13 Bütçe: max(K0 s10–19 min 0.8509 − 15 puan; çoğunluk 0.5092 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.9048 (temiz10_sst2 s8) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_kmeans_sst2: ort 0.7408 ∈ [0.7009, 0.9348] (alt: H13 Bütçe: max(K0 s10–19 min 0.8509 − 15 puan; çoğunluk 0.5092 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.9048 (temiz10_sst2 s8) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_rastgele_cr: ort 0.7396 ∈ [0.7361, 0.962] (alt: H13 Bütçe: max(K0 s10–19 min 0.8669 − 15 puan; çoğunluk 0.6361 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.9320 (kmeans_cr s5) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_kmeans_cr: ort 0.7544 ∈ [0.7361, 0.962] (alt: H13 Bütçe: max(K0 s10–19 min 0.8669 − 15 puan; çoğunluk 0.6361 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.9320 (kmeans_cr s5) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_rastgele_trec: ort 0.7892 ∈ [0.5571, 0.8882] (alt: H13 Bütçe: max(K0 s10–19 min 0.7071 − 15 puan; çoğunluk 0.2313 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8582 (rastgele_taze_trec s19) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_kmeans_trec: ort 0.8116 ∈ [0.5571, 0.8882] (alt: H13 Bütçe: max(K0 s10–19 min 0.7071 − 15 puan; çoğunluk 0.2313 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8582 (rastgele_taze_trec s19) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_rastgele_agnews: ort 0.836 ∈ [0.605, 0.906] (alt: H13 Bütçe: max(K0 s10–19 min 0.7550 − 15 puan; çoğunluk 0.2500 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8760 (kmeans_agnews s14) + 3 puan) |
| 🟢 OK | aralik | onucus_minilm_kmeans_agnews: ort 0.855 ∈ [0.605, 0.906] (alt: H13 Bütçe: max(K0 s10–19 min 0.7550 − 15 puan; çoğunluk 0.2500 + 10 puan) (daha zayıf gövde, kapısız; Tunstall 2022 T5 yönü −2); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların maks'ı 0.8760 (kmeans_agnews s14) + 3 puan) |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_sst2/s10 max_vram_mb=453.1 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_sst2/s10 max_vram_mb=457.6 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_cr/s10 max_vram_mb=449 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_cr/s10 max_vram_mb=451.7 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_trec/s10 max_vram_mb=452.6 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_trec/s10 max_vram_mb=449.1 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_agnews/s10 max_vram_mb=453.3 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_agnews/s10 max_vram_mb=493 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_sst2/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_sst2/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_sst2/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_sst2/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_cr/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_cr/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_trec/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_trec/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_agnews/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_agnews/s10 param_sayisi=2.271e+07 ∈ [22000000.0,23500000.0] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_sst2/s10 egitim_sure_sn=5.67 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_sst2/s10 egitim_sure_sn=5.34 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_cr/s10 egitim_sure_sn=5.49 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_cr/s10 egitim_sure_sn=5.67 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_trec/s10 egitim_sure_sn=15.14 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_trec/s10 egitim_sure_sn=13.78 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_rastgele_agnews/s10 egitim_sure_sn=16.57 ∈ [1,413.14] |
| 🟢 OK | ikincil_aralik | onucus_minilm_kmeans_agnews/s10 egitim_sure_sn=28.31 ∈ [1,413.14] |
