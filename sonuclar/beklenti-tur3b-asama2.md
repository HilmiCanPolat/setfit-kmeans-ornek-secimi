# Beklenti Kapısı — kuyruk `tur3b` aşama 2 → **GEÇTİ**
*2026-10-04 19:00* · metrik `val_accuracy` (max) · beklenti: `tur3b.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_belirsiz4_sst2 | 2 | 0.8859 | 0.8739, 0.8979 | 59.1 |
| onucus_belirsiz4_cr | 2 | 0.8802 | 0.8905, 0.8698 | 48.0 |
| onucus_belirsiz4_trec | 2 | 0.8116 | 0.8246, 0.7985 | 75.4 |
| onucus_belirsiz4_agnews | 2 | 0.851 | 0.857, 0.845 | 190.8 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | onucus_belirsiz4_sst2: ort 0.8859 ∈ [0.7309, 0.9348] (alt: H09 Bütçe: R20 min 0.8509 − 12 puan (beklenen zararı kapsar: rastgelede en büyük tek-küme çöküşü −11.7, CR s8; belirsizlik böyle kümeleri sistematik üretebilir); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.9048 (temiz10_sst2 s8) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_belirsiz4_cr: ort 0.8802 ∈ [0.6581, 0.962] (alt: H09 Bütçe: R20 min 0.7781 − 12 puan (beklenen zararı kapsar: rastgelede en büyük tek-küme çöküşü −11.7, CR s8; belirsizlik böyle kümeleri sistematik üretebilir); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.932 (kmeans_cr s5) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_belirsiz4_trec: ort 0.8116 ∈ [0.5871, 0.8882] (alt: H09 Bütçe: R20 min 0.7071 − 12 puan (beklenen zararı kapsar: rastgelede en büyük tek-küme çöküşü −11.7, CR s8; belirsizlik böyle kümeleri sistematik üretebilir); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.8582 (rastgele_taze_trec s19) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | aralik | onucus_belirsiz4_agnews: ort 0.851 ∈ [0.635, 0.906] (alt: H09 Bütçe: R20 min 0.755 − 12 puan (beklenen zararı kapsar: rastgelede en büyük tek-küme çöküşü −11.7, CR s8; belirsizlik böyle kümeleri sistematik üretebilir); ust: tek-koşum sızıntı tavanı: o verideki tüm geçerli koşumların max'ı 0.876 (kmeans_agnews s14) + 3 puan (n=2 ortalama; tek koşum _tek_kosum'da)) |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s10 max_vram_mb=2114 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s11 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s10 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s11 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s11 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s10 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s11 max_vram_mb=2129 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s10 egitim_sure_sn=32.95 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s11 egitim_sure_sn=32.08 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s10 egitim_sure_sn=28.03 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s11 egitim_sure_sn=31.98 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s10 egitim_sure_sn=64.69 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s11 egitim_sure_sn=50.65 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s10 egitim_sure_sn=108.5 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s11 egitim_sure_sn=84.65 ∈ [1,413.1] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s10 secim_sure_sn=0.095 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_sst2/s11 secim_sure_sn=0.079 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s10 secim_sure_sn=0.057 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_cr/s11 secim_sure_sn=0.057 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s10 secim_sure_sn=0.085 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_trec/s11 secim_sure_sn=0.086 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s10 secim_sure_sn=3.268 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_belirsiz4_agnews/s11 secim_sure_sn=3.226 ∈ [0,120] |
