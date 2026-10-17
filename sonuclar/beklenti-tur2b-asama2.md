# Beklenti Kapısı — kuyruk `tur2b` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-04 14:26* · metrik `val_accuracy` (max) · beklenti: `tur2b.beklenti.json` · 10 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_kmeansrast_cr | 2 | 0.8609 | 0.8609, 0.8609 | 47.9 |
| onucus_kmeansrast_trec | 2 | 0.764 | 0.7463, 0.7817 | 72.6 |
| onucus_kmeansrast_agnews | 2 | 0.8515 | 0.85, 0.853 | 236.2 |
| onucus_temizrast10_cr | 2 | 0.8994 | 0.9083, 0.8905 | 63.3 |
| onucus_temizrast10_agnews | 2 | 0.8305 | 0.842, 0.819 | 212.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🔴 İHLAL | farkli_seedler_farkli | onucus_kmeansrast_cr: 2 seed bit-bit aynı → seed bağlanmamış |
| 🟢 OK | farkli_seedler_farkli | onucus_kmeansrast_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_kmeansrast_agnews: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_temizrast10_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_temizrast10_agnews: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 10 başarılı koşum (en az 10) |
| 🟢 OK | aralik | onucus_kmeansrast_cr: ort 0.8609 ∈ [0.817, 0.952] (alt: H04 Bütçe satırı (K0 min − 5 puan); ust (tek-koşum sızıntı yakalayıcı, ortalama tavanı değil): max(kmeans s0–9 maks 0.932, R20 maks 0.929) + 2.0 puan (H04: A_v > +2.0)) |
| 🟢 OK | aralik | onucus_kmeansrast_trec: ort 0.764 ∈ [0.657, 0.8782] (alt: H04 Bütçe satırı (K0 min − 5 puan); ust (tek-koşum sızıntı yakalayıcı, ortalama tavanı değil): max(kmeans s0–9 maks 0.8433, R20 maks 0.8582) + 2.0 puan (H04: A_v > +2.0)) |
| 🟢 OK | aralik | onucus_kmeansrast_agnews: ort 0.8515 ∈ [0.705, 0.893] (alt: H04 Bütçe satırı (K0 min − 5 puan); ust (tek-koşum sızıntı yakalayıcı, ortalama tavanı değil): max(kmeans s0–9 maks 0.873, R20 maks 0.859) + 2.0 puan (H04: A_v > +2.0)) |
| 🟢 OK | aralik | onucus_temizrast10_cr: ort 0.8994 ∈ [0.736, 0.959] (alt: H05 Bütçe satırı (baseline min − 5 puan; CR'de şans 0.736 > 0.728); ust (tek-koşum): max(temiz10 maks 0.9142, R20 maks 0.929) + 3.0 puan (H05: B_v < −3.0)) |
| 🟢 OK | aralik | onucus_temizrast10_agnews: ort 0.8305 ∈ [0.753, 0.895] (alt: H05 Bütçe satırı (baseline min − 5 puan; CR'de şans 0.736 > 0.728); ust (tek-koşum): max(temiz10 maks 0.865, R20 maks 0.859) + 3.0 puan (H05: B_v < −3.0)) |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s10 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s10 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s10 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s11 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s11 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s11 max_vram_mb=2123 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s0 max_vram_mb=2141 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s0 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s1 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s1 max_vram_mb=2129 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s1 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s1 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s10 egitim_sure_sn=32.88 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s10 egitim_sure_sn=59.47 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s10 egitim_sure_sn=167.3 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s11 egitim_sure_sn=26.27 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s11 egitim_sure_sn=50.27 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s11 egitim_sure_sn=118.1 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s0 egitim_sure_sn=38.89 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s0 egitim_sure_sn=106.6 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s1 egitim_sure_sn=26.34 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s1 egitim_sure_sn=127.9 ∈ [1,385.6] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s10 secim_sure_sn=0.371 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s10 secim_sure_sn=0.371 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s10 secim_sure_sn=0.614 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_cr/s11 secim_sure_sn=0.367 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_trec/s11 secim_sure_sn=0.383 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeansrast_agnews/s11 secim_sure_sn=0.705 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s0 secim_sure_sn=0.047 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s0 secim_sure_sn=3.888 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_cr/s1 secim_sure_sn=0.078 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temizrast10_agnews/s1 secim_sure_sn=4.2 ∈ [0,120] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
