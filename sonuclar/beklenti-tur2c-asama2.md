# Beklenti Kapısı — kuyruk `tur2c` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-04 16:27* · metrik `val_accuracy` (max) · beklenti: `tur2c.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_vekil8min_sst2 | 2 | 0.8303 | 0.7982, 0.8624 | 57.8 |
| onucus_vekil8min_cr | 2 | 0.8698 | 0.8609, 0.8787 | 46.5 |
| onucus_vekil8min_trec | 2 | 0.7034 | 0.6828, 0.7239 | 71.1 |
| onucus_vekil8min_agnews | 2 | 0.828 | 0.815, 0.841 | 212.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | onucus_vekil8min_sst2: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_vekil8min_cr: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_vekil8min_trec: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_vekil8min_agnews: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | onucus_vekil8min_sst2: ort 0.8303 ∈ [0.803, 0.9348] (alt: H06 Bütçe satırı (baseline min − 5; CR'de şans 0.736); ust (tek-koşum): max(vekil8 maks 0.9014, R20 maks 0.9048) + 3.0 (H06: D_v < −3.0)) |
| 🟢 OK | aralik | onucus_vekil8min_cr: ort 0.8698 ∈ [0.736, 0.959] (alt: H06 Bütçe satırı (baseline min − 5; CR'de şans 0.736); ust (tek-koşum): max(vekil8 maks 0.926, R20 maks 0.929) + 3.0 (H06: D_v < −3.0)) |
| 🔴 İHLAL | aralik | onucus_vekil8min_trec: ort 0.7034 ∉ [0.709, 0.8882] (alt: H06 Bütçe satırı (baseline min − 5; CR'de şans 0.736); ust (tek-koşum): max(vekil8 maks 0.834, R20 maks 0.8582) + 3.0 (H06)) |
| 🟢 OK | aralik | onucus_vekil8min_agnews: ort 0.828 ∈ [0.753, 0.901] (alt: H06 Bütçe satırı (baseline min − 5; CR'de şans 0.736); ust (tek-koşum): max(vekil8 maks 0.871, R20 maks 0.859) + 3.0 (H06)) |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s0 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s1 max_vram_mb=2111 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s1 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s1 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s1 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s0 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s1 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s1 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s1 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s1 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s0 egitim_sure_sn=29.4 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s0 egitim_sure_sn=27 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s0 egitim_sure_sn=53.67 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s0 egitim_sure_sn=124.5 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s1 egitim_sure_sn=32.16 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s1 egitim_sure_sn=29.88 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s1 egitim_sure_sn=52.24 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s1 egitim_sure_sn=104 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s0 secim_sure_sn=0.17 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s0 secim_sure_sn=0.153 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s0 secim_sure_sn=0.27 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s0 secim_sure_sn=7.224 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_sst2/s1 secim_sure_sn=0.169 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_cr/s1 secim_sure_sn=0.148 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_trec/s1 secim_sure_sn=0.263 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8min_agnews/s1 secim_sure_sn=7.339 ∈ [0,120] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
