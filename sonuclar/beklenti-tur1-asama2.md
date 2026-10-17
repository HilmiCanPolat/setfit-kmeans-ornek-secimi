# Beklenti Kapısı — kuyruk `tur1` aşama 2 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-03 21:57* · metrik `val_accuracy` (max) · beklenti: `tur1.beklenti.json` · 16 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_temiz10_sst2 | 1 | 0.867 | 0.867 | 59.9 |
| onucus_temiz10_cr | 1 | 0.9112 | 0.9112 | 58.5 |
| onucus_temiz10_trec | 1 | 0.7612 | 0.7612 | 72.4 |
| onucus_temiz10_agnews | 1 | 0.865 | 0.865 | 195.7 |
| onucus_vekil8_sst2 | 1 | 0.8956 | 0.8956 | 53.9 |
| onucus_vekil8_cr | 1 | 0.9142 | 0.9142 | 46.7 |
| onucus_vekil8_trec | 1 | 0.7948 | 0.7948 | 75.5 |
| onucus_vekil8_agnews | 1 | 0.831 | 0.831 | 214.9 |
| onucus_kmeans_sst2 | 1 | 0.9002 | 0.9002 | 54.6 |
| onucus_kmeans_cr | 1 | 0.9024 | 0.9024 | 38.1 |
| onucus_kmeans_trec | 1 | 0.7948 | 0.7948 | 82.5 |
| onucus_kmeans_agnews | 1 | 0.869 | 0.869 | 285.5 |
| onucus_rastgele_taze_sst2 | 1 | 0.9002 | 0.9002 | 54.6 |
| onucus_rastgele_taze_cr | 1 | 0.929 | 0.929 | 43.6 |
| onucus_rastgele_taze_trec | 1 | 0.806 | 0.806 | 81.8 |
| onucus_rastgele_taze_agnews | 1 | 0.848 | 0.848 | 190.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🔴 İHLAL | kollar_farkli | plasebo kol: [('onucus_vekil8_trec', 'onucus_kmeans_trec')] |
| 🟢 OK | min_kosum | 16 başarılı koşum (en az 16) |
| 🟢 OK | aralik | onucus_temiz10_sst2: ort 0.867 ∈ [0.803, 0.9302] (alt: H01 kartı Bütçe satırı (ebeveyn min 0.8532 − 5 puan); ust: ebeveyn maks 0.9002 + H01 görülmemiş eşiği Δ_v>+3.0 (literatur-cipa.md §5 aykırı eleme)) |
| 🟢 OK | aralik | onucus_temiz10_cr: ort 0.9112 ∈ [0.736, 0.924] (alt: max(H01 kartı ebeveyn min−5 = 0.728, şans 0.636+0.10); ust: min(ebeveyn maks 0.9142 + 3.0 puan (H01), tam-veri RoBERTa-large FT CR 92.4, Tunstall 2022 Tablo 2)) |
| 🟢 OK | aralik | onucus_temiz10_trec: ort 0.7612 ∈ [0.709, 0.849] (alt: H01 kartı (ebeveyn min 0.7593 − 5 puan); ust: ebeveyn maks 0.8190 + 3.0 puan (H01 görülmemiş eşiği)) |
| 🟢 OK | aralik | onucus_temiz10_agnews: ort 0.865 ∈ [0.753, 0.889] (alt: H01 kartı (ebeveyn min 0.803 − 5 puan); ust: ebeveyn maks 0.859 + 3.0 puan (H01 görülmemiş eşiği)) |
| 🟢 OK | aralik | onucus_vekil8_sst2: ort 0.8956 ∈ [0.803, 0.9302] (alt: H02 kartı Bütçe satırı (ebeveyn min − 5 puan); ust: ebeveyn maks 0.9002 + H02 görülmemiş eşiği Δ_v>+3.0 (beklenen üst sınır 1.5'in 2 katı)) |
| 🟢 OK | aralik | onucus_vekil8_cr: ort 0.9142 ∈ [0.736, 0.924] (alt: max(H02 kartı 0.728, şans 0.736); ust: min(ebeveyn maks 0.9142 + 3.0 (H02), tam-veri RoBERTa-large FT CR 92.4, Tunstall 2022 Tablo 2)) |
| 🟢 OK | aralik | onucus_vekil8_trec: ort 0.7948 ∈ [0.709, 0.849] (alt: H02 kartı (ebeveyn min − 5 puan); ust: ebeveyn maks 0.8190 + 3.0 (H02 görülmemiş eşiği)) |
| 🟢 OK | aralik | onucus_vekil8_agnews: ort 0.831 ∈ [0.753, 0.889] (alt: H02 kartı (ebeveyn min − 5 puan); ust: ebeveyn maks 0.859 + 3.0 (H02 görülmemiş eşiği)) |
| 🟢 OK | aralik | onucus_kmeans_sst2: ort 0.9002 ∈ [0.803, 0.9402] (alt: H03 kartı Bütçe satırı (ebeveyn min − 5 puan); ust: ebeveyn maks 0.9002 + H03 görülmemiş eşiği SST-2 Δ_v>+4.0 (§5 k-means üst sınırı +2'nin 2 katı)) |
| 🟢 OK | aralik | onucus_kmeans_cr: ort 0.9024 ∈ [0.736, 0.924] (alt: max(H03 kartı 0.728, şans 0.736); ust: min(ebeveyn maks 0.9142 + 5.0 (literatur-cipa.md §5 k-means 'görülmemiş' > +5 CR/AG; H03 kartının mutlak 0.904 eşiği ortalama içindir → aşama 3), tam-veri RoBERTa-large FT CR 92.4)) |
| 🟢 OK | aralik | onucus_kmeans_trec: ort 0.7948 ∈ [0.709, 0.859] (alt: H03 kartı (ebeveyn min − 5 puan); ust: ebeveyn maks 0.8190 + 4.0 (H03 görülmemiş eşiği TREC Δ_v>+4.0)) |
| 🟢 OK | aralik | onucus_kmeans_agnews: ort 0.869 ∈ [0.753, 0.909] (alt: H03 kartı (ebeveyn min − 5 puan); ust: ebeveyn maks 0.859 + 5.0 (literatur-cipa.md §5 k-means 'görülmemiş' > +5 AG; H03 mutlak 0.880 ortalama içindir → aşama 3)) |
| 🟢 OK | aralik | onucus_rastgele_taze_sst2: ort 0.9002 ∈ [0.609, 1.0] (K0 = baseline kodu; k3-baseline-v3.beklenti.json aşama 3 baseline_sst2 aralığı (val çoğunluk 0.509 + 0.10)) |
| 🔴 İHLAL | aralik | onucus_rastgele_taze_cr: ort 0.929 ∉ [0.736, 0.924] (K0 = baseline kodu; k3-baseline-v3 aşama 3 baseline_cr aralığı (şans 0.636+0.10; tam-veri RoBERTa-large FT CR 92.4, Tunstall 2022 Tablo 2)) |
| 🟢 OK | aralik | onucus_rastgele_taze_trec: ort 0.806 ∈ [0.331, 1.0] (K0 = baseline kodu; k3-baseline-v3 aşama 3 baseline_trec aralığı (val çoğunluk 0.231 + 0.10)) |
| 🟢 OK | aralik | onucus_rastgele_taze_agnews: ort 0.848 ∈ [0.35, 0.938] (K0 = baseline kodu; k3-baseline-v3 aşama 3 baseline_agnews aralığı (şans 0.25+0.10; tam-veri RoBERTa-large FT AG 93.8, Tunstall 2022 Tablo 2)) |
| 🟢 OK | ikincil_aralik | onucus_temiz10_sst2/s0 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_cr/s0 max_vram_mb=2141 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_trec/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_agnews/s0 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_sst2/s0 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_cr/s0 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_trec/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_agnews/s0 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_sst2/s0 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_cr/s0 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_trec/s0 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_agnews/s0 max_vram_mb=2156 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_sst2/s10 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_cr/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_agnews/s10 max_vram_mb=2135 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_sst2/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_cr/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_trec/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_agnews/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_sst2/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_sst2/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_cr/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_trec/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_agnews/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_sst2/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_sst2/s0 egitim_sure_sn=32.29 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_cr/s0 egitim_sure_sn=39.95 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_trec/s0 egitim_sure_sn=54.63 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_agnews/s0 egitim_sure_sn=101.5 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_sst2/s0 egitim_sure_sn=26.83 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_cr/s0 egitim_sure_sn=28.84 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_trec/s0 egitim_sure_sn=57.66 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_agnews/s0 egitim_sure_sn=117.7 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_sst2/s0 egitim_sure_sn=27.28 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_cr/s0 egitim_sure_sn=19.77 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_trec/s0 egitim_sure_sn=64.55 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_agnews/s0 egitim_sure_sn=192.6 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_sst2/s10 egitim_sure_sn=27.88 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_cr/s10 egitim_sure_sn=26.4 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_trec/s10 egitim_sure_sn=63.93 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_agnews/s10 egitim_sure_sn=97.51 ∈ [1,333.4] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_sst2/s0 secim_sure_sn=0.076 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_cr/s0 secim_sure_sn=0.05 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_trec/s0 secim_sure_sn=0.077 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_agnews/s0 secim_sure_sn=3.355 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_sst2/s0 secim_sure_sn=0.168 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_cr/s0 secim_sure_sn=0.151 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_trec/s0 secim_sure_sn=0.249 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_agnews/s0 secim_sure_sn=6.679 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_sst2/s0 secim_sure_sn=0.323 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_cr/s0 secim_sure_sn=0.339 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_trec/s0 secim_sure_sn=0.394 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_agnews/s0 secim_sure_sn=0.707 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_sst2/s10 secim_sure_sn=0.007 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_cr/s10 secim_sure_sn=0.006 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_trec/s10 secim_sure_sn=0.014 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_agnews/s10 secim_sure_sn=0.051 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_sst2/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_trec/s0 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_temiz10_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_sst2/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_trec/s0 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_vekil8_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_sst2/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_cr/s0 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_trec/s0 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_kmeans_agnews/s0 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_sst2/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | onucus_rastgele_taze_agnews/s10 n_egitim=32 ∈ [16,48] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).
