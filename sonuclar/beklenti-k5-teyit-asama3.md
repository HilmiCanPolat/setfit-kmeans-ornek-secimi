# Beklenti Kapısı — kuyruk `k5-teyit` aşama 3 → **GEÇTİ**
*2026-10-05 09:48* · metrik `val_accuracy` (max) · beklenti: `k5-teyit.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| kmeans_sst2-test | 1 | 0.875 | 0.875 | 53.8 |
| rastgele_taze_sst2-test | 1 | 0.9002 | 0.9002 | 56.1 |
| kmeans_cr-test | 1 | 0.9172 | 0.9172 | 47.8 |
| rastgele_taze_cr-test | 1 | 0.929 | 0.929 | 44.8 |
| kmeans_trec-test | 1 | 0.8116 | 0.8116 | 70.9 |
| rastgele_taze_trec-test | 1 | 0.806 | 0.806 | 82.2 |
| kmeans_agnews-test | 1 | 0.856 | 0.856 | 277.6 |
| rastgele_taze_agnews-test | 1 | 0.848 | 0.848 | 191.2 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | aralik | kmeans_sst2-test: ort 0.875 ∈ [0.875, 0.875] (BİT-BİT EŞİTLİK: asıl koşum 20261004-125007_kmeans_sst2_s10 (kuyruk tur2a) val_accuracy=0.875; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | rastgele_taze_sst2-test: ort 0.9002 ∈ [0.9002293577981652, 0.9002293577981652] (BİT-BİT EŞİTLİK: asıl koşum 20261004-103537_rastgele_taze_sst2_s10 (kuyruk tur1-v3) val_accuracy=0.9002293577981652; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | kmeans_cr-test: ort 0.9172 ∈ [0.9171597633136095, 0.9171597633136095] (BİT-BİT EŞİTLİK: asıl koşum 20261004-125105_kmeans_cr_s10 (kuyruk tur2a) val_accuracy=0.9171597633136095; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | rastgele_taze_cr-test: ort 0.929 ∈ [0.9289940828402367, 0.9289940828402367] (BİT-BİT EŞİTLİK: asıl koşum 20261004-103635_rastgele_taze_cr_s10 (kuyruk tur1-v3) val_accuracy=0.9289940828402367; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | kmeans_trec-test: ort 0.8116 ∈ [0.8115671641791045, 0.8115671641791045] (BİT-BİT EŞİTLİK: asıl koşum 20261004-125155_kmeans_trec_s10 (kuyruk tur2a) val_accuracy=0.8115671641791045; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | rastgele_taze_trec-test: ort 0.806 ∈ [0.8059701492537313, 0.8059701492537313] (BİT-BİT EŞİTLİK: asıl koşum 20261004-103724_rastgele_taze_trec_s10 (kuyruk tur1-v3) val_accuracy=0.8059701492537313; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | kmeans_agnews-test: ort 0.856 ∈ [0.856, 0.856] (BİT-BİT EŞİTLİK: asıl koşum 20261004-125308_kmeans_agnews_s10 (kuyruk tur2a) val_accuracy=0.856; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | aralik | rastgele_taze_agnews-test: ort 0.848 ∈ [0.848, 0.848] (BİT-BİT EŞİTLİK: asıl koşum 20261004-103848_rastgele_taze_agnews_s10 (kuyruk tur1-v3) val_accuracy=0.848; alt=ust → n=1 ortalaması asıl değere birebir eşit olmalı (determinizm)) |
| 🟢 OK | ikincil_aralik | kmeans_sst2-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_cr-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_trec-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_agnews-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews-test/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_sst2-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_cr-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_trec-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_agnews-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews-test/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_sst2-test/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2-test/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeans_cr-test/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr-test/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeans_trec-test/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec-test/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeans_agnews-test/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews-test/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeans_sst2-test/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_sst2-test/s10 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_cr-test/s10 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_cr-test/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_trec-test/s10 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_trec-test/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_agnews-test/s10 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_taze_agnews-test/s10 max_vram_mb=2135 ∈ [100,4096] |

yazıldı: <WS>\sonuclar\beklenti-k5-teyit-asama3.md
