# Beklenti Kapısı — kuyruk `tur5c` aşama 3 → **GEÇTİ**
*2026-10-05 09:33* · metrik `val_accuracy` (max) · beklenti: `tur5c.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| kmeanstam_cr | 10 | 0.8979 | 0.9142, 0.8994, 0.9112, 0.9142, 0.8669, 0.8935, 0.8935, 0.8935, 0.8994, 0.8935 | 44.9 |
| kmeanstam_trec | 10 | 0.8131 | 0.8116, 0.8302, 0.7966, 0.8022, 0.8097, 0.8153, 0.8153, 0.8246, 0.8228, 0.8022 | 71.0 |
| kmeanstam_agnews | 10 | 0.8563 | 0.84, 0.87, 0.861, 0.847, 0.875, 0.864, 0.843, 0.845, 0.861, 0.857 | 256.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |
| 🟢 OK | aralik | kmeanstam_cr: ort 0.8979 ∈ [0.8198, 0.909] (alt: H11 Bütçe; ust: min(kmeans s10–19 ort 0.8976 + 3 puan (H_v > +3); 0.909 kullanıcı onaylı) (H11 görülmemiş)) |
| 🟢 OK | aralik | kmeanstam_trec: ort 0.8131 ∈ [0.7373, 0.8238] (alt: H11 Bütçe; ust: min(kmeans s10–19 ort 0.8129 + 3 puan (H_v > +3); R20 0.7838 + 4 puan (H03 kuralı)) (H11 görülmemiş)) |
| 🟢 OK | aralik | kmeanstam_agnews: ort 0.8563 ∈ [0.793, 0.88] (alt: H11 Bütçe; ust: min(kmeans s10–19 ort 0.8614 + 3 puan (H_v > +3); 0.88 kullanıcı onaylı) (H11 görülmemiş)) |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s10 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s11 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s12 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s13 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s14 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s15 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s16 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s17 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s18 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s19 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s10 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s11 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s12 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s13 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s14 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s15 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s16 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s17 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s18 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s19 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s10 max_vram_mb=2121 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s11 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s12 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s13 max_vram_mb=2119 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s14 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s15 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s16 max_vram_mb=2123 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s17 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s18 max_vram_mb=2119 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s19 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s12 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s13 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s14 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s15 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s16 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s17 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s18 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s19 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s12 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s13 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s14 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s15 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s16 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s17 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s18 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s19 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s12 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s13 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s14 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s15 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s16 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s17 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s18 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s19 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s10 secim_sure_sn=0.444 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s11 secim_sure_sn=0.516 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s12 secim_sure_sn=0.468 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s13 secim_sure_sn=0.429 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s14 secim_sure_sn=0.431 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s15 secim_sure_sn=0.449 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s16 secim_sure_sn=0.466 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s17 secim_sure_sn=0.44 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s18 secim_sure_sn=0.491 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s19 secim_sure_sn=0.438 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s10 secim_sure_sn=0.697 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s11 secim_sure_sn=0.766 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s12 secim_sure_sn=0.725 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s13 secim_sure_sn=0.728 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s14 secim_sure_sn=0.838 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s15 secim_sure_sn=0.795 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s16 secim_sure_sn=0.71 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s17 secim_sure_sn=0.854 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s18 secim_sure_sn=0.795 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s19 secim_sure_sn=0.771 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s10 secim_sure_sn=1.463 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s11 secim_sure_sn=11.05 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s12 secim_sure_sn=1.492 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s13 secim_sure_sn=1.522 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s14 secim_sure_sn=1.557 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s15 secim_sure_sn=1.719 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s16 secim_sure_sn=1.613 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s17 secim_sure_sn=1.489 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s18 secim_sure_sn=1.685 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s19 secim_sure_sn=1.46 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s10 egitim_sure_sn=24 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s11 egitim_sure_sn=26.98 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s12 egitim_sure_sn=21.65 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s13 egitim_sure_sn=20.34 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s14 egitim_sure_sn=32.42 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s15 egitim_sure_sn=28.38 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s16 egitim_sure_sn=32.08 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s17 egitim_sure_sn=20.98 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s18 egitim_sure_sn=32.48 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_cr/s19 egitim_sure_sn=27.29 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s10 egitim_sure_sn=52.59 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s11 egitim_sure_sn=51.31 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s12 egitim_sure_sn=59.15 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s13 egitim_sure_sn=52.53 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s14 egitim_sure_sn=51.96 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s15 egitim_sure_sn=51.7 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s16 egitim_sure_sn=52.05 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s17 egitim_sure_sn=50.71 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s18 egitim_sure_sn=51.73 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_trec/s19 egitim_sure_sn=51.88 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s10 egitim_sure_sn=146.7 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s11 egitim_sure_sn=139.3 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s12 egitim_sure_sn=143.4 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s13 egitim_sure_sn=136.7 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s14 egitim_sure_sn=180.9 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s15 egitim_sure_sn=170.6 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s16 egitim_sure_sn=179.1 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s17 egitim_sure_sn=146.6 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s18 egitim_sure_sn=175.9 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | kmeanstam_agnews/s19 egitim_sure_sn=170.7 ∈ [1,374.4] |

yazıldı: <WS>\sonuclar\beklenti-tur5c-asama3.md
