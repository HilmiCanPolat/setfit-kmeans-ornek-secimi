# Beklenti Kapısı — kuyruk `tur3d` aşama 3 → **GEÇTİ**
*2026-10-05 00:33* · metrik `val_accuracy` (max) · beklenti: `tur3d.beklenti.json` · 30 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| tipik8_cr | 10 | 0.8947 | 0.8935, 0.9142, 0.8787, 0.9024, 0.9112, 0.8728, 0.8757, 0.8905, 0.8935, 0.9142 | 48.6 |
| tipik8_trec | 10 | 0.709 | 0.7351, 0.6679, 0.7369, 0.6903, 0.6922, 0.7276, 0.7351, 0.694, 0.6735, 0.7369 | 71.6 |
| tipik8_agnews | 10 | 0.8454 | 0.839, 0.843, 0.853, 0.848, 0.844, 0.851, 0.844, 0.858, 0.833, 0.841 | 304.5 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 30 başarılı koşum (en az 30) |
| 🟢 OK | aralik | tipik8_cr: ort 0.8947 ∈ [0.7869, 0.909] (alt: H10 Bütçe: K0 min 0.8669 − 8 puan (beklenen zararı kapsar: PATRON TPC TREC −7…−10); ust: min(kmeans s10–19 ort 0.8976 + 3.0; val-kalibre tavan (kullanıcı onaylı)) (H10 görülmemiş: T_v > +3.0); CR_VAL_TAVANI) |
| 🟢 OK | aralik | tipik8_trec: ort 0.709 ∈ [0.6271, 0.8238] (alt: H10 Bütçe: K0 min 0.7071 − 8 puan (beklenen zararı kapsar: PATRON TPC TREC −7…−10); ust: min(kmeans s10–19 ort 0.8129 + 3.0; R20 0.7838 + 4.0 (H03 kuralı)) (H10 görülmemiş: T_v > +3.0)) |
| 🟢 OK | aralik | tipik8_agnews: ort 0.8454 ∈ [0.675, 0.88] (alt: H10 Bütçe: K0 min 0.755 − 8 puan (beklenen zararı kapsar: PATRON TPC TREC −7…−10); ust: min(kmeans s10–19 ort 0.8614 + 3.0; val-kalibre tavan (kullanıcı onaylı)) (H10 görülmemiş: T_v > +3.0)) |
| 🟢 OK | ikincil_aralik | tipik8_cr/s10 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s11 max_vram_mb=2119 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s12 max_vram_mb=2110 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s13 max_vram_mb=2119 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s14 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s15 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s16 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s17 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s18 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s19 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s10 max_vram_mb=2100 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s11 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s12 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s13 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s14 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s15 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s16 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s17 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s18 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s19 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s10 max_vram_mb=2118 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s11 max_vram_mb=2124 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s12 max_vram_mb=2144 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s13 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s14 max_vram_mb=2276 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s15 max_vram_mb=2280 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s16 max_vram_mb=2144 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s17 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s18 max_vram_mb=2132 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s19 max_vram_mb=2133 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s10 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s11 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s12 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s13 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s14 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s15 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s16 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s17 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s18 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s19 n_egitim=16 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s10 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s11 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s12 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s13 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s14 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s15 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s16 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s17 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s18 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s19 n_egitim=48 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s12 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s13 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s14 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s15 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s16 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s17 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s18 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s19 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s10 egitim_sure_sn=30.19 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s11 egitim_sure_sn=33.97 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s12 egitim_sure_sn=31.04 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s13 egitim_sure_sn=30.98 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s14 egitim_sure_sn=27.99 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s15 egitim_sure_sn=27.18 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s16 egitim_sure_sn=29.72 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s17 egitim_sure_sn=30.43 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s18 egitim_sure_sn=28.33 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s19 egitim_sure_sn=29.85 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s10 egitim_sure_sn=52.24 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s11 egitim_sure_sn=51.43 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s12 egitim_sure_sn=53.45 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s13 egitim_sure_sn=53.17 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s14 egitim_sure_sn=52.6 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s15 egitim_sure_sn=53.79 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s16 egitim_sure_sn=52.32 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s17 egitim_sure_sn=52.28 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s18 egitim_sure_sn=52.58 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s19 egitim_sure_sn=53.38 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s10 egitim_sure_sn=197.9 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s11 egitim_sure_sn=160.6 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s12 egitim_sure_sn=247.1 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s13 egitim_sure_sn=200.7 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s14 egitim_sure_sn=244.1 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s15 egitim_sure_sn=283.7 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s16 egitim_sure_sn=223 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s17 egitim_sure_sn=184.1 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s18 egitim_sure_sn=144.4 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s19 egitim_sure_sn=186 ∈ [1,374.4] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s10 secim_sure_sn=0.137 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s11 secim_sure_sn=0.113 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s12 secim_sure_sn=0.113 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s13 secim_sure_sn=0.114 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s14 secim_sure_sn=0.117 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s15 secim_sure_sn=0.123 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s16 secim_sure_sn=0.122 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s17 secim_sure_sn=0.118 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s18 secim_sure_sn=0.118 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_cr/s19 secim_sure_sn=0.117 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s10 secim_sure_sn=0.157 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s11 secim_sure_sn=0.155 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s12 secim_sure_sn=0.131 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s13 secim_sure_sn=0.154 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s14 secim_sure_sn=0.131 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s15 secim_sure_sn=0.138 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s16 secim_sure_sn=0.137 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s17 secim_sure_sn=0.146 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s18 secim_sure_sn=0.132 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_trec/s19 secim_sure_sn=0.131 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s10 secim_sure_sn=0.301 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s11 secim_sure_sn=0.219 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s12 secim_sure_sn=0.227 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s13 secim_sure_sn=0.33 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s14 secim_sure_sn=0.308 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s15 secim_sure_sn=0.306 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s16 secim_sure_sn=0.307 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s17 secim_sure_sn=0.326 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s18 secim_sure_sn=0.321 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | tipik8_agnews/s19 secim_sure_sn=0.332 ∈ [0,120] |

yazıldı: <WS>\sonuclar\beklenti-tur3d-asama3.md
