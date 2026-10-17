# Beklenti Kapısı — kuyruk `tur5b` aşama 3 → **İHLAL — BÜYÜK KOŞUMA GEÇİLMEZ**
*2026-10-05 08:13* · metrik `val_accuracy` (max) · beklenti: `tur5b.beklenti.json` · 40 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| rastgele_n4_cr | 10 | 0.8462 | 0.9142, 0.6893, 0.8935, 0.8876, 0.8876, 0.929, 0.8402, 0.8136, 0.8876, 0.7189 | 34.1 |
| kmeans_n4_cr | 10 | 0.9186 | 0.929, 0.9172, 0.932, 0.9201, 0.9083, 0.9053, 0.9231, 0.9231, 0.9142, 0.9142 | 30.7 |
| rastgele_n16_cr | 10 | 0.9009 | 0.8994, 0.9142, 0.8905, 0.9112, 0.8817, 0.9053, 0.926, 0.8343, 0.929, 0.9172 | 83.6 |
| kmeans_n16_cr | 10 | 0.8601 | 0.8609, 0.858, 0.8728, 0.8964, 0.8195, 0.8935, 0.8698, 0.8491, 0.8432, 0.8373 | 74.9 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 40 başarılı koşum (en az 40) |
| 🟢 OK | aralik | rastgele_n4_cr: ort 0.8462 ∈ [0.7169, 0.924] (alt: H14 Bütçe: K0 s10–19 min 0.8669 − 15 puan; ust: kesin sızıntı 0.924 (rastgele kolunda mutlak tavan yalnız UYARI → şef/tahlilci)) |
| 🔴 İHLAL | aralik | kmeans_n4_cr: ort 0.9186 ∉ [0.7169, 0.909] (alt: H14 Bütçe: K0 s10–19 min 0.8669 − 15 puan; ust: mutlak 0.909 (H14 (a), kmeans kolu; kullanıcı onaylı)) |
| 🟢 OK | tavan | kmeans_n4_cr vs rastgele_n4_cr: kazanç +0.07249 ≤ tavan 0.08  |
| 🟢 OK | aralik | rastgele_n16_cr: ort 0.9009 ∈ [0.7869, 0.924] (alt: H14 Bütçe: K0 s10–19 min 0.8669 − 8 puan; ust: kesin sızıntı 0.924 (rastgele kolunda mutlak tavan yalnız UYARI → şef/tahlilci)) |
| 🟢 OK | aralik | kmeans_n16_cr: ort 0.8601 ∈ [0.7869, 0.909] (alt: H14 Bütçe: K0 s10–19 min 0.8669 − 8 puan; ust: mutlak 0.909 (H14 (a), kmeans kolu; kullanıcı onaylı)) |
| 🟢 OK | tavan | kmeans_n16_cr vs rastgele_n16_cr: kazanç -0.04083 ≤ tavan 0.05  |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s10 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s10 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s11 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s11 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s12 max_vram_mb=2101 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s12 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s13 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s13 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s14 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s14 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s15 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s15 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s16 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s16 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s17 max_vram_mb=2102 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s17 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s18 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s18 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s19 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s19 max_vram_mb=2103 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s10 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s10 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s11 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s11 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s12 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s12 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s13 max_vram_mb=2108 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s13 max_vram_mb=2113 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s14 max_vram_mb=2104 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s14 max_vram_mb=2106 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s15 max_vram_mb=2129 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s15 max_vram_mb=2105 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s16 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s16 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s17 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s17 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s18 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s18 max_vram_mb=2112 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s19 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s19 max_vram_mb=2107 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s10 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s10 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s11 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s11 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s12 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s12 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s13 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s13 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s14 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s14 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s15 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s15 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s16 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s16 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s17 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s17 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s18 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s18 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s19 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s19 n_egitim=8 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s10 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s10 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s11 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s11 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s12 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s12 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s13 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s13 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s14 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s14 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s15 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s15 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s16 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s16 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s17 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s17 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s18 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s18 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s19 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s19 n_egitim=32 ∈ [8,32] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s10 egitim_sure_sn=13.64 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s10 egitim_sure_sn=8.52 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s11 egitim_sure_sn=14.47 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s11 egitim_sure_sn=10.9 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s12 egitim_sure_sn=14.68 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s12 egitim_sure_sn=12.17 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s13 egitim_sure_sn=15.46 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s13 egitim_sure_sn=11.67 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s14 egitim_sure_sn=12.98 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s14 egitim_sure_sn=10.59 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s15 egitim_sure_sn=22.44 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s15 egitim_sure_sn=13.35 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s16 egitim_sure_sn=15 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s16 egitim_sure_sn=13.97 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s17 egitim_sure_sn=13.42 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s17 egitim_sure_sn=14.39 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s18 egitim_sure_sn=21.1 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s18 egitim_sure_sn=12.36 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n4_cr/s19 egitim_sure_sn=11.16 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n4_cr/s19 egitim_sure_sn=14.41 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s10 egitim_sure_sn=54.3 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s10 egitim_sure_sn=60.06 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s11 egitim_sure_sn=68.38 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s11 egitim_sure_sn=56.06 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s12 egitim_sure_sn=61.9 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s12 egitim_sure_sn=54.87 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s13 egitim_sure_sn=73.7 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s13 egitim_sure_sn=59.06 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s14 egitim_sure_sn=55.9 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s14 egitim_sure_sn=56.53 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s15 egitim_sure_sn=75.01 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s15 egitim_sure_sn=52.39 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s16 egitim_sure_sn=62.49 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s16 egitim_sure_sn=55.82 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s17 egitim_sure_sn=76.77 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s17 egitim_sure_sn=58.8 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s18 egitim_sure_sn=65.02 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s18 egitim_sure_sn=59.68 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | rastgele_n16_cr/s19 egitim_sure_sn=63.7 ∈ [1,216.3] |
| 🟢 OK | ikincil_aralik | kmeans_n16_cr/s19 egitim_sure_sn=53.15 ∈ [1,216.3] |

## Yapılacak
1. Koşum kuyruğu durdu; sıradaki aşama başlatılmadı.
2. Her İHLAL için hata hipotezi kur (beklenti-ihlali.md): kurulum/veri yolu/seed/metrik hesabı.
3. Düzeltme sonra duman aşamasından yeniden; aynı kuyruk adı tekrar koşulmaz (`<ad>-v2`).
4. Beklenti yanlışsa: kaynağıyla düzelt (eşiği sonucu geçirmek için gevşetme yasak).

yazıldı: <WS>\sonuclar\beklenti-tur5b-asama3.md
