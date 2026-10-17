# Beklenti Kapısı — kuyruk `tur3e` aşama 3 → **GEÇTİ**
*2026-10-04 22:10* · metrik `val_accuracy` (max) · beklenti: `tur3e.beklenti.json` · 10 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| temizrast10_agnews | 10 | 0.8236 | 0.839, 0.826, 0.857, 0.839, 0.754, 0.84, 0.821, 0.817, 0.846, 0.797 | 203.6 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 10 başarılı koşum (en az 10) |
| 🟢 OK | aralik | temizrast10_agnews: ort 0.8236 ∈ [0.705, 0.88] (alt: K0 rastgele_taze_agnews s10–19 min 0.755 − 5 puan (H07 Bütçe (iii); kontrol kolunun beklenen zararını kapsar); ust: AG val-kalibre tavan 0.880 (R20 0.8290 + 5.1, Tunstall 2022 T2; kullanıcı onaylı)) |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s10 max_vram_mb=2136 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s11 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s12 max_vram_mb=2139 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s13 max_vram_mb=2122 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s14 max_vram_mb=2134 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s15 max_vram_mb=2120 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s16 max_vram_mb=2138 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s17 max_vram_mb=2131 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s18 max_vram_mb=2127 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s19 max_vram_mb=2135 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s10 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s11 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s12 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s13 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s14 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s15 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s16 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s17 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s18 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s19 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s10 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s11 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s12 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s13 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s14 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s15 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s16 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s17 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s18 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s19 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s10 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s11 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s12 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s13 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s14 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s15 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s16 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s17 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s18 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s19 n_egitim=32 ∈ [16,48] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s10 egitim_sure_sn=100.2 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s11 egitim_sure_sn=114.5 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s12 egitim_sure_sn=101.3 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s13 egitim_sure_sn=138.1 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s14 egitim_sure_sn=101.2 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s15 egitim_sure_sn=107.2 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s16 egitim_sure_sn=118 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s17 egitim_sure_sn=96.57 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s18 egitim_sure_sn=105.5 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s19 egitim_sure_sn=103.3 ∈ [1,414.9] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s10 secim_sure_sn=4.15 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s11 secim_sure_sn=3.538 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s12 secim_sure_sn=3.293 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s13 secim_sure_sn=4.047 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s14 secim_sure_sn=3.906 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s15 secim_sure_sn=4.061 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s16 secim_sure_sn=4.019 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s17 secim_sure_sn=3.353 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s18 secim_sure_sn=4.913 ∈ [0,120] |
| 🟢 OK | ikincil_aralik | temizrast10_agnews/s19 secim_sure_sn=4.021 ∈ [0,120] |

yazıldı: <WS>\sonuclar\beklenti-tur3e-asama3.md
