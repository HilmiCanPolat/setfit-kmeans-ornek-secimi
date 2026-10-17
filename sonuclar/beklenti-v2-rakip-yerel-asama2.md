# Beklenti Kapısı — kuyruk `v2-rakip-yerel` aşama 2 → **GEÇTİ**
*2026-10-07 23:31* · metrik `val_accuracy` (max) · beklenti: `v2-rakip-yerel.beklenti.json` · 8 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| onucus_emotion | 2 | 0.461 | 0.406, 0.516 | 120.9 |
| onucus_dbpedia14 | 2 | 0.9705 | 0.968, 0.973 | 627.8 |
| onucus_ng20 | 2 | 0.5925 | 0.604, 0.581 | 2023.4 |
| onucus_ttc4900 | 2 | 0.4683 | 0.4821, 0.4545 | 719.7 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | farkli_seedler_farkli | onucus_emotion: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_dbpedia14: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_ng20: seed'ler farklı |
| 🟢 OK | farkli_seedler_farkli | onucus_ttc4900: seed'ler farklı |
| 🟢 OK | kollar_farkli | kollar birbirinden farklı |
| 🟢 OK | min_kosum | 8 başarılı koşum (en az 8) |
| 🟢 OK | aralik | onucus_emotion: ort 0.461 ∈ [0.393, 0.583] (Tunstall ve ark. 2022 arXiv:2209.11055 Tablo 2 Emotion SetFit_MPNet N=8 48.8±4.5 (test); v1 kuralı h=1.5×2×σ/√2=1.5×2×0.045/√2=0.0955 (1.5 = val≠test payı); üst ≤ N=64 76.2 (aynı tablo) bağlamaz) |
| 🟢 OK | aralik | onucus_dbpedia14: ort 0.9705 ∈ [0.873, 1.0] (ZAYIF ÇIPA: Schröder & Heyer 2024 HAST Tablo 3 SetFit mpnet Random 130 etiket makro-F1 0.939±0.031 (5 koşum, test); h=1.5×2×0.031/√2=0.0658; üst kaynaklı tam-veri değeri yok → 1.0 (İNCELE 0.973 HAST öz-eğitimli, insan incelemesi; kapı değil). Val sınıf-dengeli → accuracy≈makro-F1) |
| 🟢 OK | aralik | onucus_ng20: ort 0.5925 ∈ [0.154, 1.0] (çıpa yok (literatur-cipa-v2.md §2); alt = val çoğunluk oranı 54/1000 (data_manifest_v2.md) + ε 0.10 (v1 SST-2/TREC kuralı)) |
| 🟢 OK | aralik | onucus_ttc4900: ort 0.4683 ∈ [0.252, 1.0] (çıpa yok (literatur-cipa-v2.md §2); alt = val çoğunluk oranı 55/363 (data_manifest_v2.md) + ε 0.10) |
| 🟢 OK | ikincil_aralik | onucus_emotion/s0 egitim_sure_sn=90.22 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s0 egitim_sure_sn=530.1 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s0 egitim_sure_sn=1853 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s0 egitim_sure_sn=653.4 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s1 egitim_sure_sn=95.74 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s1 egitim_sure_sn=544.7 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s1 egitim_sure_sn=1850 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s1 egitim_sure_sn=649.4 ∈ [1,3600] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s0 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s1 hizli=0 ∈ [0,0] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s0 max_vram_mb=2117 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s0 max_vram_mb=2128 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s0 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s0 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s1 max_vram_mb=2126 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s1 max_vram_mb=2125 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s1 max_vram_mb=2314 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s1 max_vram_mb=2320 ∈ [100,4096] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s0 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s1 grad_ckpt=1 ∈ [1,1] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s0 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_emotion/s1 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_dbpedia14/s1 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_ng20/s1 max_seq_length=256 ∈ [256,256] |
| 🟢 OK | ikincil_aralik | onucus_ttc4900/s1 max_seq_length=256 ∈ [256,256] |
