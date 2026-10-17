# Beklenti Kapısı — kuyruk `h26-g0` aşama 3 → **GEÇTİ**
*2026-10-16 01:23* · metrik `n_onbellek` (max) · beklenti: `h26-g0.beklenti.json` · 3 koşum

| varyant | n | ort | seed değerleri | ort süre (s) |
|---|---|---|---|---|
| gomme_enron | 1 | 2e+04 | 2e+04 | 679.9 |
| gomme_amzcf | 1 | 4497 | 4497 | 39.6 |
| gomme_imdb | 1 | 2e+04 | 2e+04 | 779.4 |

## Kurallar
| seviye | kural | bulgu |
|---|---|---|
| 🟢 OK | sonlu | tüm değerler sonlu |
| 🟢 OK | min_kosum | 3 başarılı koşum (en az 3) |
| 🟢 OK | aralik | gomme_enron: ort 2e+04 ∈ [20000, 20000] (data_manifest_v3 havuz 27156 > 20000 → gomme.ana_idx 20k ∪ ref_idx 2000 (CPU hesabı 20000)) |
| 🟢 OK | aralik | gomme_amzcf: ort 4497 ∈ [4497, 4497] (data_manifest_v3 havuz boyu 4497 (tam havuz)) |
| 🟢 OK | aralik | gomme_imdb: ort 2e+04 ∈ [20000, 20000] (data_manifest_v3 havuz 23781 > 20000 → 20k ∪ ref (CPU hesabı 20000)) |
