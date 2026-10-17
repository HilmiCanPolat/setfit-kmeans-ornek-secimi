# H25 CPU denetimi (eğitimsiz) → **GEÇTİ**

*2026-10-14 08:36 · `varyantlar/_ortak/denetim_h25.py` · süre 619 s · metrics.json / preds / test dosyası OKUNMADI; doğruluk hesaplanmadı.*

| denetim grubu | OK | İHLAL |
|---|---|---|
| emotion | 2 | 0 |
| R | 12 | 0 |
| 0b-i | 80 | 0 |
| 0b-iii | 80 | 0 |
| sızıntı | 80 | 0 |
| m | 80 | 0 |
| 0b-iv | 40 | 0 |
| seed | 8 | 0 |
| ttc4900 | 2 | 0 |
| ng20 | 2 | 0 |
| dbpedia14 | 2 | 0 |
| T1 | 1 | 0 |
| D | 1 | 0 |

Regresyon ölçütü: havuz_idx + etiketler + sinif_basina BİREBİR; tani tamsayı/hash alanları birebir, float alanları |Δ| ≤ 2e-5 (float32 BLAS toplama sırası 5. ondalığı oynatıyor; aynı süreçte aynı çağrı tekrarında da görülüyor). Yalnız tani float oynaması olan seçimler (havuz_idx birebir): ['typiclust_emotion/s7', 'kmeans_dbpedia14/s3', 'typiclust_dbpedia14/s3']

## İHLAL satırları

(yok)

## Regresyon / teyit satırları (OK, özet)

- emotion: C manifest 6 = havuz etiket sayısı 6 (yalnız teyit)
- emotion: manifest havuz∩test = 0 → seçilen∩test = ∅ (test dosyası açılmadı)
- R rastgele_emotion: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R kmeans_emotion: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R typiclust_emotion: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- seed havuzkm_emotion: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- seed havuztc_emotion: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- ttc4900: C manifest 7 = havuz etiket sayısı 7 (yalnız teyit)
- ttc4900: manifest havuz∩test = 0 → seçilen∩test = ∅ (test dosyası açılmadı)
- R rastgele_ttc4900: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R kmeans_ttc4900: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R typiclust_ttc4900: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- seed havuzkm_ttc4900: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- seed havuztc_ttc4900: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- ng20: C manifest 20 = havuz etiket sayısı 20 (yalnız teyit)
- ng20: manifest havuz∩test = 0 → seçilen∩test = ∅ (test dosyası açılmadı)
- R rastgele_ng20: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R kmeans_ng20: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R typiclust_ng20: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- seed havuzkm_ng20: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- seed havuztc_ng20: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- dbpedia14: C manifest 14 = havuz etiket sayısı 14 (yalnız teyit)
- dbpedia14: manifest havuz∩test = 0 → seçilen∩test = ∅ (test dosyası açılmadı)
- R rastgele_dbpedia14: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R kmeans_dbpedia14: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- R typiclust_dbpedia14: 11/11 secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok 0)
- seed havuzkm_dbpedia14: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- seed havuztc_dbpedia14: s0–9 seçim kümeleri ikişer farklı (aynı çiftler: [])
- T1 tek örnekli sınıf: ContrastiveDataset oluştu: len 1920, pozitif çift 246, tekil sınıfın öz-çifti 1
- D süreçler-arası: 80/80 seçim (havuz_idx+alt_hash+kume_hash) ayrı süreçteki önceki denetimle birebir; fark: yok
