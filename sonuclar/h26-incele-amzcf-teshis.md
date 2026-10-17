# H26 İNCELE teşhisi — amzcf (val; açılış-5 öncesi; şef 2026-10-16 ~11:05)
Bayraklar: (a) Δ +20.62 MCC puanı / σ_lit 11.8 = 1.75 > 1.5; (b) kmeans val MCC ort 0.640 > 0.619 (SetFit N=64). Eşik gevşetilmez; kartın sırası:
1. **Sızıntı — YOK.** Hazırlıkta havuz∩val = havuz∩test = val∩test = 0 (assert). 20 kmeans + 20 baseline seçimi × val: normalize tam eşleşme 0, noktalama/boşluk-gevşek eşleşme 0. Test, manifest havuz∩test = 0 ile (dosya açılmadı).
2. **Boru hattı — GEÇTİ.** (0c) komut 20/20, eğitim alanları 20/20, havuz_idx CPU yeniden üretimi 40/40, 8/sınıf 40/40; teyit kmeans_amzcf-test s10 bit-bit AYNI; tek koşum denetimi 860 OK.
3. **Jaccard:** kmeans 0.062 (≤ 0.25; seçimler seed'e bağlı, yarı-deterministik değil).
**Mekanizma (betimsel, val, 20 seed toplamı):** geri çağırma iki kolda eşit (TP 888 / 875); kazanç yanlış pozitiflerin ~2/3 azalmasından (FP 2086 → 699). Rastgele 8/8 seçim azınlık sınıfını aşırı tahmin ettiriyor (tahmin-pozitif payı 0.292, gerçek ≈ 0.106); kmeans'te 0.155. Kartın karşı-kanıt (a) mekanizmasının (dengeli eğitim → azınlık fazla tahmini) tersine, prototip seçimi bu kaymayı azaltıyor. N=64 eşiği rastgele örneklemeli SetFit test değeridir; seçimle aşılması sızıntı göstergesi değil.
**Karar (kart: sızıntı yoksa veri kalır, İNCELE beyan edilir):** ARIZA YOK; amzcf ailede, İNCELE (a)(b) makalede beyan. imdb std oranı 0.13 (d) engelleyici değil, beyan.
