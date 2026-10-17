# v2 açılış-1 · bayrak teşhisi (deney-tahlilci)

*2026-10-12. Kaynak: `test-sonuclari-v2-a1.md/.json` (test için yalnız bu dosya kullanıldı), `runs/*/secim.json`, `runs/*/preds_val.csv`, `data/<v>/pool.parquet`, `hipotezler/H20.md`, `notlar/literatur-cipa-v2.md`, `data/data_manifest_v2.md`. `preds_test_kilitli.csv` ayrıştırılmadı, H21/H24 dosyaları açılmadı. Betikler: `sonuclar/teshis_a1/kc_teshis.py`, `kc_ornek.py` (CPU, salt-okuma). Eşikler gevşetilmedi.*

## (1) ALT SINIR H20b · ng20 kcenter − baseline Δ −15.35 (val −16.27). Karar: **GERÇEK ETKİ, ARIZA YOK** ("k-center çöküşü"; büyüklükte beklenti hatası)
- **Seçim doğru.** 20/20 seed'de sınıf başına tam 8 örnek var ve `etiketler` = `pool.label[havuz_idx]`. Boş metin seçilmemiş (0/3200). `tani` çıktısı algoritmanın kartta tanımlandığı gibi çalıştığını gösteriyor. İlk nokta merkeze yakın (cos ≈ 0.70–0.82). Sonraki 7 noktanın merkez kosinüsü 0.04–0.43, yarıçapı ≈ 1.25–1.47 (√2 ≈ 1.414, yani dik vektöre yakın uç noktalar).
- **Ne seçiyor (havuz metni, 20 seed).**

| ng20 | ort. kelime | < 20 kelime | ≤ 3 kelime | val acc | en sık tahmin payı | tahmin edilen sınıf (min) |
|---|---|---|---|---|---|---|
| havuz | 193 | 0.081 | 0.006 | — | — | — |
| baseline | 199 | 0.082 | 0.009 | 0.579 | 0.085 | 20/20 |
| kmeans | 317 | 0.021 | 0.000 | 0.635 | 0.079 | 20/20 |
| kcenter | 105 | **0.331** | **0.058** | 0.416 | 0.093 | 20/20 |

  Kısa metinler tamamen uç noktalardan geliyor: sıra bazlı < 20 kelime sayımı [0, 211, 173, 152, 149, 127, 126, 122]. Seçilenler konu dışı tek satırlık yanıtlar ("I agree with you."), imza ve ASCII blokları, alıntı artıkları ve başka gruba ait içerik (s0, sınıf 1: "S P H E R I C A L D E S I G N I N G"). Bunlar fiilen etiket gürültüsü gibi çalışıyor ve sınıf prototiplerini bozuyor.
- **Tahmin çöküşü yok.** Her seed'de 20 sınıfın hepsi tahmin ediliyor, en sık tahmin payı en fazla 0.124 ve normalize entropi 0.973. Kayıp, prototiplerin konumunun kaymasından geliyor; tek sınıfa yığılma görülmüyor.
- **Emotion'la ortak mekanizma (−12.5).** Uç noktalar burada da atipik ve etiketle zayıf ilişkili tweet'ler: "on a boat trip to denmark" → joy, "supporting literature … scarce" → love. Uzun kuyruk payı (> p90) 0.199, baseline'da 0.098. kmeans ise kısa prototip cümleleri seçiyor (10 kelime). Çöküş yok: tahmin edilen sınıf 6/6.
- **Kod temizliği.** Aynı `_kmeans_sec(uye="kcenter")` yolu temiz metinli veride makul sonuç veriyor: clinc150 +0.48, dbpedia14 −0.37, ttc4900 +0.72, banking77 −3.07. Banking77 kartın [−4, 0] aralığında. Bozulma, metnin gürültülü ve uç örneklerin konu dışı olduğu iki veriyle (ng20, emotion) sınırlı. Bu desen bir hatayı değil, verinin yapısını izliyor.
- **Kart karşılığı.** H20 alt sınır kuralına göre seçim doğruysa sonuç "k-center çöküşü" olarak raporlanır ve dışlanmaz. Kartın 20NG için öngördüğü aralık −12…−2 idi; gözlenen −15.35 bu aralığın dışında. Bu yüzden büyüklük beyanı **beklenti hatası** olarak yazılmalı. Yön ve mekanizma kartın "güçlendiriciler" notuyla birebir örtüşüyor.

## (2) İNCELE · dbpedia14 baseline test F1 0.9738 > zayıf çıpa üstü 0.969 (kmeans 0.9772, typiclust 0.9767 > 0.973). Karar: **BEKLENTİ HATASI**
- **Sızıntı yok.** Manifestte havuz∩test (TAM 70k teste karşı) 0/0, havuz∩val 0, val∩test 0, train∩test 0. Gevşek eşleşmede yalnız 1 örtüşme var (bilgi amaçlı). Seçim yalnız havuzdan yapılıyor, yani seçilen∩test = 0.
- **Çıpanın protokolü farklı (HAST T3, 0.939 ± 0.031).**
  - Etiketler: 130 etiket, aktif öğrenme kurgusunda 30 başlangıç etiketi + rastgele sorgu, sınıf dengesi garanti değil. Bizde sınıf başına tam 8, toplam 112 dengeli etiket.
  - Havuz ve test: HAST sınıf başına 10K'lık train alt örneklemi ve tam 70k test kullanıyor. Bizde tabakalı 5000'lik test alt örneklemi var.
  - Koşum sayısı: HAST 5 koşum, std 3.1 puan. Bizde 20 seed, std 0.37.
  - Ortak noktalar: gövde aynı (paraphrase-mpnet-base-v2), sınıf sayısı aynı (14).
  - Çıpanın std'si 3.1 puan ve dengesiz başlangıçla aşağı çekilmiş durumda. 0.9738, çıpa ortalamasının yalnız +1.1σ üstünde.
- **0.973 eşiği bir tavan değil.** Bu değer HAST'ın öz-eğitimli 130 etiketli sonucu; farklı bir protokol ve bir kez aşılması mümkün. Eşik yalnız 0.0008 (baseline) ile 0.004 (kmeans) arasında aşılmış.
- **Val ile tutarlı.** baseline val F1 ≈ 0.970 (s0 0.968). Test − val ≈ +0.4 puan, kollar arasındaki sıra (kmeans ≥ typiclust > baseline > kcenter) val ile aynı. Sonuç: arıza işareti yok. Raporda "zayıf çıpa; protokol farkı: dengeli 8/sınıf + 5000 alt test" diye beyan edilmeli.

## Emotion / TTC4900 Δ > +5 (H19)
Test, val teşhisiyle tutarlı. Emotion'da test Δ +7.55 (val +7.93; kazanma 17/20, std oranı 0.66, ΔF1 +8.31 > Δacc). TTC4900'de test Δ +5.48 (val +5.83). Bu tablo, `v2-emotion-incele-teshis.md`'de val için kurulan "kuyruk sigortası + tipik kısa prototip, sızıntı yok" beyanını testte de doğruluyor.
