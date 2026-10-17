# Tur 6 tek-koşum İHLAL teşhisi: `kcenter_cr` s11 (val 0.6361 < alt sınır 0.7169)

*2026-10-06 · deney-tahlilci (mod 1b) · girdi: `sonuclar/tek-kosum-tur6-asama3.md`, `runs/20261006-002515_kcenter_cr_s11/` (config, metrics, secim, preds_val, stdout, .done), `varyantlar/_ortak/denetim/secim_denetimi_tur6_cr.json`, kart H18. Betik: `scripts/teshis_tur6_kcenter_cr_s11.py` → `sonuclar/analiz_cache/teshis_tur6_kcenter_cr.json`, `…_cikti.txt`. CPU'da çalıştı, model yüklenmedi (yalnız `_ortak/cache` MPNet havuz gömmesi). Test dosyalarının hiçbiri açılmadı. val.parquet yalnız seçilen ∩ val metin kesişimi için okundu.*

## Hüküm: **GERÇEK ETKİ.** Koşumda arıza yok. Düşüş, k-center'ın beklenen düşük bütçe mekanizmasının (uç nokta seçimi) en uç örneği.
Koşum geçerli sayılır ve ortalamada kalır. Alt sınır gevşetilmez. Kart H18 Bütçe satırı bu durumu öngörmüştü: "altına inen önce seçim/boru hattı tanısı ister, sonra 'k-center çöküşü' olarak raporlanır". Makalede k-center varyansının bir parçası olarak beyan edilir: CR std 8.70 puan, K0'da 1.71.

## 1. Hata hipotezleri ve testleri

| # | Hipotez | Test | Sonuç |
|---|---|---|---|
| H-a | Seçim yanlış (sınıf başına sayı, tekrar, etiket) | `secim.json`: `sinif_basina`, tekrarsızlık, havuz etiketi = `etiketler` | 8/8 sınıf başına, 16 tekrarsız, etiketler 16/16 doğru ✓ |
| H-b | Kart tanımı uygulanmamış (alt örneklem, ilk nokta, açgözlü adım) | `denetim_tur6.py` (bağımsız yeniden hesap): `alt_hash` = kmeans kod yolu, ilk nokta = alt örneklem merkezine en yakın, her açgözlü adım bağımsız döngüyle tutuyor, yarıçap tekdüze azalıyor | 10/10 seed OK, denetim İHLAL 0. s11 yarıçap dizisi: sınıf 0 1.414→1.324, sınıf 1 1.415→1.310 (tekdüze). `alt_hash` typiclust s11 ile aynı (0ee994…) ✓ |
| H-c | Sızıntı / split (seçilen ∩ val) | normalize metin eşleşmesi | 0/16 ✓ (yön zaten aşağı, sızıntı imzası yok) |
| H-d | Eğitim çöktü (NaN, sabit tahmin, tek sınıf) | `preds_val.csv` olasılıkları, tahmin dağılımı, `govde_son_loss`, stdout | NaN 0. Tahmin sabit değil: pozitif tahmin oranı 0.663, K0 s11'de 0.657. proba std > 0. Loss 0.171, sonlu (kcenter_cr aralığı 0.02–0.44). rc = 0, 40/40 adım, grad_ckpt = 1, VRAM 2104 MB ✓ |
| H-e | Seed bağlanmamış / kopya koşum | denetim: s10–19 ortalama Jaccard 0.122, birebir aynı çift 0/45 | ✓ |
| H-f | Seçilen örnekler uç (beklenen mekanizma) | Havuz R sınıf merkezlerine kosinüs, sınıflar arası marj (kendi − öteki merkez), uzunluk, eğitimsiz en-yakın-merkez vekil doğruluğu (seçilen prototiplerle havuz R'de; val değil) | **Doğrulandı. s11, 30 koşum (kcenter/kmeans/K0 × 10 seed) arasında en uç seçim** (aşağıda) |

## 2. Mekanizma: s11 en uç k-center seçimi

| CR, s10–19 | merkez_cos ort. | marj ort. | marj < 0 (öteki sınıfa daha yakın) | eğitimsiz NCM vekili | val |
|---|---|---|---|---|---|
| kmeans (10 seed aralığı) | 0.58–0.63 | +0.18…+0.21 | 0–1 / 16 | 0.862–0.895 | 0.870–0.917 |
| K0 rastgele_taze | 0.44–0.53 | +0.08…+0.15 | 0–5 / 16 | 0.740–0.861 | 0.867–0.929 |
| kcenter s≠11 | 0.254–0.284 | +0.036…+0.072 | 3–7 / 16 | 0.694–0.821 | 0.787–0.926 |
| **kcenter s11** | **0.250 (en düşük)** | **+0.026 (en düşük)** | **7 / 16** (neg 2, poz 5) | **0.673 (30 koşumun en düşüğü)** | **0.636** |

*(Havuz referansı R: kendi sınıf merkezine ortalama kosinüs 0.496, marj < 0 oranı %9.9.)*

- **Seçim kötü ve bu eğitimden önce görülüyor.** Seçilen 16 prototipin sınıf ortalamaları havuzu donuk gömmede yalnız %67.3 doğrulukla ayırıyor. Aynı seed'de kmeans %88.3, K0 %82.6. Seçilen pozitif merkezin havuz pozitif merkezine kosinüsü 0.575: tüm koşumlar arasında en düşük (kmeans ≈ 0.93, K0 ≈ 0.79–0.88).
- **Seçilen metinler sınıfın uçlarından geliyor.** İlk nokta (merkeze en yakın) dışındaki 7 + 7 örneğin merkez kosinüsü 0.04–0.34. Kart öngörüsüyle birebir örnekler:
  - kısa ya da parça: "its quiet" (neg), "smooth plunging mechanism" (poz), "when the player was working it was great , but" (neg)
  - konu dışı ya da duygusu belirsiz: "as i drove across the country i lost reception only in eastern kentucky's mountains" (poz, marj −0.21), "norton pops up a window about the intrusions…" (poz), "the wizard is particularly sinister" (neg)
  - karışık duygu: "because other people that complain about this player are talking bull , this player is awesome , it just break…" (poz)
- **İki sınıf da bozuk, tek sınıfa çöküş yok:** neg 0.463, poz 0.735. Bu, eşik kayması değil, prototip bozulması (K0 s11: 0.846 / 0.944).
- **s11 tek değil, k-center dağılımının kuyruğu.** s13 (0.790) ve s17 (0.787) de aynı imzayı taşıyor. s17'de neg 0.463, marj<0 5/16. kcenter_cr 10 seed'in 6'sında val < K0. Spearman(merkez_cos, val) = +0.48. Spearman(uzunluk, val) = +0.54: kısa uç metinler zarar veriyor.

## 3. Önerilen düzeltme ve hangi aşamadan yeniden
- **Düzeltme yok, yeniden koşum yok.** Eşik gevşetilmez (çıpa ilkesi). Ek seed alınmaz (M9). Koşum H18 kararına n = 10'un parçası olarak girer.
- Kapı notu: alt sınır (K0 min − 15) k-center'ın seed-içi kuyruğunu kapsamadı (−27.2 puan eşli). Ders tur2c ile aynı: kötüleştirici dış uç kollarda tek-koşum alt sınırı çöküş tabanına (CR'de çoğunluk oranı ≈ 0.64) göre yazılmalı. s11 bu tabanın altında değil: val 0.636095 = 215/338, CR val'in pozitif oranıyla (215/338) birebir aynı.
- **Bu eşitlik sabit tahmin değil.** Tahminlerin %66.3'ü pozitif. Doğrular 57/123 neg (0.463) + 158/215 poz (0.735) = 215. Sayının çoğunluk sayısına denk gelmesi tesadüf. Yine de makalede "s11 çoğunluk tabanı düzeyinde" diye yazılmalı, yani bilgi içermeyen bir sınıflandırıcı kadar iyi.
- Günlük arıza tablosuna satır eklendi (`gunluk/deney-gunlugu.md`).
