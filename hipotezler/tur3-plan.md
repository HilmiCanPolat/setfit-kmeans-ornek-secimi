# Tur 3 Planı — 1.7 · Hangi 8 Örnek? (K4a, hipotez-tasarımcısı)

*2026-10-04. Girdi: kullanıcı kararı ("güçlü bir makalemiz olsun, planladıklarını atlama, iki gün vaktimiz var"), `sonuclar/tahlil-tur2.md` §8 (tur 3 paketi + eksik ablasyonlar),
`tahlil-tur1.md`, H01–H06/H03b kartları ve Sonuç bölümleri, `literatur-cipa.md`, `tur2-plan.md`. Kartlar koşumdan önce yazıldı (M1). Kod yazılmadı, koşum başlatılmadı.
H06 (`vekil8min`, tur2c-v2) koşuyor. **Bu turun hiçbir kartı H06'nın sonucuna bağlı değil:** ne ebeveyn, ne kural, ne kuyruk sırası değişiyor.
H02 HAYATTA çıkarsa yalnız tur 4'e "vekil8 taze-seed (s10–19 ↔ K0, 4 veri ≈ 1.15 GPU-sa)" adayı eklenir (§5).*

## 1. Kartlar ve sıra

| Sıra | Kart | Ne | Ebeveyn | Veri × seed | Koşum (ön-tanı + duman + ön-uçuş + tam) | GPU-dk | Kümülatif GPU-sa | Onay |
|---|---|---|---|---|---|---|---|---|
| 1 | **H07** | `temiz10` taze-seed doğrulaması (H01 koşul (b) kapanışı; yeni hipotez değil) | K0 `rastgele_taze_<v>` s10–19 (+R20) | 4 × s10–19 | 0 + 0 + 0 + 40 = **40** | 68 | 1.13 | gerekmez |
| 2 | **H09** | Soğuk-başlangıç belirsizlik `belirsiz4` (4 rastgele + 4 breaking-ties / sınıf; katalog #3) | K0 s10–19 (+R20; ikincil kmeans s10–19) | 4 × s10–19 | 0 + 4 + 8 + 40 = **52** | 87 | 2.58 | gerekmez |
| 3 | **H08** | BİRLEŞİM `kmeanstemiz` (kmeans → temiz10 marj filtresi, küme-içi sıradaki işaretsiz üye) | `kmeans_<v>` s10–19 (H03b, TUT) | 4 × s10–19 | CPU + 4 + 8 + 40 = **52** | 89 | **4.07** | gerekmez |
| 4 (koşullu) | **H10** | Saf tipiklik `tipik8` (kümelemesiz; aynı alt örneklemde merkeze en yakın 8) — 2×2'nin son hücresi | `kmeans_<v>` s10–19 | CR, TREC, AG × s10–19 | 0 + 3 + 6 + 30 = **39** | 80 | 5.40 | gerekmez |

Süre varsayımı (kullanıcı verisi): SST-2 55 s, CR 50 s, TREC 72 s, AG 210 s; kmeans ailesi AG 250 s; tipik8 AG 260 s (en tipik örnekler uzun); duman ≈ 60 s/koşum; seçim yükü kartlarda.
Gerçekleşme oranı: tur 1 0.85, tur 2 0.96 → beklenen gerçekleşme ≈ ×0.95.

**Hiçbir kart split, metrik, veri ya da "sınıf başına 8" protokolünü değiştirmiyor → KULLANICI ONAYI GEREKMEZ.** Val-kalibre tavan (CR 0.909 / AG 0.880, kullanıcı onaylı) aynen kullanıldı. Yeni bir eşik gevşetmesi yok. İki ufak tanım sürekliliği var, ikisi de sıkılaştırıcı:
- (i) H07'de std-oranı tetiği H01'deki "ebeveyne karşı" yerine tur 2 sözleşmesindeki "R20'ye karşı" tanımıyla uygulanır.
- (ii) H07'nin A yoluna H03b'deki R20 koşulu (Δ̄^R ≥ +0.5) eklendi.

**Neden bu sıra (kullanıcı paketindeki 1-2-3-4 sırasından tek sapma: AL birleşimden önce):**
- **H07 birinci.** K5'in zorunlu ön koşulu (tahlil-tur2 §8). Kod değişmediği için duman ve ön-uçuş yok; H06 biter bitmez başlayabilir.
- **H09 ikinci.** Katalog haritasının zorunlu satırı (5 strateji × 4 veri), skoru en yüksek yeni kart (§3). Yeni kod ve bu turun en riskli kapısı (alt sınır) var. Erken koşmak, İHLAL olursa teşhisin H08 koşarken yapılmasını sağlar.
- **H08 üçüncü.** M2 açısından H07'ye bağlı değil (kart "Ebeveyn" satırı). Öne alınması bilgi kazandırmaz. Beklenen etkisi küçük (C̄ ≈ +0.1) ve en olası sonucu ÖLDÜR ("mekanizmalar örtüşüyor"). Bu sonuç makale için yine değerlidir.
- **H10 dördüncü ve koşullu.** Kullanıcı paketinde "isteğe bağlı". Ön-kayıtlı H04 devamıdır. Skoru yüksek (§3) ama tur 3'ün ≈4 GPU-sa tavanını aşıyor. Kart şimdi ön-kayıtlıdır (M1). Kural: tur3a–c gerçekleşen ≤ 2.9 GPU-sa ise aynı turda başlar, değilse tur 4'ün ilk kuyruğu olur. Beklenen gerçekleşme ≈ 3.9 olduğundan **pratikte tur 4'ün ilk kuyruğu.** Kart değişmez.
- **Kart sayısı:** tur başına ≤3 yeni kart kuralına uyuldu. H07 kapanış ölçümüdür (tur 2'deki H03b emsali). Yeni kartlar H08, H09 ve H10'dur. Bu yüzden "alt örneklemsiz kmeans" bu turda kartlaşmadı (§4).

## 2. Kuyruk bölünmesi (öneri; deney-yürütücü/şef)

| Kuyruk | İçerik | Aşamalar | Koşum | GPU-dk | Bağımlılık |
|---|---|---|---|---|---|
| **tur3a** | H07 `temiz10_<v>` s10–19 | doğrudan aşama 3 (kod değişmedi) | 40 | 68 | H06 (tur2c-v2) bitince; GPU tek |
| **tur3b** | H09 `belirsiz4_<v>` | `--kademeli`: duman 4 → ön-uçuş 8 (aşama-2 kapısı) → tam 40 | 52 | 87 | tur3a bitince. Varyant kodu ve duman tur3a koşarken hazırlanır; duman GPU'yu tur3a'dan sonra kullanır |
| **tur3c** | H08 `kmeanstemiz_<v>` | **aşama 0 (CPU, `--yalniz-secim`, s10–19 × 4; val okunmaz)** → duman 4 → ön-uçuş 8 → tam 40 | 52 | 89 | tur3b bitince; aşama 0 her an yapılabilir (GPU'suz) |
| **tur3d** (koşullu) | H10 `tipik8_<v>` | `--kademeli`: duman 3 → ön-uçuş 6 → tam 30 | 39 | 80 | §1 kuralı; aksi hâlde tur 4'ün ilk kuyruğu |

- **Ayrı kuyruklar (tur 2 dersi).** tur2b'de iki kart aynı kademeli kuyruktaydı. Bir kartın yanlış alarmı ötekini de durdurdu. Bu turda her yeni kodlu kart kendi kuyruğundadır.
- Her kuyruk önceki turlardaki gibi çift kanalla çalışır (`kos` + `izle`), `--grad-ckpt` ve `--paralel 1` ile. Beklenti dosyası koşumdan önce yazılır (M1/M8).
- **Mekanik beklentilerde tur 2 dersleri (kartların "Bütçe" satırlarında ayrıntılı):**
  1. *Tek-koşum sızıntı yakalayıcı:* her koşumda seçilen ∩ val = seçilen ∩ test = 0 (normalize metin; test etiketi/tahmini okunmaz). Tek koşum `val_accuracy` > o verideki tüm geçerli koşumların maksimumu + 3 puan → İHLAL (CR: 0.929 + 3 = 0.959). Ortalama-temelli val-kalibre tavan beklentide yalnız UYARI'dır; kararı kart kuralı verir.
  2. *Alt sınırlar beklenen zararı kapsar:* H09 R20 min − 12 puan, H10 K0 min − 8 puan. H07 ve H08'de beklenen zarar ≤ 1 puan, mevcut − 5 puan payı yeterli.
  3. *Seed bağlılığı `val_accuracy` ile değil, `secim.json.havuz_idx` farkıyla denetlenir.* n=338 val'de iki farklı küme tesadüfen aynı doğruluğu verebilir. Betik doğruluk karşılaştırması yapıyorsa kural UYARI'ya indirilir, İHLAL sayılmaz. H10'da yüksek Jaccard beklenir; yalnız Jaccard = 1 R5 ihlalidir.
- **Ad çakışması:** `temiz10_<v>` adı tur 1 ile ortaktır. Tahlilde seed aralığıyla süzülür (H03b'deki `kmeans_<v>` emsali).

## 3. Öncelik skorları (SIRALAMA ile aynı tanım)

Öncelik = E[|etki veya ayrışma|] × P(net karar) / maliyet (GPU-sa). Birimler kartlar arası tam karşılaştırılabilir değil. Sıra önce zorunluluk ve bağımlılıkla belirlendi.

| Kart | E[\|·\|] (aralık) | P(net karar) | Maliyet | Skor | Not |
|---|---|---|---|---|---|
| H07 | \|Δ̄_taze\| 0.3 (−0.2…+0.6) | 0.65 (A/B ya da TEKRARLANMADI) | 1.13 | 0.17 | K5 zorunlu koşulu; skorla sıralanmaz |
| H09 | \|Δ̄_taze\| 0.8 (−2.0…+0.5) | 0.83 (TUT ya da ÖLDÜR) | 1.45 | **0.46** | katalog zorunlu satırı; ZARARLI bulgusu da net karardır |
| H08 | \|C̄\| 0.25 (−0.3…+0.5) | 0.75 | 1.48 | 0.13 | kullanıcı paketinde açıkça istendi |
| H10 | \|T̄\| 1.0 (−2.5…+0.3) | 0.70 | 1.33 | **0.53** | skoru en yüksek, ama paket tavanı nedeniyle koşullu |

Not: H10'un skoru H08'inkinden yüksek. Paket ≈4 GPU-sa'ya sığmadığı için birinin tur 4'e kayması gerekiyordu. Kullanıcı H08'i pakete açıkça koydu, H10'u "isteğe bağlı" bıraktı; H08 bu yüzden öne alındı. İkisi de koşulacağı için fark yalnız zamanlamadadır.

## 4. Ablasyon tablosu — K5 için durum ve eksik kollar

| Bileşen / soru | Kol | Seed | Durum |
|---|---|---|---|
| kmeans: merkezlik gerekli mi? | `kmeansrast` (H04) | s10–19, CR/TREC/AG | ✓ TUT (π̄ +0.12) |
| kmeans: kapsama gerekli mi? | `tipik8` (H10) | s10–19, CR/TREC/AG | bu tur / tur 4 başı |
| kmeans: %50 alt örneklem (seed bağlılığı aracı) bedel mi? | `kmeanstam` (H03 ablasyon (b), **H11 adayı**) | s10–19, CR/TREC/AG | **eksik → tur 4 kartı** |
| temiz10: işaretli örneğe özgü mü? | `temizrast10` (H05) | s0–9, CR/AG | ✓ TUT |
| temiz10: taze seed | `temiz10` (H07) | s10–19, 4 veri | bu tur |
| temiz10 × kmeans etkileşimi | `kmeanstemiz` (H08) + 2×2 | s10–19, 4 veri | bu tur |
| vekil8: nedensellik | `vekil8min` (H06) | s0–9, 4 veri | koşuyor |
| kmeansrast / tipik8 SST-2 | — | — | **bilinçli yok:** kmeans'in SST-2 etkisi yok (n=20 +0.08). Makalede gerekçesiyle yazılır |

**Neden H11 "alt örneklemsiz kmeans" gerekli (tahlil-tur2 §8 (i)):** %50 seed'li alt örneklem, deterministik-strateji tuzağına (çıpa §6.8) karşı alınmış bir protokol kararıdır. Hakemin "bu alt örneklem kmeans'i zayıflatıyor mu, varyans iddiası bu yapay çeşitlilikten mi geliyor?" sorusu ancak tam sınıf havuzlu (yalnız init seed'li) kmeans koluyla kapanır. Bu kol yarı-deterministik çıkabilir (Jaccard > 0.25); bu sonuç da "seçim varyansı haritası"na (katalog #5) girer. Tur başına ≤3 yeni kart kuralı nedeniyle bu turda kartlaşmadı. Tur 4'ün ikinci kartı olarak önerilir (≈ 78 GPU-dk ≈ 1.3 GPU-sa; CR/TREC/AG s10–19, ebeveyn kmeans s10–19; AG tam havuz yerine 20k önbelleğin tamamı).

**Katalog #5 ("seçim stratejisi × seed varyansı haritası") için ek seçenek: A12 varyans ayrıştırması** (sabit seçim × 10 eğitim seed'i; rastgele ve kmeans; H03 ablasyon (d), SIRALAMA aday 5). Köprüde ayrı `--secim-seed` gerekir (rakip koduna dokunmaz). Maliyet ≈ 1.5–1.8 GPU-sa (CR/TREC/AG, 2 kol × 9 yeni koşum). **Bu kol mevcut 20 GPU-sa bütçesine K5 yedeğiyle birlikte sığmıyor.** Koşulması ≈ +1.5 GPU-sa bütçe artışı gerektirir → **KULLANICI KARARI (bütçe değişikliği).** Önerilmez değil; makalenin katkı satırını güçlendirir.

## 5. Bütçe, K5 yedeği ve tur 4 taslağı

| Kalem | Plan (üst sınır) | Beklenen (×0.95) |
|---|---|---|
| Kalan (H06 sonrası) | 8.40 | 8.40 |
| Tur 3 (tur3a + tur3b + tur3c) | **4.07** | 3.87 |
| Tur 3 sonrası kalan | 4.33 | 4.53 |
| Tur 4 (öneri): H10 (tur3d) 1.33 + H11 alt örneklemsiz kmeans ≈ 1.30 | 2.63 | 2.50 |
| **K5 yedeği (tur 4 sonrası kalan)** | **1.70** | **2.03** |

**K5 test maliyeti tahmini.** Her koşum, eğittiği modelle test tahminlerini zaten yazdı ve kilitledi: `test_kilitli.json` + `preds_test_kilitli.csv` (`rakip_kos.py` satır 259–270; tahlillerde hiç okunmadı).

| K5 yöntemi | Ne | GPU-sa |
|---|---|---|
| **A** (önerilen) | Kilitli test dosyaları tek seferde, önceden yazılmış bir betik ve Holm ailesiyle açılır: kazanan kmeans s0–19 ↔ R20 (baseline s0–9 ∪ K0 s10–19), n=20 seed-eşli, 4 veri, Holm4; ikincil: temiz10 (H07 DOĞRULANDI ise), ablasyon kolları yalnız rapor | ≈ 0 (CPU ≈ 15 dk) |
| **A+** (önerilen) | A + determinizm teyidi: veri başına 1 seed (s10) × {kmeans, rastgele_taze} `-test` son ekli varyantla yeniden koşulur (sözleşme: `test_<metrik>` yalnız `-test` varyantlarda). Test tahminleri kilitli dosyayla birebir aynı olmalı | **≈ 0.23** (8 koşum; temiz10 eklenirse +0.11) |
| B | Kazanan + R20 yeniden koşum, n=20, 4 veri | ≈ 4.5 — **sığmaz** |
| B-asgari | kmeans s10–19 + K0 s10–19 yeniden koşum | ≈ 2.3 — **sığmaz** |

- A/A+ ile K5'in GPU ihtiyacı ≈ 0.3 GPU-sa olur. Önerilen ≥ 1.5 GPU-sa yedeğin kalanı şu koşullu harcamalar içindir (öncelik sırasıyla):
  1. reaper ve yeniden koşumlar (tur 3'ün %5–10'u ≈ 0.2–0.4);
  2. H07 B-yolu onay kolu `temizrast10_<v>` s10–19 (CR 0.15 / AG 0.6);
  3. H08 TUT ya da H10 (3+) çıkarsa yeni kazanan adayının taze-seed doğrulaması (s0–9 ↔ kmeans s0–9; 4 veri ≈ 1.2, 3 veri ≈ 1.1).
- Madde 3 gerekirse tur 4'te H11 düşürülür ve K5 yedeği korunur.
- **A/A+ seçimi, sözleşmenin "-test son ekli varyant" ifadesinin yorumudur → şef/kullanıcı kararı.** B bütçeye sığmaz.

**Koşullu tur 4 ekleri (yalnız tetiklenirse):**
- H02 HAYATTA (H06) → vekil8 taze-seed ≈ 1.15 GPU-sa. Bu durumda H11 ile yarışır; öncelik H11'dedir, çünkü H02'nin mekanizması tur 1'de desteksizdi.
- H08 TUT → kmeanstemiz s0–9 taze-seed.
- H10 (3+) → tipik8 s0–9 taze-seed.

## 6. Durma kuralı notu

Tahlil-tur1/tur2 tanımı: turun performans kartının Δ̄'si, ebeveyni/kontrolü karşısında, ≥ 0.5 → sayaç sıfırlanır. Tur 3'ün performans kartları H09 (vs K0) ve H08 (vs kmeans = mevcut en iyiye göre artış). H07 bir kapanıştır; tur 2'de H03b'nin sayıldığı gibi sayılır.
- **Gevşek okuma:** H07 A, H08 TUT ya da H09 TUT olursa sayaç 0/2'de kalır. P ≈ 0.45.
- **Katı okuma** ("en iyi val ortalamasında artış"): yalnız H08 TUT ya da H10 (3+) sayacı sıfırlar. P ≈ 0.2.
- Her iki okumada da en olası sonuç sayacın **1/2**'ye çıkmasıdır. Tur 4 (H10 + H11) ablasyon turudur ve Δ kazancı üretmez. Bu durumda tur 4 sonunda sayaç 2/2 olur → **K5** (tur 4/8, bütçe ≈ 18.3/20).
- Bu takvim, kullanıcının "planladıklarını atlama" kararıyla uyumludur. Ablasyon kolları K5 kanıt paketi (D5: ablasyon tablosu) için koşulur. Tanım farkı tahlil-tur2 §7'den beri açık; K5 zamanlamasını değiştirmiyor.

## 7. Öldürülen / kapanan kartlara referans

- Bu turda yeni öldürülen kart yok.
- H02'nin akıbeti H06'ya bağlı ve hiçbir tur 3 kartının ebeveyni ya da bileşeni değil. H02 ölürse vekil ailesi kapanır (H06 kuralı (3)). Tur 3'te vekil ailesinden kart yoktur.
- H03'ün "İNCELE"si H03b ile kapandı (TUT). H01'in koşul (a)'sı H05 ile kapandı; koşul (b) bu turda H07 ile kapanır.
