# K5 Karar Taslağı — 1.7 · 8-shot SetFit'te örnek seçim stratejileri

*2026-10-05 · deney-tahlilci (mod: karar). **Karar kullanıcınındır**; bu dosya taslaktır.
Girdiler: `sonuclar/test-sonuclari.json/.md` (test kilidi 09:48'de **bir kez** açıldı; `k5_test_ac.py` yeniden çalıştırılmadı), `k5-hash-teyit.md` (A+ GEÇTİ, 8/8), `k5-hazirlik.md`, `leaderboard.md` (val), `ablasyon.csv/.md`, `replikasyon.md`, H01–H16 kartları, `gunluk/deney-gunlugu.md`.
**Test sonrası betimsel** analizler (yeni seçim, arama ya da ayar yok; Holm ailelerine eklenmez): `scripts/k5_betimsel_test_sonrasi.py` → `analiz_cache/k5_betimsel_cikti.json`, `k5_trec_seed_sinif.csv`, `k5_trec_desc_tanim.csv`, `k5_trec_desc_abbr.csv`. Bu dosyada **[TSB]** etiketli her sayı bu türdendir. Makalede de bu etiketle beyan edilir.*

---

## 0. Kısa özet
- **Kullanıcı ön koşulu ("test val ile tutarlıysa çıkış A; tutarsızsa dur"): KISMEN TUTARLI** (§2). Etki büyüklükleri ve yönler tutarlı: Aile 1'de 3/4 veri aynı yönde, Δ̄ +1.83 → +1.70, val→test düşüşü yok. Anlamlılık ise TREC'te kayboldu (Holm 0.0055 → 0.35). Bunun nedeni etkinin küçülmesi değil, rakibin test varyansının ×2.9 artması (§1). Ön koşul harfiyen "tutarlı" sayılmaz. Bu yüzden **çıkış kendiliğinden A olmaz, kullanıcı kararı gerekir.**
- **Tahlilci önerisi: A, dar tezle** (§3). Ön-kayıtlı A ölçütleri (k5-hazirlik §5) asgari biçimiyle karşılanıyor: AG'de anlamlı ve pratik (+3.02, Holm 1.9e−5), toplu 80-çift p = 0.0059, ön-kayıtlı etkileşim tekrarlandı (I_TREC +9.72, p = 0.040). Kırmızı bayraklar teşhisle kapandı (§4). Kullanıcı "kısmen = dur" derse en güçlü yedek **B**'dir.
- **TREC test varyansının kaynağı** [TSB]: DESC sınıfı ABBR'ye çöküyor. Test DESC sorularının **%85.5'i** kısa tanım sorusu ("What is X ?"); val'de bu pay %28.7. Rastgele 8-shot kümelerinin bir kısmı bu soruları ABBR'ye ("What is TMJ ?") atıyor. kmeans'te felaket seed yok: 0/20, R20'de 3/20.

---

## 1. TREC test varyansı — teşhis [TSB]

### 1.1 Belirti
| Kol | n | test ort ± std | test medyan | test min | val ort ± std (aynı koşumlar) | val min | test < 0.70 | test < 0.75 | ρ(val, test) |
|---|---|---|---|---|---|---|---|---|---|
| kmeans | 20 | 84.51 ± **2.33** | 84.60 | **80.0** | 81.20 ± 1.65 | 78.7 | **0** | 0 | 0.52 |
| R20 | 20 | 81.00 ± **9.17** | 83.00 | 58.4 | 78.38 ± 3.22 | 70.7 | **3** | 4 | 0.84 |
| vekil8 | 20 | 80.17 ± 7.69 | 80.60 | 63.8 | 78.60 ± 2.53 | 73.5 | 3 | 4 | 0.71 |
| kmeansrast | 10 | 77.52 ± 7.93 | 76.10 | 65.2 | 78.58 ± 2.96 | 74.6 | 2 | 4 | 0.66 |
| tipik8 | 10 | 78.36 ± 4.50 | 77.00 | 71.2 | 70.90 ± 2.80 | 66.8 | 0 | 1 | 0.94 |

Çöken seed'ler (test / val): R20 s14 0.584 / 0.707, s12 0.650 / 0.750, s2 0.698 / 0.765; vekil8 s15 0.638, s19 0.674, s9 0.678; kmeansrast s18 0.652, s12 0.680. Hepsi val'de de kolun alt yarısında. Yani val'de "orta-kötü" görünen kümeler test'te çöküyor (R20'de ρ = 0.84).

### 1.2 Hangi sınıf çöküyor
- Çöken her seed'de **DESC test doğruluğu 0.09–0.14**, aynı koşumların val DESC doğruluğu 0.41–0.54. Öteki sınıflar sağlam: NUM 0.89–1.00, LOC 0.84–0.98, HUM 0.85–0.95. Tek istisna R20 s16 (0.710): onda ENTY çöküyor (0.17).
- Hatanın gittiği yer **ABBR**. R20 s14'te 138 DESC test sorusunun 125'i ABBR tahmin ediliyor; s12'de 117/138, s2'de 115/138.
- Varyans payı: R20 test doğruluğu varyansının **%76'sı DESC'ten**, %24'ü ENTY'den geliyor. kmeans'te DESC sınıf std'si 0.11, R20'de 0.30.
- DESC→ABBR oranı (kol ortalaması / en kötü seed): kmeans **0.13 / 0.32** · R20 0.25 / **0.91** · vekil8 0.25 / 0.81 · kmeansrast 0.38 / 0.83 · tipik8 **0.03 / 0.04**.

### 1.3 Neden val'de değil de test'te (sınıf dağılımı artık okunabilir)
| Sınıf payı | DESC | ENTY | ABBR | HUM | NUM | LOC |
|---|---|---|---|---|---|---|
| havuz | 0.213 | 0.232 | 0.016 | 0.226 | 0.159 | 0.153 |
| val (havuzdan sınıf-katmanlı, seed 1234) | 0.215 | 0.231 | 0.015 | 0.226 | 0.160 | 0.153 |
| **test** (resmî TREC test, n = 500) | **0.276** | 0.188 | 0.018 | **0.130** | **0.226** | 0.162 |

- **Önsel kayması küçük bir pay.** Test sınıf doğrulukları val sınıf ağırlıklarıyla yeniden ağırlıklandırıldığında R20 std'si yalnız 9.2 → 8.3 puana iniyor (kmeans 2.3 → 2.1).
- **Asıl neden, sınıf içi alt-tip kayması.** Kısa tanım sorusu biçimi ("What/Who is/are X ?", ≤ 7 kelime; düzenli ifade sezgisi) DESC içinde şu paylarda: havuz %23.9, val %28.7, **test %85.5**. Test DESC sorularının %95.7'si "what" ile başlıyor (val %67). ABBR sınıfında da aynı yüzey biçimi var ("What is TMJ ?", "What is RCD ?"; havuz ABBR'nin %17'si).
- **Seçim vekili (sezgisel, betimsel):** Seçilen 8-shot kümesindeki "kısa ABBR − kısa DESC" örnek sayısı farkı, DESC→ABBR oranıyla güçlü biçimde ilişkili (ρ = +0.68, n = 80 koşum, p = 3e−12). Model, seçilen ABBR örnekleri "What is X ?" biçimindeyken ve DESC örnekleri bu biçimi temsil etmezken kısa tanım sorularını ABBR'ye atıyor.
- **Mekanizma okuması (hipotez düzeyinde):** Merkezlik bileşeni çöküşü önlüyor. tipik8 (yalnız merkezlik) ile kmeans'te DESC→ABBR en fazla 0.04 ve 0.32. Kapsama bileşeni tek başına önlemiyor: kmeansrast'ta 0.83. Bu, 2×2'nin val'deki okumasıyla uyumlu: merkezlik kötü/aykırı kümeyi önlüyor, kapsama alt-mod yığılmasını önlüyor. tipik8 TREC'te ENTY/NUM yığılmasından ötürü ortalamada yine geride kalıyor. Bu okuma test'e bakılarak kuruldu ve doğrulayıcı değildir. Makalede "gelecek çalışma hipotezi" olarak yazılır.

### 1.4 kmeans "felaket seed'leri önlüyor" mu?
| Ölçü (TREC test, n = 20, seed-eşli) | kmeans | R20 | Fark |
|---|---|---|---|
| ortalama | 84.51 | 81.00 | +3.51 (Aile 1, Holm 0.35) |
| medyan | 84.60 | 83.00 | +1.60; **eşli farkların medyanı −0.10** |
| en kötü seed | 80.0 | 58.4 | **+21.6** |
| en kötü 3 seed ortalaması | 80.9 | 64.4 | +16.4 |
| felaket (< 0.70) | **0/20** | 3/20 | Fisher p = 0.23 (kmeans 0/20 ↔ diğer üç rastgele-tabanlı kol 8/50: p = 0.09) |
| felaketsiz 17 çiftte Δ | | | +0.49 (t p = 0.77) |
| std oranı [boot %95] · Brown–Forsythe | 0.25 [0.17, 0.42] · p = 0.0008 | | |
| H03 B-yolu (kmeans s10–19 ↔ R20 C(20,10)) | p_std < 0.001 · p_min = 0.002 | | |

**Okuma.** Test'te TREC ortalama kazancının neredeyse tamamı kuyruktan geliyor. Tipik seed'de kmeans ile R20 eşit: eşli medyan −0.1, felaketsiz çiftlerde +0.5. Val'de durum farklıydı: kazanç dağılıma yayılmıştı (+2.83, std oranı 0.51). Bu fark makalede açıkça yazılmalıdır.

**Sağlamlık iddiası olarak raporlanabilir mi?** Yalnız şu çerçeveyle:
- **Ön-kayıt durumu:** Kuyruk/varyans iddiası H03 kartında ön-kayıtlı **B yolu**dur: R20'nin C(20,10) alt kümeleri üzerinden p_std ≤ 0.10 ve p_min ≤ 0.10, Jaccard ≤ 0.25 koşuluyla. H03b bunu **val'de** tanımladı ve geçti: TREC p_std 0.014 / p_min < 0.001, AG 0.003 / < 0.001. Test ailelerinde (`k5_test_ac.py` AILELER) ise varyans testi **ön-kayıtlı değil**. Std oranı yalnız betimsel sütun olarak raporlandı.
- **Sonuç:** "kmeans seçim kaynaklı varyansı azaltır" iddiası val'de ön-kayıtlı olarak kuruldu (H03b B yolu; H15 R_seç 0.19). Test'te aynı yönde ve daha güçlü **gözlendi** (std oranı TREC 0.25, AG 0.42; BF p 0.0008 / 0.0068) **[TSB]**. "Felaket seed'leri önler" cümlesi ancak sayıyla ve betimsel olarak kurulabilir ("0/20 ↔ 3/20; tek başına anlamlı değil, Fisher p = 0.23"). Test kümesinin kayması (§1.3) önceden öngörülmediğinden "dağılım kaymasına sağlamlık" ifadesi kurulmaz, yalnız gözlem ve hipotez olarak yazılır.

---

## 2. Val ↔ test tutarlılığı

Aynı koşumlar kullanıldı. Val sütunu aynı `esli`/Holm tanımıyla yeniden hesaplandı. Val'deki Holm değerleri ailenin val karşılığıdır.

| Aile · karşılaştırma | Δ_val (puan) | val Holm p | Δ_test [boot %95] | test Holm p | Yön | Anlamlılık val → test | std oranı val → test |
|---|---|---|---|---|---|---|---|
| **1** kmeans↔R20 SST-2 | +0.08 | 0.85 | −0.75 [−1.62, +0.15] | 0.35 | **TERS** (ikisi de ≈ 0) | yok → yok | 0.80 → 0.76 |
| **1** kmeans↔R20 CR | +1.35 | 0.16 | +1.04 [−0.16, +2.54] | 0.35 | aynı | yok → yok | 0.46 → 0.44 |
| **1** kmeans↔R20 TREC | **+2.83** | **0.0055** | +3.51 [−0.46, +7.96] | 0.35 | aynı | **VAR → YOK** | 0.51 → 0.25 |
| **1** kmeans↔R20 AG | **+3.08** | **0.0003** | **+3.02** [+2.16, +3.99] | **1.9e−5** | aynı | **VAR → VAR** | 0.46 → 0.42 |
| 1 · Δ̄ / toplu 80-çift z-W | +1.83 / p 4.1e−6 | | +1.70 / **p 0.0059** | | aynı | VAR → VAR | |
| 2 vekil8↔R20 SST-2 | +0.71 | 0.26 | +0.80 | 0.53 | aynı | yok → yok | 0.72 → 0.77 |
| 2 vekil8↔R20 CR | +1.48 | 0.26 | +0.81 | 0.53 | aynı | yok → yok | 0.58 → 0.56 |
| 2 vekil8↔R20 TREC | +0.22 | 0.82 | −0.83 | 0.79 | TERS (ikisi de ≈ 0) | yok → yok | 0.79 → 0.84 |
| 2 vekil8↔R20 AG | +1.62 | 0.081 | +1.66 [+0.52, +2.82] | 0.053 | aynı | yok → sınırda | 0.68 → 0.75 |
| 3 kmeansrast↔K0 CR | −1.51 | 0.56 | −0.66 | 1.0 | aynı | yok → yok | |
| 3 kmeansrast↔K0 TREC | +0.49 | 1.0 | −2.90 | 1.0 | TERS (val ≈ 0) | yok → yok | |
| 3 kmeansrast↔K0 AG | +1.91 | 0.20 | +1.41 | 0.38 | aynı | yok → yok | |
| 3 tipik8↔K0 CR | −0.24 | 1.0 | −0.16 | 1.0 | aynı | yok → yok | |
| 3 tipik8↔K0 TREC | **−7.20** | **0.0071** | −2.06 | 1.0 | aynı | VAR → YOK | |
| 3 tipik8↔K0 AG | +2.37 | 0.20 | +1.88 | 0.38 | aynı | yok → yok | |
| 3 · I_TREC (ön-kayıtlı tek test) | +9.91 (p 1.1e−4) | | **+9.72** [+2.78, +17.72], p **0.040** | | aynı | VAR → VAR | |

**Seviye (aşırı-ayar işareti) [TSB]:** val → test ortalamalarında kazananda düşüş yok. kmeans: SST-2 88.66 → 88.11, CR 90.36 → 90.81, TREC 81.20 → 84.51, AG 85.97 → 85.92. R20 de aynı yönde kayıyor (TREC 78.38 → 81.00). "Kazananın laneti" imzası test'te görülmüyor. s0–9 (kazananın seçildiği yarı) ile s10–19 (yansız yarı) karşılaştırıldığında yansız yarı TREC/AG'de daha büyük: TREC +2.26 ↔ +4.76, AG +2.35 ↔ +3.69.

### HÜKÜM: **KISMEN TUTARLI**
- **Tutarlı olanlar.**
  - Aile 1'in dört Δ'sının üçü aynı yönde. Ters olan SST-2'dir ve iki uçta da sıfır civarındadır.
  - TREC, AG ve CR'de test etkisi val etkisinin %77–124'ü kadar. Test noktası tahminleri val'in bootstrap GA'sı içinde. SST-2 (−0.75) val GA'sının alt ucunun (−0.69) yalnız 0.06 puan dışında.
  - Toplu test anlamlı kaldı.
  - Ön-kayıtlı mekanizma testi (I_TREC) büyüklüğüyle tekrarlandı.
  - Aile 2'de dört yönün üçü aynı.
  - Literatür çıpası tolerans içinde (R20 CR 89.77 ↔ 88.5 ± 1.9; AG 82.90 ↔ 82.9 ± 2.8).
  - A+ determinizm teyidi geçti.
- **Tutarsız olanlar.**
  - Val'de Holm-anlamlı iki veriden biri (TREC) test'te anlamlı değil (0.0055 → 0.35).
  - Val'deki tipik8 TREC zararı (−7.20, anlamlı) test'te −2.06'ya iniyor ve anlamsız.
  - TREC kazancı val'de dağılıma yayılmışken test'te kuyruktan geliyor (§1.4).
- **Gerekçe.** Tutarsızlığın kaynağı etkinin kaybolması değil, rakip kolun test varyansının ×2.9 artması (std 3.2 → 9.2 puan). Bu artış TREC resmî test kümesinin DESC alt-tip kaymasından geliyor (§1.3). Ön koşul "anlamlılık da tekrarlanmalı" diye okunursa karşılanmadı. "Etki tahminleri tekrarlanmalı" diye okunursa karşılandı. Bu ayrımı kullanıcı yapar.

---

## 3. Üç çıkış — kanıt tablosu

| Ölçüt | **A. GEÇTİ** ★ (tahlilci önerisi, dar tez) | B. GEÇEMEDİ-ANLAŞILDI | C. TEKRARLANAMADI |
|---|---|---|---|
| Sözleşme koşulu | Aile 1'de anlamlı (p < 0.05) + pratik marj + bayraksız + ablasyon tutarlı | Kazanç yok ya da anlamsız, ama mekanizma açıklanmış | Replikasyon SARI/KIRMIZI kaldı ya da protokol farkı ölçüldü |
| Lehte kanıt | AG +3.02 [+2.16, +3.99], Holm 1.9e−5, 19/20 seed; toplu 80-çift p = 0.0059 (47/80); Δ̄ +1.70 (≥ 0.5 marj); I_TREC +9.72, p 0.040 (val'de tekrarlandı); hash teyidi 8/8; val→test düşüşü yok; literatür çıpası tolerans içinde | 4 verinin 3'ünde tek başına anlamlı değil (SST-2/CR/TREC); vekil8 hiçbir veride anlamlı değil; Aile 3'te bireysel anlamlılık yok; açıklamalar hazır: duygu verilerinde doygunluk (H15 CR R_seç 0.95), TREC'te varyans > etki (§1), "tek şampiyon yok" (SST-2'de vekil8 > R20 > kmeans) | Replikasyon CR/AG YEŞİL, SST-2/TREC kullanıcı onaylı SARI; test'te R20 literatür toleransı içinde (CR +1.27, AG −0.00); hash teyidi geçti |
| Aleyhte kanıt | Yalnız 1/4 veri bireysel anlamlı (k5-hazirlik ön tahmini 2/4'tü); TREC Holm 0.35; ablasyon kollarında bireysel anlamlılık yok; iki kırmızı bayrak tetiklendi (§4, teşhisle kapandı) | AG etkisi büyük, kararlı ve tekrarlandı (val +3.08 → test +3.02); toplu test anlamlı. "Kazanç yok" demek veriyle çelişir | Rakip test'te literatürle uyumlu; protokol farkının etkisi ölçülmedi, çünkü gerekmedi |
| Güç | **En güçlü**, ama tez dar yazılırsa | Güçlü yedek: makale "ne zaman işe yarar" analizine döner | **Desteklenmiyor** |
| Tez cümlesi taslağı | Aşağıda §3.1 | "8-shot SetFit'te seed varyansının çoğu hangi 8 örneğin seçildiğinden gelir. Sınıf içi k-means seçimi konu sınıflandırmada (AG News) rastgeleyi tutarlı biçimde 3 puan geçer, ama dört veride birden tek şampiyon yoktur: duygu verilerinde seçim etkisizdir; TREC'te etki test kümesi kaymasının yarattığı varyansın altında kalır." | "SetFit'in 8-shot sonuçları seçim protokolüne duyarlıdır" — veri desteklemiyor |

### 3.1 Önerilen tez cümlesi (A, dar; abartısız)
> "8-shot SetFit'te sınıf içi k-means merkezlerinden örnek seçimi, AG News'te rastgele seçimi test'te anlamlı biçimde geçmektedir (+3.0 puan, %95 GA [+2.2, +4.0], Holm p < 10⁻⁴). TREC'te aynı yönde ve büyüktür (+3.5 puan), ancak rakibin test varyansı nedeniyle (std 9.2 puan) tek başına anlamlı değildir. Dört veri toplu değerlendirildiğinde kazanç anlamlıdır (+1.7 puan, p = 0.006). SST-2 ve CR'de seçim stratejisi etkisizdir. Kazanç merkezlik × kapsama etkileşiminden gelir ve validation'da ölçülen büyüklükler test'te korunmuştur."

İsteğe bağlı ek cümle [TSB, beyanlı]: "TREC test kümesinde rastgele seçilen 20 kümenin 3'ü, kısa tanım sorularını kısaltma sınıfına atarak çöker (doğruluk < 0.70); k-means seçiminde bu olmaz (en kötü 0.80)."

**Kurulamayacak cümleler:** "dört veride üstün", "TREC'te anlamlı", "8 = 64 (CR)", "dağılım kaymasına sağlam" (doğrulayıcı olarak), "vekil8 kmeans'e denk ya da üstün", "kmeans CR'de varyansı azaltır" (H15: CR R_seç 0.95; test BF p 0.22).

### 3.2 Katkı listesi (A için; B'de 1. madde "analiz çerçevesi" olur)
1. **kmeans seçimi** (sınıf içi seed'li %50 alt örneklem + k-means++ + merkeze en yakın üye). Val n = 20'de TREC/AG anlamlı. Test'te AG anlamlı, 4 veride toplu anlamlı. Seçim maliyeti ≤ 10 sn ve etiket bütçesi değişmiyor.
2. **Merkezlik × kapsama mekanizması** (2×2 ablasyon, H04/H10). TREC'te etkileşim val +9.91 → test +9.72 (p 0.040). Kümelemesiz tipiklik çok-modlu sınıflarda şablon yığılmasıyla çöküyor ("how many" %86). [TSB] Test'teki DESC→ABBR çöküşünü önleyen bileşen merkezlik.
3. **N-ölçekleme** (H14, val). Seçim kazancı N arttıkça küçülüyor: Ḡ +8.45 (N = 4) → +2.41 (N = 8) → +0.68 (N = 16). CR'de N = 16'da işaret değiştiriyor (−4.08).
4. **Varyans ayrıştırması** (H15, val). Seçim × eğitim seed'i: kmeans'in seçim kaynaklı varyansı rastgelenin R_seç = 0.19'u (%90 GA [0.10, 0.42]). TREC 0.15, AG 0.10, CR 0.95 (azaltma yok). [TSB] Test'te std oranı TREC 0.25, AG 0.42.
5. **Gövde aktarımı** (H13, val, TUT-bayraklı). Seçim kazancı MiniLM gövdesine aktarılıyor (Ḡ^m +2.64, p 5.7e−5; TREC/AG anlamlı). Duygu verilerinde MiniLM'in mutlak düzeyi düşük.
6. **Başarısız denemeler** (D4). Marj filtresi + kmeans (H08 ÖLDÜR, C̄ +0.16). Vekil-ret (H12 UYGULANAMAZ; kmeans kümeleri vekil eşiğinin üstünde). Belirsizlik/aktif öğrenme soğuk başlangıç (H09 ÖLDÜR, −0.76). MiniLM lr ayarı (H13b AYAR-BAŞARISIZ). temiz10'un ortalama kazancı (H07: yalnız AG kuyruğu). kmeans CR kazancı (tur 1 +2.63 → taze +0.06). Vekil8 test'te hiçbir veride anlamlı değil (Aile 2 Δ̄ +0.61).
7. (Yan bulgu, [TSB]) **TREC resmî test kümesinin alt-tip kayması.** DESC'in %85.5'i kısa tanım sorusu (val %28.7). Bu, 8-shot TREC sonuçlarındaki seed varyansının ana kaynağı. Başka çalışmaların TREC std'lerini yorumlamak için de not edilmeye değer.

---

## 4. Kırmızı bayraklar (test) — ön-kayıtlı "görülmemiş kadar iyi" eşikleri

| Bayrak | Tetik | Teşhis | Durum |
|---|---|---|---|
| H03 kural (1): herhangi bir veride std oranı < 0.30 | TREC test 0.25 | Payda şişmesi: R20 std val 3.2 → test 9.2. kmeans std'si test'te yapay biçimde düşük değil (val 1.65 → test 2.33). Jaccard s0–9 ≤ 0.095, s10–19 ort ≤ 0.074 / max 0.143 (yarı-deterministik değil; H03/H03b). Seçilen ∩ test = 0/3840 (TREC, normalize metin) [TSB] | **Kapandı, beyan edilir.** Eşik gevşetilmedi |
| H03 kural (1): CR ort ≥ 0.904 (SetFit N = 64 *test* değeri; test'e doğrudan uygulanır) | kmeans CR test 90.81 ≥ 90.4 | R20 de literatür N = 8 değerinin +1.27 üstünde (seviye kayması, tolerans içinde). Kazanç ölçeğinde kmeans − R20 = +1.04 (n.s.) < N64 − N8 = +1.9 (Tunstall 2022 T2). kmeans 90.81, N = 64'ün 90.4 ± 0.6 aralığında, yani 1 std içinde. Seçilen ∩ test (CR): kmeans 0. Tek eşleşme kmeansrast s14'te bir kısa ifade ("don't buy this player"), 1/376 test örneği, ablasyon kolu [TSB] | **Kapandı.** "8 = 64" iddiası kurulmaz |
| AG ort ≥ 0.880 | 0.859 | — | Tetiklenmedi |
| SST-2/TREC Δ > +4.0 | TREC +3.51 | — | Tetiklenmedi |
| Test etiket dizisi tutarlılığı / başlık / val öz-denetimi | `k5_test_ac.py` uyarı 0 | test-sonuclari.json seed değerleri ile yeniden hesap farkı 0 [TSB] | Temiz |

---

## 5. İstatistik özeti (D2)
- Birincil: Aile 1 kmeans ↔ R20, n = 20 seed-eşli, eşli t + Wilcoxon, Holm4. Ayrıntı `test-sonuclari.md`, veri başına sıralama `leaderboard-test.md`.
- Val → test düşüşü: yok (§2 seviye satırı).
- Etki büyüklüğü + GA her satırda var. Pratik marj 0.5 puan.
- Test bir kez açıldı (bayrak `sonuclar/.test_kilidi_acildi`, 09:48:27). Bu dosyadaki ek analizlerin hiçbiri seçim, arama ya da ayar değildir; tümü [TSB] etiketlidir.

## 6. Deney kanıt paketi (D5)
| Öğe | Durum | Eksik / kim |
|---|---|---|
| Günlük | VAR (K5 satırı eklendi) | Bütçe sayacı başlığı eski yer tutucularla duruyor; şef K6 öncesi düzeltir |
| Replikasyon tablosu | VAR (CR/AG YEŞİL, SST-2/TREC onaylı SARI). Test'te R20 literatür toleransı içinde | `replikasyon.md`'ye test satırı eklenmeli (şef, 2 satır) |
| Ablasyon | VAR (val; `ablasyon.csv`). Test'te Aile 3 | `ablasyon.csv`'ye test sütunu: K6'da `kanit-cikarici` (test-sonuclari.json'dan) |
| ≥ 3 seed istatistik | VAR (val n = 20; test n = 20/10) | — |
| Başarısız denemeler | VAR (`deney-gunlugu.md` "Başarısız denemeler" A/B) | Test'te düşen alt iddialar (TREC anlamlılığı, tipik8 TREC zararı, vekil8 AG) B tablosuna eklenmeli (§2'den; şef) |

## 7. Sınırlılıklar taslağı
1. **Test bir kez açıldı.** Bu doğru bir disiplin, ama TREC'te tek bir resmî test kümesinin alt-tip kayması sonucun anlamlılığını belirledi. TREC için ikinci bir bağımsız test kümesi yok. Test sonrası analizler betimseldir ([TSB]).
2. **Val tavanı gevşetmesi:** CR görülmemiş eşiği 0.904 → 0.909 (H03b, val-kalibre, kazanç tabanlı; kullanıcıya bildirildi). Test'te özgün 0.904 eşiği uygulandı ve tetiklendi (§4).
3. **Önsel / eşik kayması:** kmeans duygu verilerinde sınıf önselini kaydırıyor. SST-2'de pozitif sınıf val'de −1.6 puan, test'te SST-2 Δ −0.75. CR'de N = 16'da tipik pozitifler karar eşiğini kaydırıyor (H14, açığın ≈ %70'i). Ayrıca TREC val'i havuzdan sınıf-katmanlı ayrıldığı için test'in sınıf ve alt-tip dağılımını temsil etmiyor (§1.3).
4. **Gövde:** Ana sonuçlar tek gövdeyle (paraphrase-mpnet-base-v2) elde edildi. Aktarım yalnız all-MiniLM-L6-v2 ile ve yalnız val'de sınandı. MiniLM duygu verilerinde zayıf. lr ızgarası dar (H13b).
5. **Donanım:** Tek GTX 1650 4 GB. AG için grad-ckpt kullanıldı (matematiksel olarak eşdeğer; regresyonla doğrulandı). AG havuzu, k-means maliyeti için sabit seed'li 20k alt örneklem. Toplam bütçe 28 GPU-sa.
6. **Seed sayısı:** n = 20 (birincil), ablasyon n = 10. TREC'te R20 std'si 9.2 puan olduğundan +3.5 puanlık etkiyi tek başına göstermek için güç yetersiz [TSB].
7. **Hiperparametreler** SetFit/MPNet varsayılanları (Tunstall 2022). Seçim stratejisine göre ayarlanmadı. N-ölçekleme (H14) adım sayısıyla karışık.
8. **Kapsam:** dört İngilizce veri, N = 8 (H14 dışında). LLM tabanlı seçim ve Türkçe veri kapsam dışı. vekil8 oracle-etiketli havuz bilgisi kullanıyor, yani bilgi bütçesi farklı.
9. **Kazananın laneti:** s0–9, kmeans'in seçildiği yarı. Makale s0–9 ile s10–19'u ayrı verir. Test'te yansız yarı daha büyük etki gösteriyor (TREC +4.76, AG +3.69).

## 8. Kullanıcıya sorulacak (AskUserQuestion — orkestratör)
1. Ön koşul hükmü **KISMEN TUTARLI**. Çıkış **A (dar tez, önerilen)** mi, **B** mi, yoksa "dur" mu?
2. A seçilirse §3.1 tez cümlesi ve "TREC kuyruk" ek cümlesinin [TSB] beyanla makaleye girmesi onaylanıyor mu?
3. §1.3'teki "merkezlik çöküşü önler" okuması makaleye yalnız "gelecek çalışma hipotezi" olarak mı girsin? (Öneri: evet.)


## Seçilen çıkış (KULLANICI, 2026-10-05 akşam)
**A — dar tezli iyileştirme makalesi.** Tez cümlesi §önerilen; H14 tavan kapanışı onaylandı.
