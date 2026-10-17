# Hipotez Sıralaması — 1.7 · Hangi 8 Örnek? (K4a)

*Güncelleme: 2026-10-03 · Tur 1 · hipotez-tasarimcisi. Kartlar koşumdan önce yazıldı (M1: kart mtime < ilk varyant koşumu).*
*Güncelleme: 2026-10-04 · Tur 2 eklendi (en altta, "Tur 2 sırası"). Tur 1 bölümleri olduğu gibi korunmuştur.*
*Güncelleme: 2026-10-04 · Tur 3 eklendi (en altta, "Tur 3 sırası"; ayrıntı `tur3-plan.md`). Tur 1 ve tur 2 bölümleri olduğu gibi korunmuştur.*
*Güncelleme: 2026-10-04 · Tur 4–6 eklendi (en altta, "Tur 4–6 sırası"; ayrıntı `tur4-plan.md`). Önceki bölümler olduğu gibi korunmuştur.*
*Güncelleme: 2026-10-05 · deney-tahlilci · TUR 5 KAPANIŞI: "Son durum" tablosu eklendi (hemen aşağıda). Deney paketi kapandı, K5'e geçildi. Altındaki tur bölümleri tarihsel kayıttır ve olduğu gibi korunmuştur.*

## Son durum — tüm kartlar (2026-10-05, tur 5 kapanışı; deney paketi KAPANDI)
Kazanan: **kmeans** (sabit). İkinci aday: vekil8 (bilgi bütçesi farklı). Tüm değerler validation, puan. "Durum" sütunu dört sınıfa indirgenmiştir; kartın kendi etiketi parantezdedir.

| Kart | Kol / soru | Durum | Tek satır gerekçe | Sonuç dosyası |
|---|---|---|---|---|
| H01 | `temiz10` marj alt %10 eleme | **TUT** (iddia AG kuyruğu/min ile sınırlı) | Tur 1 Δ̄ +0.66; ortalama kazanç taze seed'de tekrarlanmadı (H07 Δ̄ +0.35), AG min kurtarması doğrulandı (onay kolu m farkı +5.80) | `hipotezler/H01.md` Sonuç; `sonuclar/tahlil-tur1.md`, `tahlil-tur4.md` |
| H02 | `vekil8` vekil argmax | **TUT** (İNCELE → H06 HAYATTA → H16 TUT) | Tur 1 CR tavanı İNCELE; taze seed Δ̄ +0.95 (toplu p 0.011), kötü kümeden kaçınma | `H02.md`; `tahlil-tur1.md`, `tahlil-tur4.md` |
| H03 | `kmeans` sınıf içi k-means merkeze en yakın | **TUT** (İNCELE → H03b ile kapandı) | Tur 1 Δ̄ +1.95, CR tavanı + std İNCELE; sızıntı yok; taze seed'de tekrarlandı | `H03.md`; `tahlil-tur1.md`, `tahlil-tur2.md` |
| H03b | kmeans taze seed (s10–19 ↔ K0) | **TUT** (A + B yolu) | Δ̄_taze +1.72 (p 0.023); TREC/AG anlamlı, CR/SST-2 yok | `H03b.md`; `tahlil-tur2.md` §2 |
| H04 | `kmeansrast` (merkezlik ablasyonu) | **TUT** ("merkezlik gerekli") | Ā −2.11 (p 0.0005); kazancın ≈ %90'ı tipiklikten | `H04.md`; `tahlil-tur2.md` §3 |
| H05 | `temizrast10` (temiz10 ablasyonu) | **TUT** ("işaretli örneğe özgü") | m_CR +7.40; rastgele değişim CR s8 kuyruğunu kapatmıyor | `H05.md`; `tahlil-tur2.md` §4 |
| H06 | `vekil8min` anti-vekil (H02 nedensellik) | **TUT** (HAYATTA) | D̄ +4.51, Q̄ −3.45; vekil kaliteyi tam aralıkta sıralıyor (ρ +0.64) | `H06.md`; `tahlil-tur2.md` §5 |
| H07 | temiz10 taze seed (H01 kapanışı) | **TUT** (DOĞRULANDI, B yolu, AG) | A yolu düştü (Δ̄ +0.35); AG onay kolu min 0.754 ≤ 0.792 | `H07.md`; `tahlil-tur3.md` §2, `tahlil-tur4.md` |
| H08 | `kmeanstemiz` kmeans + marj filtresi | **ÖLDÜR** ("ek getiri yok") | C̄ +0.16 < +0.25; merkezlik düşük marjlıları zaten dışlıyor | `H08.md`; `tahlil-tur3.md` §4 |
| H09 | `belirsiz4` soğuk-başlangıç BT | **ÖLDÜR** (3n ETKİSİZ) | Δ̄_taze −0.76 (p 0.069); tipiklik kaybı imzası | `H09.md`; `tahlil-tur3.md` §3 |
| H10 | `tipik8` kümelemesiz saf tipiklik | **TUT** (TUT-bayraklı; İNCELE kapandı, kullanıcı onayı 2026-10-05) | T̄ −4.10 (p 8.9e−5); AG std/R20 0.296 tetiği teşhisle temiz; kapsama gerekli | `H10.md`; `tahlil-tur4.md` §3 |
| H11 | `kmeanstam` alt örneklemsiz k-means | **TUT-dışı nötr: BEDELSİZ** (ablasyon; ÖLDÜR değil) | H̄ −0.15 (p 0.40); yeni kazanan adayı değil; alt örneklem çeşitliliği maliyetsiz sağlıyor (Jaccard 0.07 → 0.30) | `H11.md`; `tahlil-tur5.md` §2 |
| H12 | `kmeansvret` kmeans + vekil-ret | **UYGULANAMAZ** (ÖLDÜR-eşdeğeri, GPU 0) | 80/80 kmeans kümesi ret eşiğinin üstünde; tetiklenen seed yok | `H12.md`; `tahlil-tur4.md` |
| H13 | MiniLM gövdesi (kmeans ↔ rastgele) | **TUT** (TUT-bayraklı, beyanlı; kullanıcı kararı 2026-10-04) | Ḡ^m +2.64 (p 5.7e−5); CR (0c) ve TREC tavanı İNCELE teşhisle temiz | `H13.md`; `tahlil-tur4.md` |
| H13b | MiniLM body lr 1e-4 | **ÖLDÜR-sınıfı: AYAR-BAŞARISIZ** | B̄^lr +0.40 < +1.0; loss yakınsadı, duygu açığı gövde temsilinden | `H13b.md`; `tahlil-tur4.md` |
| H14 | N-ölçekleme N ∈ {4, 16} | **TUT (taslak) — İNCELE kapanışı kullanıcı teyidi bekliyor** | Ḡ +8.45 / +2.41 / +0.68, D +7.77 (p 2.1e−6); tavan/std İNCELE'leri "arıza yok"; CR N16 −4.08 nitelemesi | `H14.md`; `tahlil-tur5.md` §1.6 |
| H15 | varyans ayrıştırması (seçim × eğitim) | **TUT** ("kmeans seçim varyansını azaltır", TREC/AG) | R_seç 0.188 (%90 üst 0.42); varyansın %76–97'si seçimden | `H15.md`; `tahlil-tur4.md` |
| H16 | vekil8 taze seed (H02 kapanışı) | **TUT** (A yolu) | Δ̄_taze +0.947, toplu p 0.011; veri başına Holm anlamlı değil | `H16.md`; `tahlil-tur4.md` |

**Sayım (18 kart):** TUT 13 (3'ü bayraklı/taslak: H10, H13, H14), ÖLDÜR 2 (H08, H09), AYAR-BAŞARISIZ 1 (H13b), UYGULANAMAZ 1 (H12), nötr ablasyon 1 (H11). Açık İNCELE: yalnız H14'ün tavan kapanışı (kullanıcı teyidi, 19:00 listesi). Başarısız denemeler: `gunluk/deney-gunlugu.md` "Başarısız denemeler".
**Durma sayacı:** tur 5 gevşek 1/2, katı 2/2 aşıldı. Kullanıcı kararı "tur 5 → K5", tetiklenen tur 6 kolu yok → **K5** (`sonuclar/tahlil-tur5.md` §3).

## Bütçe durumu
| Kalem | GPU-saat |
|---|---|
| Toplam bütçe | 20.0 (8 tur) |
| Kullanılan (K3, k3-baseline v1–v3) | ≈ 1.4 |
| Tur 1 planı: H01 + H02 + H03 + ortak önbellek | ≈ 4.8 (93 + 96 + 93 + 8 dk) |
| Tur 1 önerilen kontrol K0 (`rastgele_taze_*`) | ≈ 1.1 (68 dk) |
| Tur 1 sonrası kalan (K0 dahil / hariç) | ≈ 12.7 / 13.8 |
Koşum maliyeti: 10 seed × 4 veri ≈ 68 GPU-dk (SST-2 10, CR 9, TREC 13, AG 36). Her kart ek olarak duman (4 dk), ön-uçuş (`onucus_*`, 2 seed, 14 dk) ve seçim yükü (7–10 dk) içerir.
Durma kuralı: ardışık 2 turda Δ̄ (TUT alan en iyi kartın 4 veri ortalaması, val) < 0.5 puan → K5.

## Tur 1 sırası
Öncelik = beklenen kazanç E[Δ̄] × P(TUT) / maliyet (GPU-saat). Tüm kartların ebeveyni `baseline_<veri>`'dir. Stratejiler birbirinin alternatifi olduğu için üst üste konmaz; birleşim ancak iki kart TUT alırsa açılır.

| Sıra | Kart | Hedeflenen ölçülmüş zayıflık | E[Δ̄] (aralık) | Kuyruk beklentisi | P(TUT) | Maliyet | Skor | Onay |
|---|---|---|---|---|---|---|---|---|
| 1 | **H01** `temiz10` — sınıf içi alt %10 marj eleme + yeniden çekim | Z1: CR s8 0.778 (−11.7 puan), etiket-belirsiz negatifler (marj −0.176/−0.063), merkez kayması +0.089 | +0.3 (0…+0.6) | CR std −25…−50%, CR min ≥ 0.84 | 0.45 | 1.55 | 0.087 | gerekmez |
| 2 | **H02** `vekil8` — en iyi-8 rastgele küme (dondurulmuş LogReg havuz doğruluğu) | Z1: vekil en kötü seed'i SST-2/CR'de 1/10 sırada yakaladı; havuz ρ=+0.35 (veri içi zayıf, AG −0.08) | +0.5 (+0.2…+0.8) | CR std −25…−55% (K0'a karşı −15…−40%) | 0.30 | 1.6 | 0.094 | gerekmez (bilgi bütçesi beyanı) |
| 3 | **H03** `kmeans` — sınıf içi seed'li k-means merkeze-en-yakın | Z1 (merkez hizası) + Z3 (AG Sci/Tech↔Business %48.5) + TREC kapsama; Z4 beklentiyi düşürüyor | +0.25 (−0.5…+1.0) | std −20…−50% (K0'a karşı −10…−40%) | 0.25 | 1.55 | 0.040 | gerekmez |

**Neden bu sıra:**
- **H01 ve H02 skorları başa baş (0.087 / 0.094, fark %10 içinde).** Eşitlik bilgi değeriyle bozuldu ve H01 öne alındı:
  - H01'in tasarımı çok sıkı eşleşir: varyant, ebeveyn kümesinden yalnız işaretli ≈0.8·C örnekte ayrılır. Bu yüzden 10 seed'le bile etkiyi ayırabilir. H02'de kümeler tümüyle farklıdır; CR'de Δ'nın SE'si ≈1.8 puan.
  - H01, K3.5'in nedensel iddiasını ("s8 belirli belirsiz örnekler yüzünden çöktü") doğrudan sınar. H02'nin vekili de aynı kötü-küme imzasına dayanır.
  - H01 biraz daha ucuz.
- **H03 en düşük skorlu ama koşulması zorunlu.** Katalog stratejisi #2'dir ve makalenin "strateji × seed varyansı haritası"nın çekirdek satırıdır. Z4 (rastgele kümelerde çeşitlilik/kapsama ↔ doğruluk ρ ≈ 0) ve AG'deki ters işaretli ρ'lar beklentiyi düşürdü.
- Üç kart aynı ortak gömme önbelleğini kullanır (`varyantlar/_ortak/cache/`, yalnız `pool.parquet`). Önbellek H01'den önce bir kez kurulur (≈8 dk).

## K0 — taze-rastgele kontrol kolu (kart değil; şef/bütçe kararı)
- **Ne:** `rastgele_taze_<veri>`, seed **10–19**, `--secim rastgele`. Kod baseline'la aynıdır, ön-uçuş gerekmez (K3 kapıları geçti). 40 koşum, ≈68 GPU-dk.
- **Neden gerekli:** H02 ve H03 taze kümeler kullanır. Baseline'ın min'i ise uç bir çekiliştir (CR s8 z=−2.62). Rastgele bir 10'luk çekiliş 0.9^10 ≈ 0.35 olasılıkla böyle bir kümeden kaçar, bu yüzden "min/std iyileşti" kıyası ortalamaya dönüşle şişer. H02/H03'ün kuyruk (B) yolu yalnız K0 varken geçerlidir: R20 = baseline 0–9 ∪ K0 10–19 ve C(20,10) alt küme testi uygulanır. H01 bu sorunu `temizrast10` onay koluyla çözer.
- **Ek yararlar:**
  - Varyans haritasında rastgele seçimin std'si n=20'yle ölçülür (std'nin göreli SE'si %24 → ≈%16).
  - Kazanan için K5'te taze-seed doğrulamasının rastgele tarafı hazır olur.
- **Protokol:** split, metrik ve veri değişmez; `baseline_<veri>` satırlarına dokunulmaz (ayrı varyant adı); eşli testler 0–9'da kalır → kullanıcı onayı gerekmez. Bütçe kararı şefindir. K0 koşulmazsa H02/H03 yalnız A yoluyla (Δ̄ ≥ +0.5) TUT alabilir.

## Öldürülen / kapanan kartlar
- Yok (tur 1). Kart yapılmayanlar:
  - "Sınıf-dengeli zorunlu seçim": baseline'ın kendisi (40/40 koşum 8/sınıf; `hata-analizi.md` §0). Kart yapılmadı, Δ ≡ 0 plasebo olurdu.
  - Saf core-set/k-center: Z4 ve çıpa −2…+2 yüzünden düşük öncelik. Gerekirse H03 başarısız olduğunda yeni kart.

## Sonraki tur adayları (kart DEĞİL — tur 1 sonuçlarına göre kartlaşır)
1. **A8 kontrol kolu: baş öncel/eşik düzeltmesi (val'siz).** LogReg olasılıkları havuz sınıf öncellerine göre yeniden ağırlıklandırılır: p'(c\|x) ∝ p(c\|x)·π_havuz(c)/π_eğitim(c). Bu bir karar kuralı değişikliğidir, seçim değildir. Amacı ayrıştırmadır: CR s8 kaybının 8.3/11.7 puanı eşik/öncel kayması (`hata-analizi.md` §1). Seçim stratejilerinin kazancı karar yanlılığının düzeltilmesinden mi geliyor? H01 ya da H02 kuyrukta kazanırsa tur 2'de öncelikli. Öncel = havuz etiket oranı; val'den eşik seçilmez.
2. **Soğuk-başlangıç belirsizlik (katalog #3, AL).** 4/sınıf rastgele bootstrap + 4/sınıf breaking-ties (dondurulmuş LogReg, havuz). Haritanın zorunlu satırıdır. Literatür beklentisi −2…+1 (MEAL −1.7, PATRON 0/−2.4, HAST SetFit +0.5/+1.5/−3.5).
3. **Z2 — TREC bütçe dağıtımı** (toplam 48 sabit; tabakalı/öncele orantılı veya zorluk-orantılı). ABBR'ye %16.7 eğitim payı → ABBR kesinliği 0.228; DESC 0.594 ± 0.117. **KULLANICI ONAYI GEREKİR:** "sınıf başına N=8" protokolünü değiştirir.
4. **Etiketsiz-havuz kurgusu** (etiket bilinmeden N×C seçim; "sınıf-dengeli zorunlu seçim"in anlamlı karşıtı, çıpa §5). **KULLANICI ONAYI GEREKİR:** protokol/bilgi kurgusu değişir.
5. **A12 varyans ayrıştırması:** sabit seçim × 10 eğitim seed'i (baseline'ın bir kümesi ve kazanan stratejinin bir kümesi; Dodge 2020 analoğu, çıpa §6.8). "Seed varyansı haritası" katkısının protokol bulgusudur.
6. **Birleşim kartı:** yalnız iki kart da tek başına TUT alırsa (ör. `temiz10` + `kmeans`: önce k-means, sonra eleme). Açıkça "birleşim" diye işaretlenir.
7. **H03 başarısız olursa Z3 için hibrit:** k merkez + sınır üyesi (AG Sci/Tech↔Business). Yeni kart, H03'e referansla.
8. **K5 öncesi taze-seed doğrulaması:** kazanan + K0, seed 10–19. Gerekçe: H01'in kuralı ve H02'nin vekili, seed 0–9'un val hatalarına bakılarak tasarlandı (hafif döngüsellik).

---

## Tur 2 sırası (2026-10-04; kullanıcı onaylı plan, ayrıntı `tur2-plan.md`)

**Tur 1 durumu:**
- H01 `temiz10` **TUT** (zayıf; temizrast10 ablasyonuna ve taze seed'e koşullu).
- H02 `vekil8` **İNCELE** (CR tavanı; mekanizma desteksiz, ρ≈0).
- H03 `kmeans` **İNCELE / TUT adayı** (CR tavanı + std oranı 0.24; sızıntı yok).
- Öldürülen kart yok.

Öncelik = E[|etki veya ayrışma|] × P(net karar) / maliyet (GPU-saat). Ablasyon kartlarında "etki", ayrıştırılan büyüklüktür. Birimler kartlar arası tam karşılaştırılabilir değil. Sıra önce **bağımlılıkla** belirlendi, skor bunu doğrulamak içindir.

| Sıra | Kart | Hedef (ölçülmüş) | E[\|·\|] (aralık) | P(net karar) | Maliyet | Skor | Onay |
|---|---|---|---|---|---|---|---|
| 1 | **H03b** kmeans taze-seed (s10–19 ↔ K0) | H03 İNCELE kapanışı: Δ̄ +1.95 gerçek mi (kazananın laneti, CR tavanı) | Δ̄_taze 1.2 (+0.6…+2.0) | P(TUT) 0.70 | 1.19 | **0.71** | gerekmez* |
| 2 | **H04** `kmeansrast` (ablasyon, s10–19, CR/TREC/AG) | kmeans mekanizması: merkezlik mi, kapsama mı (AG Sci/Tech +8.8, TREC DESC +8.5'in kaynağı) | \|Ā\| 1.3 (−2.5…−0.5) | 0.65 (TUT veya ÖLDÜR) | 1.29 | **0.65** | gerekmez* |
| 3 | **H05** `temizrast10` (ablasyon, s0–9, CR/AG) | H01 TUT koşulu: CR s8 kurtarması (0.778 → 0.858) işaretli örneklerden mi | \|B̄\| 0.6 (0…+1.2); m_CR +3…+8 | 0.70 | 0.90 | **0.47** | gerekmez* |
| 4 (koşullu) | **H06** `vekil8min` (anti-vekil, s0–9, 4 veri) | H02 nedenselliği; ρ≈0 bulgusunun doğrudan testi | \|Q̄\| 0.3 (−0.65…0) | 0.95 (ikili kural) | 1.56 | **0.18** | gerekmez* (bütçe) |

\* Protokol, veri ve split değişmiyor. Val-kalibre tavan (CR 0.904 → 0.909, +0.5 puan gevşetme; AG 0.880 aynı) kullanıcıya bildirilir (`tur2-plan.md`).

**Neden bu sıra:**
- **H03b birinci.** H04'ün ebeveyni H03b'nin s10–19 koşumlarıdır. Ayrıca H03b ÖLDÜR çıkarsa H04'ün tam aşaması iptal edilir (erken kapı, ≈62 dk tasarruf). Kod değişmediği için ön-uçuş yoktur ve hemen başlayabilir. Tur 2'nin tek performans kartıdır; durma sayacını bu belirler.
- **H04 ikinci.** Makalenin mekanizma satırıdır. Tur 1'in en güçlü bulgusunu (kmeans) açıklar. Kazananın lanetinden kaçınmak için tahlilin önerdiği s0–9 yerine s10–19'da koşulur.
- **H05 üçüncü.** Mevcut tek TUT'un (H01) koşuludur. Ucuzdur (0.90 sa) ve kodu hazırdır. Skoru H04'ten düşüktür, çünkü H01'in etkisi küçük (Δ̄ +0.66) ve makaledeki ağırlığı daha az.
- **H06 dördüncü ve koşullu.** Tahlil H02'yi tur 2'de en düşük öncelik olarak işaretledi. Mekanizma zaten desteksiz (ρ≈0). Kart, kullanıcı kuralına yanlılık düzeltmesi ekler (Q̄ ≤ −0.5).
- **Kart sayısı:** tur başına ≤3 yeni kart kuralına uyulur. H03b H03'ün kapanışıdır; yeni kartlar H04, H05 ve H06'dır.

**Öldürülen kartlar:** yok. H02'nin ölümü H06'ya, H01'in TUT'unun düşmesi H05'e bağlıdır; ön-kayıtlı kurallar ilgili kartlarda.

**Tur 3 adayları (kart değil):**
- AL/belirsizlik (katalog #3, haritanın zorunlu satırı).
- Sonuca göre: H04 TUT ise "saf tipiklik"; ÖLDÜR/KARMA ise "küme-içi en uzak üye" ya da Z3 hibriti.
- temiz10 taze-seed (≈52 dk).
- H06 hayatta kalırsa vekil8 taze-seed.
- Birleşim kartı yalnız H01 ve H03 ikisi de TUT'ta kalırsa (H03b TUT + H05 TUT/4a).
- A8 öncel düzeltmesi.
- Z2 TREC bütçe dağıtımı (KULLANICI ONAYI GEREKİR).

---

## Tur 3 sırası (2026-10-04; kullanıcı kararı "planladıklarını atlama"; ayrıntı `tur3-plan.md`)

**Tur 2 durumu:**
- H03b **TUT**: kmeans taze seed'de tekrarlandı (Δ̄_taze +1.72; TREC/AG anlamlı, CR/SST-2 yok). H03'ün İNCELE'si kapandı.
- H04 **TUT**: merkezlik gerekli, kazancın ≈%90'ı tipiklikten (π̄ +0.12).
- H05 **TUT**: temiz10'un kuyruk etkisi işaretli örneklere özgü. H01 TUT kalır; koşul (b) taze seed açık.
- H06 **koşuyor**: H02'nin akıbeti belli değil. Tur 3 kartları H06'ya bağlı değil.
- Öldürülen kart yok.

Öncelik tanımı tur 2 ile aynıdır. Sıra önce zorunluluk (K5 ön koşulu, katalog satırı), sonra skorla belirlendi.

| Sıra | Kart | Hedef (ölçülmüş) | E[\|·\|] (aralık) | P(net karar) | Maliyet | Skor | Onay |
|---|---|---|---|---|---|---|---|
| 1 | **H07** temiz10 taze-seed (s10–19 ↔ K0 + R20; H01 kapanışı) | H01'in ortalama kazancı (Δ̄ +0.66, veri başına anlamsız, CR kısmı tek olay) gerçek mi | \|Δ̄_taze\| 0.3 (−0.2…+0.6) | 0.65 | 1.13 | 0.17 | gerekmez |
| 2 | **H09** `belirsiz4` soğuk-başlangıç breaking-ties (s10–19 ↔ K0, 4 veri) | Katalog #3; sınır hataları (AG Sci/Tech↔Business %48.5, TREC DESC↔ENTY) — ve Z1 riski | \|Δ̄_taze\| 0.8 (−2.0…+0.5) | 0.83 | 1.45 | **0.46** | gerekmez |
| 3 | **H08** BİRLEŞİM `kmeanstemiz` (s10–19 ↔ kmeans, 4 veri) | kmeans'te kalan kuyruk (CR min 0.870, CR'de rastgeleye üstünlük yok); iki mekanizma örtüşüyor mu | \|C̄\| 0.25 (−0.3…+0.5) | 0.75 | 1.48 | 0.13 | gerekmez |
| 4 (koşullu) | **H10** `tipik8` saf tipiklik (s10–19 ↔ kmeans, CR/TREC/AG) | 2×2'nin son hücresi: kapsama gerekli mi (AG π 0.48, TREC π 0.15) | \|T̄\| 1.0 (−2.5…+0.3) | 0.70 | 1.33 | **0.53** | gerekmez |

**Hiçbir kart protokol, split, metrik ya da veriyi değiştirmiyor → KULLANICI ONAYI GEREKMEZ.** Val-kalibre tavan (CR 0.909 / AG 0.880) aynen kullanıldı.

**Neden bu sıra:**
- **H07 birinci.** K5'in zorunlu ön koşulu, kod değişmedi, H06 bitince hemen başlar. Skoru düşük ama sıralama dışı bir zorunluluk.
- **H09 ikinci.** Haritanın zorunlu satırı ve skoru yüksek. Yeni kod ve riskli alt sınır içerdiği için erken koşar (teşhise zaman kalır).
- **H08 üçüncü.** Kullanıcı paketinde açıkça istendi. M2 bakımından H07'ye bağımlı değil: ebeveyn TUT olan kmeans, değişiklik tek. H07 başarısız olursa yalnız adı "birleşim"den "kmeans'e marj filtresi"ne döner.
- **H10 dördüncü ve koşullu.** Skoru en yüksek, ama paket ≈4 GPU-sa tavanını aşıyor (a–c 4.07). Ön-kayıtlıdır ve tur 3d ya da tur 4'ün ilk kuyruğu olarak koşulur.
- **Kart sayısı:** H07 kapanıştır (tur 2'deki H03b emsali). Yeni kartlar H08, H09 ve H10'dur (≤3). "Alt örneklemsiz kmeans" (H03 ablasyon (b)) bu yüzden tur 4'te kartlaşır (H11 adayı).

**Öldürülen kartlar:** yok. H02'nin akıbeti H06'ya bağlıdır ve tur 3'te vekil ailesinden kart yoktur. Önceki adaylardan kartlaşmayanlar:
- "küme-içi en uzak üye" ve Z3 hibriti: yalnız H04 ÖLDÜR/KARMA çıksaydı açılacaktı. H04 TUT aldı, bu yüzden düştü.
- A8 öncel düzeltmesi: seçim kolları CR kuyruğunu kapattı (kmeans CR min 0.870). Önceliği düşük kaldı.
- Z2 ve etiketsiz-havuz: KULLANICI ONAYI GEREKİR; kullanıcı istemedi.

**Tur 4 adayları (kart değil):**
- H10 (tur3d'de koşmadıysa).
- **H11 `kmeanstam`** alt örneklemsiz kmeans (H03 ablasyon (b); CR/TREC/AG s10–19; ≈1.3 GPU-sa) — ablasyon tablosunun eksik kolu.
- Koşullu: H08 TUT → kmeanstemiz s0–9 taze seed; H10 (3+) → tipik8 s0–9 taze seed; H02 HAYATTA → vekil8 taze seed.
- **A12 varyans ayrıştırması** (katalog #5): ≈ +1.5 GPU-sa bütçe artışı olmadan sığmıyor → KULLANICI KARARI.

---

## Tur 4–6 sırası (2026-10-04; kullanıcı kararı "en iyiyi yakalamaya çalışalım", A/C/B ONAYLI, bütçe 28 GPU-sa, sıra A → C → B; ayrıntı `tur4-plan.md`)

**Tur 3 sonrası durum (yazım anında):**
- H06 kapandı: **H02 HAYATTA**, İNCELE sürüyor (D̄ +4.51, Q̄ −3.45). Asimetri bulundu: vekil kötü kümeyi ayıklıyor (alt verim ≈ 1.0), iyiyi seçmiyor (üst 0.38).
- Tur 3 (H07/H09/H08) koşuyor. **Bu bölümdeki hiçbir kart tur 3 sonucuna bağlı değil.** Yalnız tur 6'nın koşullu kolları bağlıdır.
- Öldürülen kart yok.

Öncelik tanımı tur 2–3 ile aynıdır. Sıra önce **kullanıcı kararıyla** (A → C → B), sonra hazırlık ve bağımlılıkla belirlendi.

| Sıra | Tur / kuyruk | Kart | Hedef (ölçülmüş) | E[\|·\|] (aralık) | P(net karar) | Maliyet (üst / bekl.) | Skor | Onay |
|---|---|---|---|---|---|---|---|---|
| 1 | 4 / tur4a | **H12** `kmeansvret` (A): kmeans + vekil-ret | kmeans'te kalan kuyruk (min CR 0.870, TREC 0.787); H06 alt-kuyruk verimi ≈ 1.0 | \|C̄\| 0.15 (−0.2…+0.6) | 0.85 | 1.38 / 0.45 | 0.28 | gerekmez |
| 2 | 4 / tur4b | **H13** MiniLM gövdesi (C): kmeans ↔ rastgele, seçim MPNet'le aynı | Kmeans kazancı (Ḡ +1.72) gövdeye özgü mü? (genelleme) | \|Ḡ^m\| 1.7 (+0.5…+3.0) | 0.75 | 1.05 / 0.85 | **1.50** | **tavan teyidi önerilir** |
| 3 | 4 / tur3d | **H10** `tipik8` (tur 3'ten taşındı) | 2×2'nin son hücresi | \|T̄\| 1.0 | 0.70 | 1.33 / 1.26 | 0.56 | gerekmez |
| 4 | 4 / tur4d | **H16** vekil8 taze-seed (H02 kapanışı) | H02'nin ortalama iddiası (P̄ +1.06, seçilmiş seed'ler) | \|Δ̄\| 0.6 (+0.2…+1.0) | 0.65 | 1.20 / 1.14 | 0.34 | gerekmez (CR 0.904; 0.909 için onay) |
| 5 | 4 / tur4e | **H15** varyans ayrıştırması (A12, katalog #5) | std'nin seçim ↔ eğitim bileşenleri karışık; kmeans std düşüşünün kaynağı | \|1 − R_seç\| 0.75 | 0.60 | 1.32 / 1.25 | 0.36 | bütçe onaylı (+1.5) |
| 6 | 5 / tur5a + 5b | **H14** N-ölçekleme 4/16 (B), CR/TREC/AG | Kmeans kazancı N ile küçülüyor mu (PATRON vanilla ↔ prompt çelişkisi) | \|D\| 1.5 (−0.5…+3.5) | 0.70 | 4.87 / 4.63 | 0.23 | **PROTOKOL: onay alındı; tavan teyidi önerilir** |
| 7 | 5 / tur5c | **H11** `kmeanstam` alt örneklemsiz kmeans | H03 ablasyon (b): %50 alt örneklem bedel mi | \|H̄\| 0.3 (−0.5…+0.8) | 0.85 | 1.30 / 1.24 | 0.21 | gerekmez |

**Neden bu sıra:**
- **H12 birinci (kullanıcı: A önce).** GPU maliyeti, tur 3 sırasında CPU'da yapılabilen aşama 0'a bağlıdır. P(UYGULANAMAZ) ≈ 0.45 olduğu için en olası maliyet sıfıra yakındır. Dürüst beklenti: kmeans'i geçme olasılığı düşük (P(TUT) ≈ 0.08). Kartın asıl değeri "kmeans ve vekil-ret aynı kuyruğu mu hedefliyor?" bulgusudur.
- **H13 ikinci (kullanıcı: C).** Skoru da en yüksektir. Seçim MPNet'le sabit tutulduğu için tek-değişken temizdir.
- **H10 ve H16** kodsuz ya da kodu hazır kartlardır; H13/H15'in köprü değişiklikleri hazırlanırken GPU'yu boş bırakmazlar.
- **H15** tur 4'ün sonundadır. Kullanıcı varyans ayrıştırmasını "tur 4" diye planladı ve bütçesini onayladı.
- **H14 tur 5'te (kullanıcı: B en son).** Paketin en pahalı kartıdır. CR hücreleri ayrı kuyrukta (tur5b) tutulur ve düşürülebilir.
- **H11 en sonda.** Düşürülebilir ablasyondur (bütçe bekçisi, `tur4-plan.md` §4).
- **Kart sayısı:** tur 4'te yeni kartlar H12, H13, H15 (3); H10 taşınan, H16 kapanış. Tur 5'te yeni kartlar H14, H11 (2). Tur 6'da yeni kart yok, yalnız koşullu taze doğrulamalar.

**Bütçe:** tur 3 sonrası kalan 12.43 (üst) / 12.63 (bekl.). Tur 4 + 5 + K5 yedeği 13.25 / 11.62. Beklenen senaryoda +1.0 GPU-sa tur 6'ya kalır. Üst sınırda −0.82; H11 düşürülerek kapatılır.

**Öldürülen / kapanan kartlar:**
- Yeni öldürülen yok.
- H02 → kapanışı H16.
- H03 ablasyon (b) → H11; (d) → H15.
- Kartlaşmayan: "rastgele + vekil-ret" (ebeveyn rastgele; beklenen kazanç vekil8'in +1.06'sını aşmaz, kmeans +1.72 → en iyi hedefine katkısı yok).
- Açılmayanlar: A8, Z2 ve etiketsiz-havuz (Z2/etiketsiz KULLANICI ONAYI GEREKİR; istenmedi).

**Ek (2026-10-04 23:29, tur 4 kapanışı, kullanıcı kararı):** H13 → "TUT-bayraklı (beyanlı)". **H13b** (MiniLM body lr 2e-5 → 1e-4, SST-2/CR, iki kol, s10–19; kuyruk `tur4f`, ≈ 0.3 GPU-sa üst) açıldı. Protokol-duyarlılık ablasyonu: H13'ün SST-2/CR yönünü teyit eder ya da kapsamını daraltır. Beklenen |Ḡ^lr| 0.8, B̄^lr +3.5; P(karar bilgilendirici: TEYİT/ZAYIFLATIR) ≈ 0.70. Protokol onayı gerekmez.

**Ek (2026-10-05 20:10, tur 6 — dış baseline turu, hakem tur 1 §M7, kullanıcı kararı; YALNIZ VAL, s10–19, kuyruk `tur6`, bütçe ≈ 2.5 GPU-sa):**

| Sıra | Tur / kuyruk | Kart | Hedef | E[\|·\|] (aralık) | P(net karar) | Maliyet (üst / bekl.) | Skor | Onay |
|---|---|---|---|---|---|---|---|---|
| 8 | 6 / tur6 | **H18** `kcenter` (dış: Core-set k-center greedy, sınıf içi; ebeveyn K0) | M7: saf kapsama uç noktası; "kmeans kazancı kapsamadan değil temsilcilikten" | \|K̄\| 3.0 (−6…−1) | 0.85 | 1.58 / 1.25 | **2.04** | kullanıcı kararı (M7) |
| 9 | 6 / tur6 | **H17** `typiclust` (dış: TypiClust kNN tipikliği, kmeans kümeleri; ebeveyn kmeans) | M7: "Neden TypiClust ile kıyaslamadınız?" — küme içi temsilci kuralı | \|Ȳ\| 0.4 (−0.8…+0.5) | 0.65 | 1.25 / 1.25 | 0.21 | kullanıcı kararı (M7) |

- Sıra skor için verildi; ikisi aynı kuyrukta, seed başına iç içe koşar (`tur6`: duman 2 + ön-uçuş 4 + tam 80 = 86 satır). Bilgi değeri skordan bağımsız: H17'nin olası en değerli sonucu DENK (dış baseline'a karşı kmeans iddiası korunur), H18'inki DOĞRULANDI.
- Test açılmaz; ikisi de makalede "yalnız val, s10–19" diye raporlanır (M7 düzeltme seçeneği 1). Havuz düzeyi TypiClust/ProbCover/Vote-k kapsam dışı → Sınırlılıklar.
- Bütçe: tur 6 ≈ 2.5 beklenen / 2.8 üst GPU-sa (kullanıcı ≈ 2.5). Aşım riski AG k-center eğitim süresinde; aşama 2 ön-uçuşu AG süresini ölçer.
