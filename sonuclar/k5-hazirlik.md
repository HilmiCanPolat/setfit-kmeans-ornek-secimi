# K5 Hazırlığı — test kilidi açılmadan önce (sabah kullanıcıya)

*2026-10-05 · deney-tahlilci. **Test kilidi AÇILMADI.** Bu dosyayı hazırlarken hiçbir `preds_test_kilitli.csv`, `test_kilitli.json` ya da `test.parquet` okunmadı. Yalnız dosyaların var olup olmadığı denetlendi. Tüm sayılar validation'dan. Kaynaklar: `tahlil-tur{1..4}.md`, H01–H16 kart Sonuç'ları, `tur4-plan.md` §8, `replikasyon.md`.*

**Kısa özet:**
- Kazanan **kmeans** (değişmedi). İkinci aday vekil8. Önerilen yöntem **A+**: kilitli dosyalar tek seferde açılır ve 8 koşumla determinizm teyit edilir (≈ 0.23 GPU-sa).
- Test, **tur 5 bittikten sonra** açılmalı. Gerekçe: tur5c'deki H11 yeni bir kazanan adayı üretebilir.
- Sizden beklenen 6 karar en altta (§6).

---

## 1. Makale ana tablosu adayları (val; test sütunu K5'te dolacak)

### 1.1 Birincil: kmeans ↔ R20 (n = 20, seed-eşli; tahlil-tur2 §2)
| Veri | kmeans (n=20) | R20 (n=20) | Δ [boot %95] | eşli t Holm4 | yansız yarı (s10–19, vs K0) | std oranı |
|---|---|---|---|---|---|---|
| SST-2 | 0.8866 ± 0.0128 | 0.8858 ± 0.0159 | +0.08 [−0.69, +0.89] | 0.848 | −0.36 | 0.80 |
| CR | 0.9036 ± 0.0143 | 0.8901 ± 0.0312 | +1.35 [+0.16, +2.93] | 0.160 | +0.06 | 0.46 |
| TREC | 0.8120 ± 0.0165 | 0.7838 ± 0.0322 | **+2.83** [+1.35, +4.31] | **0.0055** | +3.19 | 0.51 |
| AG | 0.8597 ± 0.0113 | 0.8290 ± 0.0246 | **+3.08** [+2.03, +4.35] | **0.0003** | +3.97 | 0.46 |
| **Δ̄** | | | **+1.83** (80-çift z-W p = 4.1e−6) | | +1.72 | |

*Düzeltme (2026-10-05, deney-tahlilci): SST-2 "yansız yarı" −0.35 → **−0.36**. Ham değer −0.3555; önceki sürüm aşağı yuvarlamıştı. tahlil-tur2 ve `ablasyon.csv` −0.36 veriyor (`ablasyon.md` §5). Başka hücre değişmedi.*

s0–9 yarısı, kmeans'in seçildiği turun verisi (kazananın laneti). Bu yüzden makale s0–9 ve s10–19 satırlarını ayrı verir. "Anlamlı" ifadesi yalnız TREC ve AG için kullanılır.

### 1.2 İkincil satırlar (val, n = 20 ↔ R20)
| Kol | Ne | Δ̄ vs R20 | Not |
|---|---|---|---|
| **vekil8** (H02/H16 TUT) | Vekil argmax, 8 aday | **+1.01** (SST-2 +0.71, CR +1.48, TREC +0.22, AG +1.62) | Bilgi bütçesi ≈ 2000 havuz etiketi; "oracle-etiketli havuz" bloğunda yer alır |
| temiz10 (H01 TUT, H07 DOĞRULANDI) | Marj alt %10 eleme | s10–19 +0.35 | İddia yalnız AG kuyruğu/min |

### 1.3 Ablasyon tablosu (val, s10–19, 2×2 + filtreler)
| Kol | CR | TREC | AG | Kart |
|---|---|---|---|---|
| K0 (rastgele) | 0.8970 | 0.7810 | 0.8217 | kontrol |
| kmeansrast (yalnız kapsama) | 0.8820 | 0.7858 | 0.8408 | H04 |
| tipik8 (yalnız merkezlik) | 0.8947 | 0.7090 | 0.8454 | H10 |
| kmeans (ikisi) | 0.8976 | 0.8129 | 0.8614 | H03b |
| kmeanstemiz (kmeans + marj) | 0.8991 | 0.8134 | 0.8651 | H08 ÖLDÜR |
| vekil8min (anti-vekil, s0–9) | Q̄ −3.45 vs R20 | | | H06 |

Yalnız val'de kalan bulgular (test'e taşınmaz; tur4-plan §8): H13/H13b (MiniLM), H14 (N-ölçekleme, tur 5), H15 (varyans ayrıştırması: R_seç 0.19), H09 (belirsizlik, ÖLDÜR), H12 (UYGULANAMAZ).

## 2. Test kilidi açılacak kollar (öneri)

Kilitli dosyaların varlığı denetlendi: kmeans 80/80, baseline 40/40, rastgele_taze 40/40, vekil8 80/80, temiz10 80/80, kmeansrast 30/30, tipik8 30/30, kmeanstemiz 40/40, vekil8min 40/40, temizrast10 20/20 (s0–9) + 10 (AG s10–19).

| Öncelik | Kol (seed) | Aile (Holm, önceden yazılır) | Neden |
|---|---|---|---|
| **1 — zorunlu** | **kmeans** s0–19 × 4 veri | **Aile 1 (birincil):** kmeans ↔ R20, n = 20 seed-eşli, eşli t + Wilcoxon, Holm4. Toplu 80-çift z-Wilcoxon. | Kazanan. Tez buna dayanıyor. |
| **1 — zorunlu** | **R20** = baseline s0–9 + rastgele_taze s10–19 × 4 | Aile 1 | Kontrol. Rakibin (SetFit rastgele) test değeri literatür toleransıyla da kıyaslanır (§5 C). |
| **2 — önerilen** | **vekil8** s0–19 × 4 | **Aile 2 (ikincil):** vekil8 ↔ R20, Holm4 | H16 TUT. Kart vekil8'in makaleye n = 20 "ortalama kazanç" iddiasıyla girmesini öngörüyor; iddianın test karşılığı olmalı. |
| **2 — önerilen** | **kmeansrast, tipik8** s10–19 × {CR, TREC, AG} (K0 Aile 1'de zaten açık) | **Aile 3 (ablasyon, betimsel):** her kol ↔ K0, Holm6. Etkileşim I_TREC tek ön-kayıtlı test. | Mekanizma iddiasının (merkezlik × kapsama; TREC I +9.9) test'te tutarlılığı. K5 sözleşmesi "ablasyon tutarlı" koşulunu istiyor. |
| 3 — isteğe bağlı | temiz10 s0–19 (yalnız AG min/kuyruk), kmeanstemiz s10–19, vekil8min s0–9 | Yalnız rapor, Holm dışı | Başarısız denemeler (D4) ve kuyruk satırları için. Açılmazlarsa makalede "val" diye işaretlenir. |
| açılmaz | MiniLM, H14, H15, belirsiz4, kmeansvret | — | tur4-plan §8: val bulgusu olarak kalır. Açılırlarsa aile genişler ve önceden yazılması gerekir. |

**Öneri:** öncelik 1 + 2 açılsın (300 koşumun kilitli dosyaları: 160 + 140; yalnız CPU). Öncelik 3 için kullanıcı kararı gerekir. Aileler ve test istatistikleri, açmadan önce `scripts/k5_test_ac.py` içinde sabitlenir (betik henüz yazılmadı; yazım deney-yürütücü ya da şefin işi). Betik ilk koşuda sonuç dosyasını yazar ve kilit bayrağı koyar; ikinci koşum reddedilir (D1: test bir kez).

## 3. Test açma yöntemi

| Seçenek | Ne | GPU-sa | Artı | Eksi |
|---|---|---|---|---|
| A | Kilitli dosyalar (koşum anında üretilmiş test tahminleri) önceden yazılmış betikle tek seferde açılır | 0 (CPU ≈ 15 dk) | Ucuz; test bir kez | Test tahminlerinin bugünkü kodla aynı modelden geldiği doğrudan kanıtlanmıyor (s0–9 koşumları tur 1 kodu) |
| **A+ (tasarımcı önerisi, ÖNERİLEN)** | A + determinizm teyidi: s10 × {kmeans, rastgele_taze} × 4 veri = **8 yeniden koşum** (`-test` son ekli varyant). Yeniden koşumun `val_accuracy` ve `preds_val.csv` değeri ile `preds_test_kilitli.csv` dosyasının **hash'i** asıl koşumla karşılaştırılır. Hash kıyası test değerini görmeden yapılır, test açılmadan önce. | ≈ 0.23 | Kilitli tahminlerin yeniden üretilebilir olduğunu test değerine bakmadan kanıtlar; K5 yedeğine (0.80) sığar | s0–9 (tur 1 kod sürümü) kapsanmaz |
| A++ | A+ ile aynı, ayrıca s0 × {kmeans, baseline} × 4 = 8 koşum daha (tur 1 kod sürümünü kapsar) | ≈ 0.46 | İki kod dönemini de kapsar | Reaper/yeniden koşum payı 0.80 − 0.46 = 0.34'e iner. tur5 bütçesi ×1.14 aşarsa sığmayabilir |
| B | Tüm test kollarını `-test` varyantlarıyla baştan koşmak (öncelik 1 + 2: 160 + 80 + 60 koşum) | ≈ 8 | Tam bağımsız test koşumu | **Bütçeye sığmaz** (kalan ≈ 7.3, tur 5 dahil değil) |
| C | Yalnız taze yarıyı (s10–19) yeniden koşmak (kmeans + K0, 80 koşum) | ≈ 2.2 | Kazananın laneti olmayan yarı | Bütçeye sığmaz (tur 5 sonrası bakiye ≤ 0.67) |

- **Mevcut determinizm kanıtı (A+'yı destekliyor):** k3-baseline s0/s1 üç kuyrukta birebir aynı. H08'de 22 plasebo seed bit düzeyinde aynı. tur4e regresyonunda (bugünkü kod) `kmeans_<v>` s10, val + macro-F1 + `preds_val` baytlarıyla 3/3 aynı. tur4f aşama 1'de preds hash aynı. Kod değişiklikleri (`--grad-ckpt`, `--body-lr`, `--secim-seed`, `--govde`) varsayılan yolda davranışı değiştirmedi.
- **Zamanlama:** A+'nın 8 koşumu GPU ister. tur 5 bitmeden başlatılamaz (tur5a şu an koşuyor). Test açma tur5c'den sonra yapılmalı: H11 (kmeanstam) "yeni kazanan adayı" olursa doğrulaması K5'ten önce gelir (tur4-plan §4 öncelik istisnası). Bu durumda bütçe yetmeyebilir ve kullanıcı kararı gerekir.
- **Önkoşullar** (tahlil-tur2 §8): (1) kazanan yalnız val ile ve yazılı olarak dondurulur (bu dosya + tur 5 kapanışı); (2) taze doğrulamalar tamam (kmeans ✓, vekil8 ✓, temiz10 ✓ AG); (3) durma kuralı ya da bütçe tetiklenmiş olmalı (tur 5 sonu, kullanıcı kararı); (4) **kullanıcı onayı.**

## 4. CR "8 = 64" sorusu (yalnız test'te)
- Val tavanı (0.904 / 0.909) bu iddia için val'de kurulamaz (tahlil-tur2 §8).
- Test'te kmeans CR ortalaması, Tunstall 2022 Tablo 2'deki SetFit N=64 CR test değeriyle (0.904) **bir kez, betimsel** kıyaslanır. Holm ailesine girmez.
- Val'de kmeans CR n=20 ort. 0.9036, vekil8 0.9049.

## 5. Üç çıkış için ön değerlendirme (test görülmeden; yalnız val ve tasarım)

| Çıkış | Koşul (K5 sözleşmesi) | Val'e göre durum | Ön tahmin |
|---|---|---|---|
| **A GEÇTİ** | Aile 1'de anlamlı + pratik marj + bayraksız + ablasyon tutarlı | TREC/AG val'de Holm4 < 0.01, marj 2.8–3.1 puan, yansız yarıda +3.2/+4.0. Test kümeleri büyük (TREC 500, AG 7600; val 536/1000), test gürültüsü val'den küçük ya da eşit. Ablasyon (2×2) val'de tutarlı. | **En olası** (kabaca 0.6–0.7; öznel). Biçimi "2/4 veri": TREC + AG anlamlı, SST-2/CR etkisiz |
| **B ANLAŞILDI-GEÇEMEDİ** | Test'te anlamlılık kaybı ya da yalnız bir veri; mekanizma açıklaması var | Val→test düşüşü olursa açıklama hazır: SST-2/CR doygunluk (seçim etkisi yok, 2×2 ve H15), varyans > etki (CR R_seç ≈ 1), "tek şampiyon yok" (vekil8 duygu, kmeans konu/soru tipi) | 0.25–0.35 |
| **C TEKRARLANAMADI** | Replikasyon SARI/KIRMIZI kaldı ya da protokol farkı ölçüldü | Rakip replikasyonu CR/AG YEŞİL; SST-2/TREC kullanıcı onaylı SARI (literatürde karşılaştırılabilir çok-seed değeri yok). Test'te R20'nin CR/AG değeri literatür toleransı dışında çıkarsa (CR 88.5 ± 1.9, AG 82.9 ± 2.8; Tunstall 2022 T2) ya da A+ hash teyidi tutmazsa bu çıkış gündeme gelir. | ≤ 0.1 |

**Tez cümlesi taslakları (karar sizin):**
- **A:** "8-shot SetFit'te sınıf içi k-means merkezlerinden seçim, çok-modlu verilerde (TREC, AG News) rastgele seçimi test'te x/y puan geçiyor ve seçim kaynaklı varyansı %85–90 azaltıyor. Kazanç merkezlik × kapsama etkileşiminden geliyor; duygu verilerinde seçim etkisi yok."
- **B:** "8-shot SetFit'te seed varyansının %76–97'si hangi 8 örneğin seçildiğinden geliyor. Ancak hiçbir seçim stratejisi dört veride birden rastgeleyi geçmiyor: kazanç veri türüne bağlı (kmeans konu/soru tipi, vekil duygu)."
- **C:** "SetFit'in 8-shot sonuçları seçim protokolüne duyarlı; replikasyon farkı X puan."

**Katkı listesi (her çıkışta ortak):**
1. Seçim × eğitim-seed varyans ayrıştırması (H15).
2. Merkezlik × kapsama 2×2 ve TREC'te şablon yığılması (H10).
3. Vekil "kötüyü tanır, iyiyi seçmez" asimetrisi ve argmax'ın ≈ +1 puanı (H06/H16).
4. Seçim kazancının gövdeye aktarılması (H13).
5. Başarısız denemeler: marj filtresi + kmeans, vekil-ret, belirsizlik.
6. (Tur 5) N-ölçekleme.

## 6. Sabah kullanıcı kararları (gece yetkisinin dışında)
1. **Test açma yöntemi:** A / **A+ (önerilen)** / A++. B ve C bütçeye sığmıyor.
2. **Açılacak kollar:** öncelik 1 + 2 (önerilen). Öncelik 3 (temiz10 / kmeanstemiz / vekil8min) açılsın mı?
3. **Holm aileleri:** Aile 1 (birincil) / Aile 2 (vekil8) / Aile 3 (ablasyon, betimsel). Onay ya da değişiklik.
4. **Zamanlama:** test, tur 5 (tur5a → tur5b → tur5c) bittikten sonra mı açılsın (önerilen)? Yoksa H11 beklenmeden kazanan şimdi mi dondurulsun?
5. **H10 "TUT-bayraklı (kapsama gerekli)"** teyidi (tahlil-tur4 §3.4).
6. **Durma sayacı tanımı:** bilgi notu. Gevşek okuma 0/2 (H16 +0.95), katı okuma 2/2. Kullanıcı kararı gereği tur 5 → K5. Değişiklik gerekmez.
