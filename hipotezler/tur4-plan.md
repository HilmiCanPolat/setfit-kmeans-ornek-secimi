# Tur 4–6 Planı — 1.7 · Hangi 8 Örnek? (K4a, hipotez-tasarımcısı)

*2026-10-04. Girdi: kullanıcı kararı (2026-10-04, "en iyiyi yakalamaya çalışalım"; üç ek deney A/C/B ONAYLANDI; bütçe 21.5 → **28 GPU-sa**; sıra **A → C → B**, tur 3 bitince), `tahlil-tur2.md` §5 (H06: vekil kötüyü ayıklar, iyiyi seçmez) ve §8, `tur3-plan.md` §4–5, H01–H10 kartları, `literatur-cipa.md`.
Kartlar koşumdan önce yazıldı (M1). Kod yazılmadı, koşum başlatılmadı. **Tur 3'ün (H07/H08/H09) hiçbir sonucu bu kartlarda kullanılmadı.** Hiçbir kartın ebeveyni ya da kuralı tur 3'e bağlı değil. Bağımlılıklar yalnız tur 6'nın koşullu kollarındadır (§2).*

## 1. Kartlar ve tur bölünmesi (tur başına ≤ 3 yeni kart)

| Tur | Yeni kart (≤3) | Taşınan / kapanış (yeni sayılmaz) | Not |
|---|---|---|---|
| **4** | **H12** (A, kmeans + vekil-ret), **H13** (C, MiniLM gövdesi), **H15** (varyans ayrıştırması) | H10 (tur 3'te ön-kayıtlı, tur3d kuyruğu hazır), **H16** (H02 kapanışı: vekil8 taze-seed; H07 emsali, yeni hipotez değil) | Kullanıcı sırası korunur: A, sonra C. Varyans ayrıştırması kullanıcının "tur 4'te" planına uyar. |
| **5** | **H14** (B, N-ölçekleme 4/16), **H11** (alt örneklemsiz kmeans) | — | B, A ve C'den sonra gelir. H11 düşürülebilir bütçe kalemidir (§4). |
| **6** (koşullu) | yok | Yalnız taze-seed doğrulamaları ve koşullu ablasyon kolları (§2.3) | Yeni kazanan adayı çıkarsa. Aksi hâlde K5. |

Tur sınırı: 8 turun 6'sı. K5 en geç tur 6'dan sonra.
**Numaralandırma:** H11, önceki planlarda "H11 adayı" diye anılan kmeanstam'a verildi. A/C/B sırasıyla H12/H13/H14'tür.
H02'nin kapanışı kullanıcının H07'deki "kapanış kartı yeni numara alır" tercihine uyar: H02b değil, **H16**.

| Kart | Ne | Ebeveyn | Veri × seed | Tek değişken (özet) |
|---|---|---|---|---|
| H12 | `kmeansvret` | kmeans s10–19 | 4 × s10–19 | Kmeans kümesinin vekil skoru τ_v'nin altındaysa (vekil8 s0–9 rastgele aday skorlarının alt 1/8'i) en çok C konum aynı kümenin sıradaki merkez üyesiyle takas edilir |
| H13 | `minilm_{rastgele,kmeans}` | K0 / kmeans s10–19 | 4 × s10–19 × 2 kol | Eğitim gövdesi MPNet → all-MiniLM-L6-v2; **seçim MPNet'le birebir aynı** |
| H15 | `varayr_{rastgele,kmeans}` | K0 / kmeans s10–12 | 3 × 3 küme × 2 yeni eğitim seed'i × 2 kol | Seçim seed'i sabit, eğitim seed'i değişir (`--secim-seed`) |
| H10 | `tipik8` | kmeans s10–19 | 3 × s10–19 | Kümeleme yok, sınıf merkezine en yakın 8 (tur 3'te yazıldı) |
| H16 | `vekil8` s10–19 | K0 s10–19 | 4 × s10–19 | Seçim rastgele → vekil8 (kod değişmez) |
| H14 | `{rastgele,kmeans}_n{4,16}` | N = 8 karşılıkları s10–19 | 3 × 2 N × 2 kol × s10–19 | N = 8 → {4, 16} (**protokol; kullanıcı onaylı**) |
| H11 | `kmeanstam` | kmeans s10–19 | 3 × s10–19 | %50 alt örneklem → tam sınıf havuzu |

## 2. Kuyruk bölünmesi (deney-yürütücü / şef önerisi)

### 2.1 Tur 4

| Sıra | Kuyruk | Kart | Aşamalar | Satır (üst / beklenen) | GPU-sa (üst / beklenen) | Bağımlılık / hazırlık |
|---|---|---|---|---|---|---|
| 1 | **tur4a** | H12 (A) | **aşama 0 CPU** (`--yalniz-secim`, s0–19 × 4 = 80 seçim; val okunmaz) → duman ≤ 4 → ön-uçuş ≤ 4 → tam (değişen seed'ler + veri başına 1 plasebo) | ≤ 48 / ≈ 16 | 1.38 / 0.45 | Aşama 0 **tur 3 koşarken** CPU'da yapılabilir (boş RAM ≥ 3 GB). **Dört veride de k_v = 0 ise tur4a GPU'suz kapanır** (UYGULANAMAZ) ve tur4b hemen başlar. |
| 2 | **tur4b** | H13 (C) | model indirme (çevrimiçi, bir kez) → regresyon 1 (`--govde mpnet` CR s10 ↔ tur2a) + duman 2 → ön-uçuş 8 → tam 80 | 91 / 91 | 1.05 / 0.85 | Köprüye `--govde` eklenir. H15'in `--secim-seed` değişikliğiyle birlikte yapılıp tek regresyonla denetlenmesi önerilir. |
| 3 | **tur3d** | H10 | duman 3 → ön-uçuş 6 → tam 30 (kuyruk ve beklenti tur 3'te hazırlandı) | 39 / 39 | 1.33 / 1.26 | Tur 3'te koşulduysa bu satır düşer. |
| 4 | **tur4d** | H16 | doğrudan aşama 3 (kod değişmedi) | 40 / 40 | 1.20 / 1.14 | yok |
| 5 | **tur4e** | H15 | duman 1 → regresyon 3 (aşama 2: secim-seed = seed = 10 → kmeans s10 ile birebir) → tam 36 | 40 / 40 | 1.32 / 1.25 | `--secim-seed` köprü değişikliği |
| | **Tur 4 toplam** | | | **≤ 258 / ≈ 226** | **6.28 / 4.95** | |

### 2.2 Tur 5

| Sıra | Kuyruk | Kart | Aşamalar | Satır | GPU-sa (üst / beklenen) | Not |
|---|---|---|---|---|---|---|
| 6 | **tur5a** | H14 (B) AG + TREC | duman 4 (`--hizli`) → ön-uçuş 2 (AG N16 iki kol, VRAM/süre) → tam 80 (AG N16 → AG N4 → TREC N16 → TREC N4) | 86 | 4.23 / 4.02 | **Protokol onayı kaydı şefçe teyit edilmeden başlamaz** (§5). |
| 7 | **tur5b** | H14 (B) CR | tam 40 (kod yolu tur5a'da kanıtlandı) | 40 | 0.64 / 0.61 | Düşürülebilir (§4). Düşerse H14'ün analizi ön-kayıtlı yedek tanımla (TREC + AG) yapılır. |
| 8 | **tur5c** | H11 | duman 3 → ön-uçuş 6 → tam 30 | 39 | 1.30 / 1.24 | Düşürülebilir (§4). |
| | **Tur 5 toplam** | | | **165** | **6.17 / 5.87** | |

Ayrı kuyruk ilkesi (tur 2 dersi): her yeni kodlu kart kendi kuyruğundadır. Bir kartın yanlış alarmı ötekini durdurmaz. Hepsi çift kanalla (`kos --kademeli --paralel 1` + `izle`), `--grad-ckpt` ile koşar. Beklenti dosyası koşumdan önce yazılır (M1/M8). Her aşama kapısında `varyantlar/_ortak/denetim_tur3_kosum.py --kuyruk <ad> --asama <k>` da koşar (tek-koşum sızıntı tavanı ve alt sınırlar).
**Süre modeli (B için):** gövde adımı = 2.5·N·C. Koşum ≈ F_v + T_v·N/8, burada F_v süreç + yükleme + val/test değerlendirmesidir (CR 24, TREC 22, AG 90/100 s) ve T_v N = 8 eğitim süresidir (CR 26/28, TREC 64/52, AG 120/150 s). VRAM N'den bağımsızdır, çünkü batch 16 çift sabittir. Ayrıntılar H14 "Bütçe" satırında.

### 2.3 Tur 6 (koşullu; yeni kart yok; yalnız bütçe kalırsa)

| Tetik | Kol | GPU-sa (tahmini) | Öncelik |
|---|---|---|---|
| H12 TUT | `kmeansvret` s0–9 taze doğrulama (yalnız değişen seed'ler + plasebo) | 0.2–1.2 | 1 |
| H08 TUT (tur 3) | `kmeanstemiz` s0–9 taze | ≈ 1.2 | 1 |
| H10 (3+) | `tipik8` s0–9 taze | ≈ 1.1 | 1 |
| H11 BEDELLİ | `kmeanstam` s0–9 taze | ≈ 1.05 | 1 |
| H13 ÖLDÜR/ZAYIF | `minilm_kmeansoz` (seçim gömmesi = MiniLM) | ≈ 0.5 | 2 |
| H12 TUT | onay kolu `kmeansvretrast` | ≈ 0.3 | 3 |

Birden fazla kazanan adayı çıkarsa yalnız val ortalaması en yüksek olanın doğrulaması koşulur (val'e dayalı bir seçimdir, test'e bakılmaz). Ötekiler "doğrulanmadı" diye raporlanır.

## 3. Bütçe tablosu (GPU-saat)

| Kalem | Üst sınır | Beklenen (×0.95) |
|---|---|---|
| Toplam bütçe (kullanıcı, 2026-10-04) | **28.0** | 28.0 |
| Kullanılan (tur 2 sonu, tahlil-tur2 §7) | 11.5 | 11.5 |
| Tur 3 (tur3a–c; plan) | 4.07 | 3.87 |
| **Tur 3 sonrası kalan** | **12.43** | **12.63** |
| Tur 4: H12 1.38/0.45 · H13 1.05/0.85 · H10 1.33/1.26 · H16 1.20/1.14 · H15 1.32/1.25 | 6.28 | 4.95 |
| Tur 5: H14 4.87/4.63 · H11 1.30/1.24 | 6.17 | 5.87 |
| K5 yedeği: test açma A+ (≤ 0.34) + yeniden koşum/reaper payı (≈ 0.46) | 0.80 | 0.80 |
| **Tur 4 + 5 + K5** | **13.25** | **11.62** |
| **Bakiye** | **−0.82** | **+1.01** (tur 6 için) |
| Yeni A + B + C (H12 + H14 + H13) | 7.30 | 5.93 (hedef ≈ 6.5) |
| Önceden planlı (H10 + H16 + H15 + H11) | 5.15 | 4.89 |

- **Beklenen senaryoda paket sığıyor** ve tur 6'ya ≈ 1 GPU-sa kalıyor (bir taze doğrulama).
- **Üst sınır senaryosunda 0.82 aşım var.** Aşım, H12'nin bütün seed'lerinin tetiklenmesi ve gerçekleşmenin 1.0 olması hâlidir. §4'teki tek düşürme (H11, 1.30) aşımı kapatır.
- Kullanılan 11.5 değeri, tahlil-tur2'nin H06 dahil nihai rakamıdır. Tur 3'ün gerçekleşeni gelince bu tablo şef tarafından güncellenir.

## 4. Bütçe bekçisi (ön-kayıtlı düşürme sırası)

Her kuyruk başlamadan önce şef şunu denetler: **gerçek kalan − 0.80 (K5 yedeği) ≥ kuyruğun üst maliyeti.** Sağlanmazsa sırayla düşülür:
1. **tur5c H11** (1.30). Kart "koşulmadı" diye kapanır. Ablasyon tablosunda "alt örneklem etkisi ölçülmedi" sınırlılığı yazılır.
2. **tur5b H14-CR** (0.64). H14 analizi TREC + AG yedek tanımıyla yapılır.
3. Tur 6 kolları (öncelik sırasının tersinden).

**Öncelik istisnası:** Yeni kazanan adayının (H12/H08/H10/H11) taze doğrulaması **H11'den önceliklidir**. Doğrulama gerekiyorsa ve bakiye yetmiyorsa önce H11 düşer.
Bütçe artışı gerekirse bu kullanıcı kararıdır; bu planda istenmiyor.

## 5. Kullanıcı onayı / teyidi gerektirenler

| # | Konu | Durum | Varsayılan (onay gelmezse) |
|---|---|---|---|
| 1 | **H14 protokol değişikliği** ("sınıf başına 8" → 4/16) | KULLANICI ONAYI GEREKİR → **alındı** (2026-10-04 "evet hepsini ekle", orkestrasyon kaydı). Şef tur5a'dan önce kaydı teyit eder. | — |
| 2 | **Yeni tavanlar (eşik).** H14: kmeans kollarına mutlak CR 0.909 / AG 0.880 (N = 4/16; rastgele kolda yalnız UYARI) + göreli G(4) > +8, G(16) > +5. H13: MiniLM kollarına mutlak 0.909 / 0.880 + göreli G^m > +5 (CR/AG) / > +4 (SST-2/TREC) + gövde B_v > +3. | **Teyit önerilir.** Emsal: CR 0.904 → 0.909 kullanıcı onaylıydı. Gerekçe ve kaynaklar kartlarda (PATRON Tablo 3/4 bütçe eğrileri, Tunstall Tablo 2/5). | Kartlardaki değerler (sıkı yönde değiller; yalnız İNCELE tetikler) |
| 3 | **H16 CR tavanı** | H02'nin ön-kaydı 0.904'tür ve gevşetilmez (tahlil-tur2 §5). 0.909 ancak açık kullanıcı onayıyla kullanılır. | 0.904 |
| 4 | **Durma kuralı ↔ paket** | Tur 4'ün performans kartları yalnız H12 (vs kmeans) ve H16 (vs K0)'dır. Katı okumada sayaç tur 4 sonunda 2/2'ye çıkabilir. Kullanıcının 28 GPU-sa paket kararı tur 5'i (B) kapsıyor. | Şef, K5'i tur 5 sonrasına erteleme kararını kullanıcıya tek satırla teyit ettirir. |
| 5 | H13 model indirme | Operasyonel bilgi, onay değil. `all-MiniLM-L6-v2` bir kez çevrimiçi indirilir (`HF_HUB_OFFLINE=0` yalnız o adımda) ve revizyon pinlenir. | — |
| 6 | H12 tasarım notu (bilgi) | H02'de "üye düzeyinde vekil skoru" tanımlı değil. Kullanıcı paketindeki "vekil skoru eşiğin altında kalan üyeler" ifadesi şöyle uygulandı: **eşik küme düzeyinde** (H02 skoru, alt 1/8), **üye katkısı** d_p = skor(S − x_p + r_p) − skor(S). Bu, H02 skorundan türetilmiştir. | Karttaki tanım |

Diğer tüm kartlar split, metrik, veri ve N'yi değiştirmez → onay gerekmez.

## 6. Öncelik skorları (SIRALAMA tanımı)

Öncelik = E[\|etki veya ayrışma\|] × P(net karar) / beklenen maliyet. Birimler kartlar arası tam karşılaştırılabilir değil. Sıra önce kullanıcı kararıyla (A → C → B), sonra bağımlılık ve hazırlıkla belirlendi.

| Kart | E[\|·\|] | P(net karar) | Maliyet (bekl.) | Skor | Not |
|---|---|---|---|---|---|
| H12 | \|C̄\| 0.15 (−0.2…+0.6) | 0.85 (UYGULANAMAZ da net) | 0.45 | 0.28 | Asıl değer GPU'suz aşama 0 bulgusu. "En iyi" olasılığı ≈ 0.08 (dürüst beyan) |
| H13 | \|Ḡ^m\| 1.7 (+0.5…+3.0) | 0.75 | 0.85 | **1.50** | En yüksek skor; makalenin genelleme satırı |
| H10 | \|T̄\| 1.0 | 0.70 | 1.26 | 0.56 | Tur 3'ten taşındı |
| H15 | \|1 − R_seç\| 0.75 | 0.60 | 1.25 | 0.36 | Katalog #5 |
| H16 | \|Δ̄\| 0.6 | 0.65 | 1.14 | 0.34 | H02 kapanışı |
| H14 | \|D\| 1.5 (−0.5…+3.5) | 0.70 | 4.63 | 0.23 | Pahalı; makalenin ölçekleme şekli |
| H11 | \|H̄\| 0.3 | 0.85 | 1.24 | 0.21 | Düşürülebilir ablasyon |

**Neden bu sıra:**
- **H12 birinci (kullanıcı sırası).** GPU maliyeti aşama 0'a bağlıdır ve büyük olasılıkla küçüktür. Aşama 0 tur 3 sürerken CPU'da yapılabildiği için tur 4'ü bekletmez.
- **H13 ikinci (kullanıcı sırası).** Skoru da en yüksektir.
- **H10 üçüncü.** Kuyruğu hazırdır ve tur 3'teki taahhüt ("tur 4'ün ilk kuyruğu") kullanıcı sırası yüzünden yalnız iki kuyruk kayar. Koda dokunulmadığı için H13 hazırlanırken boşta bekleme olmaz.
- **H16 ve H15** tur 4'ün sonundadır. H16 kodsuzdur. H15'in köprü değişikliği H13'ünkiyle birlikte yapılır.
- **H14 tur 5'in başındadır (kullanıcı sırası: B en son).** H11 en sondadır, çünkü düşürülebilir kalemdir.

## 7. Durma kuralı notu

Tahlil-tur1/2 tanımında turun performans kartının Δ̄'si ebeveyne/kontrole karşı ≥ 0.5 ise sayaç sıfırlanır.
- **Tur 4'ün performans kartları:** H12 (vs kmeans, mevcut en iyi) ve H16 (vs K0). H13, H14 ve H15 genelleme/protokol bulgusudur; H10 ve H11 ablasyondur. Bunlar Δ üretmez.
- **Gevşek okuma:** H16 TUT ya da H12 TUT sayacı sıfırlar (P ≈ 0.4).
- **Katı okuma:** yalnız H12 TUT sıfırlar (P ≈ 0.08).
- Paket kullanıcı kararıyla bütçelendi (28 GPU-sa, "hepsini ekle"). Sayaç 2/2 olursa şef K5'e geçmeden önce kullanıcıdan erteleme teyidi alır (§5 #4). Tanım farkı tahlil-tur2 §7'den beri açıktır.

## 8. K5 yedeği ve test açma yöntemi (tur3-plan §5'ten devralındı)

- **A (önerilen):** Kilitli test dosyaları (`test_kilitli.json`, `preds_test_kilitli.csv`) tek seferde, önceden yazılmış betik ve Holm ailesiyle açılır. GPU ≈ 0, CPU ≈ 15 dk.
- **A+ (önerilen):** A'ya ek olarak determinizm teyidi yapılır: s10 × {kazanan, rastgele_taze} × 4 veri, `-test` son ekli varyantla. **≈ 0.23 GPU-sa** (temiz10 eklenirse +0.11).
- Yedek 0.80'in kalanı reaper ve yeniden koşum payıdır.
- **A/A+ seçimi şef/kullanıcı kararıdır** (sözleşmedeki "-test son ekli varyant" ifadesinin yorumu).
- **Holm ailesi önceden yazılır:** birincil karşılaştırma kazanan ↔ R20, n = 20, 4 veri. H13 ve H14'ün testi yalnız val bulgusu olarak raporlanır, test'e taşınmaz. İstisna: kullanıcı ayrıca isterse, ama bu durumda aile genişler ve önceden yazılır.

## 9. Öldürülen / kapanan kartlara referans

- **Yeni öldürülen kart yok.**
- H02 İNCELE'de, kapanışı H16'da. Tur 1'deki "vekil genellemiyor (ρ ≈ 0)" tanısı H06 ile geri çekildi (aralık kısıtlaması). H12'nin eşiği bu düzeltilmiş bulguya dayanır.
- H03 ablasyon (b) → **H11**; (d) → **H15**. H03'ün ablasyon planı bu iki kartla tamamlanır (a = H04, c-yönü = H10).
- **Kartlaşmayan aday:** "rastgele + vekil-ret" (8 adaydan en kötü k'yı ele, kalanlardan rastgele seç; tahlil-tur2 §5 alternatifi). Gerekçe: ebeveyni rastgele olduğu için beklenen kazancı vekil8'in P̄ +1.06'sını aşmaz, kmeans ise +1.72'dir. Kullanıcının "en iyiyi yakala" hedefine kmeans-ebeveynli ret (H12) daha uygundur. Vekil ailesinin argmax biçimi H16'da kapanır.
- A8 (öncel düzeltmesi), Z2 (TREC bütçe dağıtımı) ve etiketsiz-havuz kurgusu açılmadı. Z2 ve etiketsiz-havuz KULLANICI ONAYI GEREKTİRİR ve istenmedi.
