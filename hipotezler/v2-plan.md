# v2 Planı — Basamak 1 (H19 ana doğrulayıcı, H20 dış baseline'lar TEST'te) + Basamak 2 iskeleti (H21)

*Ön-kayıt tarihi: 2026-10-07 (dosya mtime esas). Yazan: hipotez-tasarimcisi (K4a, v2 genişleme). Kartlar `H19.md`, `H20.md`, `H21.md` ile birlikte, 6 yeni veride hiçbir koşumdan ve test bakışından önce yazıldı. `runs/` altında v2 veri adlı koşum: 0.*
*v1 kartları (H01–H18) ve `SIRALAMA.md` değiştirilmedi. v2 sıralaması bu dosyanın §9 bölümündedir.*

## 1. Kartlar ve aileler
| Kart | Soru | Kollar | Veri × seed | Split (karar) | Holm ailesi | Kullanıcı onayı |
|---|---|---|---|---|---|---|
| **H19** (ana, doğrulayıcı) | C ≥ 6'da kmeans > rastgele | `baseline_<v>`, `kmeans_<v>` | 6 × 20 (s0–19) | TEST, açılış-1 | **Aile 1:** Holm6 + tek toplu Wilcoxon; Aile 1b (Brown–Forsythe Holm6, ikincil) | Veri ekleme: plan düzeyinde ALINDI · bütçe kapısı, 20NG boş metin, 20NG/TTC SARI-eşdeğeri **BEKLİYOR** |
| **H20** (H20a/H20b) | typiclust ↔ kmeans; kcenter ↔ rastgele | `typiclust_<v>`, `kcenter_<v>` | 6 × 20 (bütçe seçeneğine göre 10) | TEST, açılış-1 | **Aile 2:** Holm12 + 2 toplu (Holm2); Aile 2b (ikincil) | Bütçe kapısı **BEKLİYOR** |
| **H21** (ikincil, Basamak 2) | Kazancın yönü gövdeden bağımsız mı | {bge, e5, mMiniLM} × {baseline, kmeans} | 7 hücre (4 veri) × 10 (s0–9) | TEST, açılış-2 (ya da kullanıcı seçerse val) | **Aile 3:** Holm7 + tek toplu Wilcoxon | Basamak 2 bütçe teyidi + açılış-2 bildirimi **BEKLİYOR** |

Veriler: banking77 (C = 77), clinc150 (150), dbpedia14 (14), emotion (6), ng20 (20), ttc4900 (7). Gövde MPNet, hiperparametreler v1 ile aynı. **Not:** TTC4900, H19/H20'de İngilizce MPNet gövdesiyle koşulur. Bu, makalede sınırlılık olarak yazılır; çok dilli gövde H21'dedir.

## 2. Kuyruk bölünmesi (sıra bağlayıcı)
Ön koşul (CPU, kuyruk yokken):
- Kod genişletmesi: v2 veri adları, `gomme.py` dbpedia14 20k `ana_idx`, 6 havuz gömme önbelleği.
- v1 seçim regresyonu bit-bit aynı olmalı.
- Seçim denetimi (8/sınıf, tekrarsız, ∩val = ∩test = ∅, s0 ≠ s1).
- Her kuyruğun `beklenti.json` dosyası koşumdan önce yazılır.
- **Koşan kuyruk varken `rakip_kos.py` değiştirilmez.**

| Sıra | Kuyruk | İçerik | Kapı |
|---|---|---|---|
| 0 | `v2-g0` | Gömme önbellekleri (6 havuz; 20NG 256 token) | dosya hash'leri |
| 1 | `v2-d` | **Duman** `--hizli` (num_iterations 2, val/test ilk 200): {baseline, kmeans} × 6 veri s0 + {typiclust, kcenter} × {emotion, banking77} s0 = 16 koşum | aşama 1 mekanik + **süre ölçümü → BÜTÇE KAPISI (§5, kullanıcı)** |
| 2 | `v2-r` | **Rakip replikasyonu:** `baseline_<v>` s0–19 × 6 veri. Val ve kilitli test yazılır. Veri sırası ucuzdan pahalıya: emotion → dbpedia14 → ttc4900 → banking77 → clinc150 → ng20. Böylece kapı bilgisi erken gelir | aşama 3 mekanik + **replikasyon kapısı Aşama V** (H19 tablosu; val) + 20NG/TTC SARI-eşdeğeri **kullanıcı onayı** |
| 3 | `v2-k` | `kmeans_<v>` s0–19 × 6 (H19) | mekanik + görülmemiş eşikleri (val; tek koşum ve ortalama) |
| 4 | `v2-t1`, `v2-t2` | `typiclust_<v>`, `kcenter_<v>` s0–19 × 6 (H20) | aynı |
| 5 | `v2-teyit` | A+ determinizm, `-test` ekli 6 koşum: baseline_emotion s10, kmeans_emotion s10, kmeans_banking77 s10, baseline_dbpedia14 s10, typiclust_ttc4900 s10, kcenter_ttc4900 s10. Veri düşerse aynı koldan dahil bir veri seçilir | val bit-bit aynı + `preds_val` ve `preds_test_kilitli` **hash** eşitliği (içerik okunmaz; v1 k5-teyit emsali) |
| 6 | **açılış-1** | H19 + H20 test analizi, **bir kez** (§6) | — |
| 7 | `v2-gd`, `v2-g` (Basamak 2) | H21 duman → gövde ön-uçuşu (kural 0a) → bütçe teyidi → 140 tam koşum → 2 koşumluk teyit | açılış-2 |

Not: H21 kuyruğu operasyonel olarak H19 koşumlarına bağlı değildir (seçimler CPU'da yeniden üretilir). Kullanıcı isterse bütçe sırasında `v2-t*`'den önce de koşulabilir; analiz ve açılış-2 kuralı değişmez.

## 3. Mekanik beklenti eşikleri (her kuyruğun `beklenti.json` dosyasına; teşhis tetikler, sonuç dışlamaz)
- **Genel:** rc = 0; `grad_ckpt` = 1; `max_vram_mb` < 4096 (ön-uçuşta > 3800 ise DUR); `n_egitim` = 8·C; `govde_adim` = 2.5·8·C (Banking 1540, CLINC 3000, DBpedia 280, Emotion 120, 20NG 400, TTC 140); eğitim süresi < 2 × duman projeksiyonu; `secim_sure_sn` < 120; s0 ≠ s1 seçimi.
- **Tek koşum val alt sınırı → teşhis** (rastgele/kmeans/typiclust): Banking ≥ 0.623, CLINC ≥ 0.740, DBpedia ≥ 0.789, Emotion ≥ 0.33, 20NG ≥ 0.162, TTC ≥ 0.455. Çıpa alt ucunun 15 puan altı ya da 3 × çoğunluk oranı alınmıştır. kcenter için alt sınır yalnız "çoğunluk oranı − 0.05" ve sabit tahmin yokluğudur (v1 CR s11 emsali: çoğunluk düzeyi geçerli ölçüm).
- **Tek koşum sızıntı yakalayıcı → DUR:** val > KIRMIZI tavan (Banking 0.9057, CLINC 0.9613, Emotion 0.926; DBpedia 0.99, 20NG 0.85, TTC 0.97 [ÖNERİ, kaynak yok]) ya da seçilen ∩ val/test ≠ ∅.
- **Ortalama tavanları** yalnız aşama 3'te ve yalnız ortalamaya uygulanır, tek koşuma değil (v1 tur 1 dersi). Değerler H19 görülmemiş eşiğindedir.
- **RAM:** DBpedia havuzu 559k satırdır. Kuyruk başlarken boş RAM ≥ 3.5 GB olmalı, `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` açık olmalı ve kuyruk kademeli koşmalıdır (bellek-baskısı dersi).

## 4. Süre tahmini (GPU-sa) — v1 ölçümlerinden
**Model.**
- Gövde adımı = 2.5·N·C (num_iterations 20 → 2·20·N·C çift, batch 16). v1'de ölçüldü (H14).
- Eğitim süresi adımla doğrusaldır. v1 kalibrasyonu: TREC 0.46 s/adım (~10 kelime), CR 0.65 (~20 kelime), AG 1.5–1.9 (~38 kelime, batch dolgusu ≈ 90 token). Adım maliyeti batch'teki en uzun metne kadar doldurulan token sayısıyla ≈ doğrusaldır (≈ 0.06 + 0.016·token s).
- 256 tokende (20NG, TTC4900 Türkçe → İngilizce BPE ile neredeyse her haber kesilir) ≈ 4.2 s/adım.
- Değerlendirme: v1 AG'de 8600 metin ≈ 70 s.

| Veri | C | adım (N = 8) | s/adım (tahmin) | eğitim dk | val+test dk | **koşum dk (aralık)** | 20 seed / kol, GPU-sa |
|---|---|---|---|---|---|---|---|
| emotion | 6 | 120 | ≈ 0.85 | 1.7 | 0.5 | **2.2 (1.5–3)** | 0.73 |
| ttc4900 | 7 | 140 | ≈ 4.2 | 9.8 | 1.0 | **11 (8–16)** | 3.7 |
| dbpedia14 | 14 | 280 | ≈ 1.8 | 8.4 | 1.5 | **10 (8–13)** | 3.3 |
| banking77 | 77 | 1540 | ≈ 0.55 | 14.1 | 0.4 | **14.5 (11–18)** | 4.8 |
| clinc150 | 150 | 3000 | ≈ 0.38 | 19.0 | 0.5 | **19.5 (15–24)** | 6.5 |
| ng20 | 20 | 400 | ≈ 4.2 | 28 | 3.0 | **31 (22–45)** | 10.3 |
| **toplam (1 kol × 1 seed × 6 veri)** | | | | | | **88 dk (66–119)** | **29.4 (22–40) / kol** |

| Kalem | GPU-sa (merkez; aralık) |
|---|---|
| Gömme önbellekleri + duman (v2-g0, v2-d) | 0.8 |
| v2-r rakip (baseline × 6 × 20) | 29.4 (22–40) |
| v2-k kmeans (×1.03: merkezi metinler biraz uzun, v1 AG +%25 eğitim) | 30.3 (22–41) |
| v2-t1 typiclust | 30 (22–41) |
| v2-t2 kcenter | 31 (23–42) |
| v2-teyit (6 koşum) | 0.85 |
| **Basamak 1 tam (S1)** | **≈ 122 (90–165)** · H19 tek başına ≈ 61 (45–82) |
| Basamak 2 (H21: duman 0.15 + ön-uçuş 0.3 + 140 tam ≈ 6 + teyit 0.1) | **≈ 6.5 (4.5–9)** |

**UYARI:** v2 planındaki Basamak 1 bütçesi 12–15 GPU-sa idi. Tahmin bunun **≈ 8 katı** (tam) ya da en dar doğrulayıcı seçenekte (S5) **≈ 2.6 katı**. Fark en çok iki kalemden geliyor: (i) çok sınıflı verilerde adım sayısı N·C ile büyüyor (CLINC 3000 adım = v1 CR'nin 75 katı); (ii) 20NG ve TTC4900'de 256 tokenlik metinler var. Duvar saati: S1 ≈ 5 gün kesintisiz GPU. Tahmin duman ölçümüyle (§2 sıra 1) kesinleşir.

## 5. BÜTÇE KAPISI — önceden tanımlı seçenekler (KULLANICI KARARI)
**Kural:** seçenek, **yalnız duman süre ölçümüne göre**, 6 yeni verinin hiçbirinde val/test sonucu görülmeden seçilir ve günlüğe zaman damgasıyla yazılır. H19'da seed sayısı 20'nin altına inmez. Veri çıkarılırsa H19/H20 k-kuralı uygulanır (kartlarda tanımlı). Duman projeksiyonu seçilen seçeneğin tahmininin 1.3 katını aşarsa kullanıcıya yeniden sorulur.

| Seçenek | İçerik | GPU-sa (merkez) | H19 k | H20 | Not |
|---|---|---|---|---|---|
| **S1 tam** | 6 veri × 4 kol × 20 seed | ≈ 122 | 6 | 20 seed, 6 veri | ≈ 5 gün |
| **S2** | H19 tam; H20 10 seed (s0–9) | ≈ 92 | 6 | düşük güç etiketi | |
| **S3** | 20NG çıkar (5 veri), 4 kol × 20 | ≈ 78 | 5 (≥ 4 pozitif, ≥ 3 anlamlı) | 20 seed | 20NG en pahalı ve val ≠ test (tarih kayması) |
| **S4** (tasarımcı önerisi, dengeli) | S2 + S3: 5 veri; H19 20 seed; H20 10 seed | ≈ 59 | 5 | 10 seed | En çok sınıflı iki veri (Banking77, CLINC150) korunur; ≈ 2.5 gün |
| **S5** (en dar doğrulayıcı) | emotion, ttc4900, dbpedia14, banking77; H19 20 seed; H20 10 seed | ≈ 39 | 4 (≥ 3 pozitif, ≥ 2 anlamlı) | 10 seed | CLINC150 (150 sınıf) kaybolur; "çok sınıflı" iddiası zayıflar |
| S6 (önerilmez; **KULLANICI ONAYI GEREKİR — PROTOKOL DEĞİŞİKLİĞİ**) | SetFit `num_iterations`/`max_steps` tavanı ya da max_length 128 | — | — | — | Rakip protokolü ve çıpalar (FastFit, Tunstall) bozulur; doğrulayıcı karşılaştırma v1 ile kopar |

## 6. Test açma kuralı
- **Kilitli dosyalar her koşumda yazılır** (`test_kilitli.json`, `preds_test_kilitli.csv`; mevcut köprü). Leaderboard, tahlil, beklenti ve denetim betikleri `test_*` dosyalarını okumaz. Şef her tahlil çıktısında "test_* anahtarı 0" denetimi yapar. Duman koşumlarının test dosyaları da okunmaz.
- **Açılış-1 (H19 + H20), bir kez, TÜM Basamak 1 koşumları bittikten sonra yapılır.** v1 `scripts/k5_test_ac.py` benzeri yeni bir v2 betiği (`scripts/v2_test_ac.py`, deney-yurutucu yazar) şu kipleri içerir:
  - `kuru`: koşum listesi, n, hash; içerik okunmaz.
  - `hash-teyit`: v2-teyit.
  - `ac`: tek seferlik açılış; `O_EXCL` kilit dosyası `sonuclar/.test_kilidi_acildi_v2_a1`.
- **Açılış-1 için sabit blok:** koşum listesi; AİLELER (H19 Aile 1/1b, H20 Aile 2/2b); σ tanımları; scipy çağrıları; bootstrap tohumu; TOST marjı; "anlamlı" tanımı; 20NG boş metin kararı (§7). Blok kartlardan birebir aktarılır. Betiğin sha256'sı açılıştan önce günlüğe yazılır. Açılıştan sonra betik değişirse yeni sonuç [TSB] (betimsel) etiketi alır.
- **Açılış-1'in ön koşulları:**
  - (i) Seçilen bütçe seçeneğindeki tüm koşumlarda n tam ve rc = 0.
  - (ii) v2-teyit GEÇTİ.
  - (iii) 20NG boş metin kararı sabitlendi.
  - (iv) H21 test/val seçimi sabitlendi.
  - (v) **Kullanıcının açılış onayı alındı.**
- **Açılış-1'den sonra:** bu 6 veride yapılan hiçbir yeni koşum ya da analiz doğrulayıcı ailelere girmez. Hepsi [TSB]/[KEŞİF] etiketi alır. H19/H20 için düzeltme kartı açılmaz. Çıktılar `sonuclar/test-sonuclari-v2-a1.{json,md}` dosyalarına yazılır.
- **Açılış-2 (yalnız H21)**, Basamak 2 bittikten sonra yapılır; kilit dosyası `_a2`. H21 kartı açılış-1'den önce dondurulduğu için açılış-1 sonuçları H21'in tasarımını değiştiremez. Makalede beyan edilir. Kullanıcı H21'i val ile raporlamayı seçerse açılış-2 yapılmaz.

## 7. 20NG test boş metin — **KULLANICI KARARI BEKLENİYOR** (açılış-1'den ÖNCE sabitlenecek)
Durum (manifest):
- Kullanılan 5000'lik tabakalı test alt örnekleminde **137 boş metin** (%2.7) ve 145 test-içi yinelenen satır var.
- Havuzdan 300 boş satır çıkarıldı; val'de boş yok.
- `preds_test_kilitli.csv` dosyası 5000 satırın tamamını içerir, dolayısıyla karar koşumları etkilemez ve analizde maske olarak uygulanır.
- 145 yinelenen satıra iki seçenekte de dokunulmaz.

| Seçenek | Uygulama | Artı | Eksi |
|---|---|---|---|
| **A — hepsinde çıkar** | 137 boş satır tüm kollar ve tüm ailelerde değerlendirmeden maskelenir (n = 4863). Makalede "137 boş test metni (%2.7) değerlendirme dışı" diye yazılır | Sınıflandırılamaz gürültü kalkar; seviye ≈ +2.5 puan daha anlamlı olur | "Test değiştirilmez" ilkesinden sapma (önceden ve kollara körlemesine) |
| **B — bırak** | n = 5000, sklearn standart protokolü | İlkeyle ve standartla tutarlı | Boş metinlere kollar arasında rastgeleye yakın tahmin yapılır. Δ'ya katkısı yalnız gürültüdür, std ≈ 0.07 puan [HESAP] |

Hangisi seçilirse birincil olur; diğeri H19 duyarlılık (S4) olarak raporlanır (ikisi de burada ön-kayıtlıdır). Tasarımcı eğilimi **B**: Δ üzerindeki etki ihmal edilebilir ve ilkeyle tutarlı. **Karar kullanıcınındır.**

## 8. Kullanıcı onayı / kararı gereken noktalar (özet)
1. **Bütçe kapısı (§5):** S1–S5'ten biri; tahmin plandakinin 2.6–8 katı.
2. **20NG boş metin (§7):** A ya da B; açılış-1'den önce.
3. **20NG ve TTC4900 için kapısız "SARI-eşdeğeri" kabulü** (çıpa yok; v1 SST-2/TREC emsali).
4. **Açılış-1 onayı** (§6 (v)).
5. **Basamak 2:** bütçe teyidi + H21'in test (açılış-2) mı val mi olacağı. Bu seçim açılış-1'den önce yapılır.
6. (Önerilmez) S6 protokol değişikliği → ayrı onay.

## 9. Sıralama (v2) — beklenen kazanç × olasılık / maliyet
Kazanç, makale değeri ölçeğindedir (0–10, tasarımcı takdiri). Olasılık, bilgilendirici sonuç olasılığıdır (karttaki dağılımdan). Maliyet S1 merkez değeridir.
| Kart | Kazanç | P(bilgilendirici) | GPU-sa | Oran | Sıra gerekçesi |
|---|---|---|---|---|---|
| H19 | 10 (v2'nin ana iddiası; olumsuz sonuç da raporlanır) | 0.73 (DOĞRULANDI + KISMEN) | 61 | 0.12 | Rakip kolu H20 ve teyit için de gerekli → ilk |
| H20b kcenter | 5 (hakem M7; v1'de yalnız val) | 0.75 (DOĞRULANDI + KISMEN) | 31 | 0.12 | Rakip koluna bağlı; v1 etkisi büyük ve kararlı |
| H20a typiclust | 4 | 0.75 (DENK + KARMA) | 30 | 0.10 | kmeans koluna bağlı; bütçe daralırsa 10 seed'e ilk inen |
| H21 | 4 | 0.70 (AKTARILIR + KISMEN) | 6.5 | 0.43 | Oranı en yüksek, ama ayrı basamak ve ikincil. Bütçe darsa H20'den önce koşulabilir (§2 not) |

Öldürülen ya da kapanan v1 kartlarına referans: H08 öldü (kmeans + marj filtresi ek getiri vermedi). H09 öldü (soğuk-başlangıç belirsizlik zararlı). H12 uygulanamadı (vekil-ret tetiklenmedi). Bunlar v2'de yeniden açılmaz. v2 yalnız kazanan (kmeans) ve iki dış baseline'ı yeni veride sınar.
