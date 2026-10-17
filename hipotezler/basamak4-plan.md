# Basamak 4 Planı — Yeni yöntem tasarımı (H22 `kapsec`) · kuyruk taslağı · bütçe · açılış takvimi

*Ön-kayıt tarihi: 2026-10-08 (dosya mtime esas). Yazan: hipotez-tasarimcisi (K4a). Bu dosya yalnız tasarımdır: kod yazılmadı, koşum başlatılmadı. Koşturma kararı kullanıcınındır (Cumartesi 2026-10-10, 6 verinin val'i bitince). v1 kartları, H19–H21 ve `v2-plan.md` değiştirilmedi.*

## 1. Aday yönlerin değerlendirmesi

| Aday | Mekanizma | Dayanak (v1/v2) | Maliyet | Risk | Beklenen Δ vs kmeans / vs typiclust | Karar |
|---|---|---|---|---|---|---|
| **A** Seçim topluluğu + etiketsiz kalite ölçütü | M aday arasından ölçütle en iyisi seçilir. Kmeans'te kalan seçim varyansını (π_seç 0.68–0.94, H15) kazanca çevirmeyi hedefler | H15 (varyans çoğunlukla seçimden), H06 (vekil iyiyi seçemiyor → ölçüt seçimi kritik), H12 (vekil tipikliği ödüllendiriyor, yığılmayı görmüyor) | CPU: M × kmeans (≤ 2 sa toplam). GPU = kmeans | Ölçüt yanlış ya da düz olursa Δ ≈ 0. Prototip-sınıflandırıcı öz-tutarlılığı / sınıflar arası marj gibi ölçütler vekil ailesine (H06/H12) ya da marj ailesine (H08, ÖLDÜ) geri düşer | ρ·1.42·σ_seç → +0…+1.0 | **Ölçüt C'den alınarak SEÇİLDİ** (H22) |
| **B** Sınıflar arası farkındalıklı tipiklik | Merkezliği komşu sınıf merkezine uzaklıkla ağırlıklandırır (ince taneli niyetler) | H08 marj filtresi + kmeans ÖLDÜ (C̄ +0.16). Kmeans seçimleri zaten yüksek marjlı (filtre seçimlerin %0.6–1.9'una dokundu). CR N = 16 önsel kayması ikili veride; v2 çok sınıflı | CPU ucuz. GPU = kmeans | **Yön belirsiz:** Sorscher 2022'ye göre az veride kolay/prototipik örnek iyi; ince taneli niyetlerde ise sınır örnekleri bilgi taşıyabilir. λ ağırlığı v2'de ayar ister, yani aşırı uyum riski var. H08'e yakın bir aile | −1.0…+1.0 (merkez 0; kaynak: H08 C̄ +0.16, v1) | **Ertelendi.** D0'da betimsel olarak sınıflar arası marjın val ile ρ'su ölçülür. Güçlüyse H23 kartı **açılış-1'den önce** yazılabilir |
| **C** MaxHerding / ProbCover tarzı sınıf içi kapsama-tipiklik | Tek atışta açgözlü Cov maksimizasyonu (k-medoids benzeri) | Hacohen 2022, Bae 2025a: düşük bütçede TypiClust'ı geçiyor (görüntü, nitel). v1 H17: aynı küme içinde temsilci kuralı belirleyici değil (Ȳ −0.35) | CPU ucuz. GPU = kmeans | Kmeans'e çok yakın (iki yöntem de kapsama + tipiklik). Seed'ler arası çeşitlilik alt örneklemle sınırlı. Kmeans adaylarının kuyruk sigortası garanti değil | −0.5…+0.5 | **Ablasyon (c)** olarak tutuldu (`mherd`, isteğe bağlı [KEŞİF]) |
| (tasarımcı) A × C bileşimi = **`kapsec`** | Kmeans adayları (kuyruk sigortası korunur) + tam sınıf havuzu üzerinde MaxHerding kapsaması. Ölçüt seçimi dışarıda-tutma denetimi gibi çalışır: %50 alt örneklemin dışında kalan yarıya genelleme | Yukarıdakilerin hepsi. Ölçüt yığılmayı (tipik8) ve ucu (kcenter) yapı gereği cezalandırır | Aynı | H06 dersi: seçilmiş (iyi) bölgede ρ küçülür. **GPU'dan önce D0 kapısıyla CPU'da sınanır** | **Ḡ −0.3…+1.0 (merkez +0.3); T̄ −0.3…+1.3 (+0.55)** | **H22** |
| (naif kontrol) kmeans `n_init = M`, en düşük inertia | sklearn standardı | — | Aynı | Inertia merkezleri ölçer, seçilen üyeleri ölçmez. Yalnız alt örneklemde ölçülür, dolayısıyla alt örneklem gürültüsünü hedeflemez | ≈ 0 | D0'da betimsel ölçüt olarak raporlanır, kol değil |

**Neden tek kart:** Basamak 4'te tur başına ≤ 3 kart sınırı var. B'nin yönü belirsiz ve ayar istiyor, C ise H22'nin ablasyonu. GPU bütçesi tek kola odaklanınca 20 seed × 6 veri gücü korunur.

## 2. Geliştirme → test akışı (özet; ayrıntı H22 "Geliştirme protokolü")
1. **D0 (CPU, v1 val):** Cov_σ, v1'in var olan (seçim, val) çiftlerinde hesaplanır. G1 kapısı: ρ_R ≥ 0.15, ρ_KM ≥ 0.10, tipik8/kcenter cezası. σ ∈ {0.5, 1.0} burada seçilir ve donar. M = 8 sabittir. **Ek betimsel çıktılar ([KEŞİF], karar değil):** sınıflar arası marj ↔ val ρ (B için), n_init inertia ↔ val ρ, Cov ↔ seçilen metin uzunluğu ρ.
2. **D0b (CPU, v2 val, kör):** dondurulmuş σ ile G2. Ayar yapılmaz.
3. **(İsteğe bağlı) D1 (GPU, v1 val):** zarar taraması.
4. **v4-k (GPU):** 6 v2 verisi × 20 seed. İlk iki veriden sonra val futility kuralı uygulanır.
5. **Test:** açılış takvimi §5'e göre (E/Ü/Y). Ön-kayıtlı karar kuralı H22'dedir: (2) vs kmeans, (2′) vs typiclust.

**Neden v2'de ayar yok (alt küme/nested değil):** (a) 6 veriden bir alt kümede ayar yapmak, o verileri temiz teyitten düşürür ve kazananın lanetini doğurur (v1 s0–9 ↔ s10–19 dersi). (b) Veri-dışarıda nested düzen her yapılandırma için GPU ister; 2 serbestlik için orantısız. (c) Ölçüt eğitimsizdir; v1'deki yüzlerce (seçim, val) çifti GPU'suz bir geliştirme kümesidir. v1 testi geliştirmede kullanılmaz.

## 3. Kuyruk taslağı (sıra bağlayıcı)
Ön koşul (CPU, kuyruk yokken):
- `varyantlar/kapsec/secim.py`.
- `sec_kmeans` bit-bit regresyonu (v1 s10–19, v2 s0–19).
- Seçim denetimi (8/sınıf, tekrarsız, ∩val = ∩test = ∅, s0 ≠ s1, aday 0 = ebeveyn `havuz_idx`).
- `beklenti.json`.
- **Koşan kuyruk varken `rakip_kos.py` değiştirilmez**; `--secim-dosyasi` genişletmesi kuyruklar arasında yapılır.

| Sıra | Kuyruk | İçerik | Kapı |
|---|---|---|---|
| 0 | `v4-d0` (CPU) | D0 (v1) → σ dondurulur → `sonuclar/h22-d0.md`. **Cuma 10-09'da yapılabilir**: v2'ye ihtiyaç yok, GPU kuyruğunu etkilemez (RAM ≥ 3 GB boşken) | **G1** → geçmezse H22 ÖLDÜ, plan biter |
| 1 | `v4-s` (CPU) | 120 kapsec seçimi yerelde üretilir (aday 0 = ebeveyn kayıtlı `havuz_idx`) + sha256 manifest + D0b | **G2** → geçmezse kullanıcı |
| 2 | `v4-d` | Duman `--hizli`: `duman_kapsec_emotion` (yerel), `duman_kapsec_banking77` (Kaggle) | aşama 1 mekanik + süre |
| 3 | `v4-k-yerel` | emotion → dbpedia14 → **[futility: Ḡ_val ≤ −1.0 VE iki G_v,val < 0 → DUR]** → ttc4900 → ng20 | mekanik + görülmemiş eşikleri (val) |
| 3′ | `v4-k-kaggle` | banking77 → clinc150 (T4, tek kernel ya da iki kernel) | aynı |
| 4 | `v4-teyit` | A+ determinizm: `kapsec_emotion-test` s10 (yerel) + `kapsec_banking77-test` s10 (Kaggle, aynı oturum). Val bit-bit aynı + `preds_val`/`preds_test_kilitli` **hash** eşitliği (içerik okunmaz) | — |
| 5 | açılış | §5'teki seçeneğe göre | — |
| (ops.) | `v4-abl` | `kapsecmin` + `mherd`: emotion, dbpedia14 × s0–9 | [KEŞİF]; doğrulayıcı değil |
| (ops.) | `v4-d1` | D1: kapsec v1 4 veri × s10–19 (val) | zarar taraması |

**Mekanik beklenti (`kuyruk/v4-k-*.beklenti.json`):**
- rc = 0; `grad_ckpt` = 1; `max_vram_mb` < 4096; `n_egitim` = 8·C; `govde_adim` = kmeans ile aynı.
- Eğitim süresi < 2 × aynı verinin kmeans maks değeri.
- `tani.ebeveyn_hash` = ebeveyn; `tani.j_yildiz` = argmax(`tani.cov`).
- Tek koşum val alt sınırı ve KIRMIZI tavanlar: v2-plan §3 ile aynı.
- Seçim CPU süresi tani'de; < 600 s/seed.

## 4. Süre / bütçe (v2-plan §4 süre modeli; Kaggle T4 ≈ 2.1× hızlı)
| Kalem | Donanım | Koşum | Süre (merkez; aralık) |
|---|---|---|---|
| D0 + D0b + 120 seçim | yerel CPU | — | ≈ 2–3 sa CPU (GPU 0) |
| Duman 2 | yerel + T4 | 2 | ≈ 0.1 |
| emotion | yerel | 20 | 0.75 (0.5–1.0) GPU-sa |
| dbpedia14 | yerel | 20 | 3.4 (2.7–4.5) |
| ttc4900 | yerel | 20 | 3.8 (2.7–5.5) |
| ng20 | yerel | 20 | 10.6 (7.6–15.5) |
| **yerel toplam** | GTX 1650 | 80 | **≈ 18.6 GPU-sa (13.5–25.5)** · duvar ≈ 20–27 sa |
| banking77 | Kaggle T4 | 20 | ≈ 3.2–3.7 T4-sa |
| clinc150 | Kaggle T4 | 20 | ≈ 3.6–4.3 T4-sa |
| **Kaggle toplam** | T4 | 40 | **≈ 7–8 T4-sa** |
| Teyit | yerel + T4 | 2 | ≈ 0.2 |
| (ops.) D1 v1 | yerel | 40 | ≈ 1.1 |
| (ops.) ablasyon `kapsecmin` + `mherd` | yerel | 40 | ≈ 1.6 (emotion 0.37 + dbpedia14 1.7, ×2 kol, 10 seed) → **≈ 2.1** |
| **H22 asgari** | | 122 | **≈ 19 yerel GPU-sa + ≈ 7.5 T4-sa** |

**Futility tasarrufu:** kural tetiklenirse yerelde ≈ 14.4 GPU-sa (ttc4900 + ng20) ve Kaggle'ın tamamı harcanmaz. **Kaggle kotası:** v2 kernelleri (b77a/b77b/c150a/c150b ≈ 28–32 T4-sa) haftalık kotayı tüketmiş olabilir. Kota sıfırlanmadan banking77/clinc150 kolu başlatılamaz. Bu kollar yerelde koşulamaz, çünkü "bir verinin bütün kolları aynı donanımda" şef kuralı geçerli → **kullanıcı kararı** (§7-4).

## 5. Açılış takvimi — üç yol (**KULLANICI ONAYI GEREKİR**)
Bugün Perşembe 2026-10-08. Varsayım: 6 verinin bütün Basamak 1 val kolları Cumartesi 10-10'da bitiyor; v2-teyit (6 koşum) ve açılış-1 hemen ardından yapılabilir.

| Yol | Ne olur | Takvim (tahmini) | Doğrulayıcı statü | Artı | Eksi |
|---|---|---|---|---|---|
| **E — açılış-1 ertelenir** (tasarımcı önerisi, Kaggle kotası varsa) | H22, açılış-1 bloğuna **Aile 4** olarak eklenir. `v2_test_ac.py` sabit bloğuna H22 analizi girer; sha256 açılıştan önce günlüğe yazılır. Tek açılış yapılır | Cuma: D0. Cmt: D0b + seçimler + duman, akşam `v4-k` başlar. Paz sabah futility (emotion + dbpedia14 ≈ 4.2 sa). Paz–Pzt: ttc4900 + ng20 (≈ 14.4 sa); Kaggle paralel (≈ 8 sa, kota varsa). Pzt akşamı / Salı: teyit (H22 2 + v2-teyit 6). **Açılış-1 ≈ Salı 10-13** (≈ 2.5–3 gün gecikme; ng20 uzarsa Çarşamba) | **Tam** (H19/H20 ile aynı açılış) | En temiz yol: hiçbir test sonucu H22'den önce görülmez | Açılış-1 gecikir. Kaggle kotası yoksa banking77/clinc150 için bekleme (+≤ 1 hafta) ya da k = 4 |
| **Ü — H21 emsali, ayrı açılış-3** | Açılış-1 planlandığı gibi yapılır. **Ön koşul:** açılış-1'den ÖNCE şunlar dondurulur ve zaman damgasıyla günlüğe yazılır: H22 kartı, D0 hükmü + σ, H22 analiz betiği sha256'sı ve **"G1/G2/futility dışında koşulsuz koşma taahhüdü"**. H22 test'i ayrı kilitle (`.test_kilidi_acildi_v2_a3`) okunur | Açılış-1 Cmt/Paz. H22 koşumları sonra yapılır; açılış-3 ≈ Salı/Çarşamba | **Doğrulayıcı, beyanlı.** v2-plan §6'daki H21/açılış-2 emsaliyle aynı mantık: kart açılış-1'den önce dondurulduğu için açılış-1 sonuçları tasarımı değiştiremez. Makalede yazılır: "karşılaştırma kollarının test sonuçları H22 test'inden önce biliniyordu; H22 kartı ve kodu bundan önce donduruldu" | Takvim gecikmez | Hakem algısı daha zayıf: açılış-1 sonrası "koşmama" seçeneği taahhütle kapatılır. **Koşmama, açılış-1'den sonra olumsuz sonuç seçimi sayılır ve yasaktır** |
| **Y — açılmamış yeni veriler** (**KULLANICI ONAYI GEREKİR — VERİ EKLEME**) | H22 6 v2 verisinde [KEŞİF] (ops.) ya da hiç koşulmaz. Doğrulayıcı sınama yeni veride yapılır (aşağıda §6). 4 kol × 20 seed (baseline, kmeans, typiclust, kapsec), kendi replikasyon kapısı ve açılışı vardır | Veri hazırlığı 1 gün + koşum (§6) → ≈ 1 hafta | Tam, ama dar (k = 1–2 veri) | Dış geçerlilik. v2 bulgularından bağımsız | Pahalı (11–70 GPU-sa/veri). k küçük olduğundan toplu test zayıf. Yeni çıpa ve replikasyon kapısı gerekir |

**Tasarımcı eğilimi:** Kaggle kotası haftalık kotadan ≥ 8 T4-sa bırakıyorsa **E**; bırakmıyorsa **Ü**. **Y**, makale için ayrı bir dış geçerlilik genişletmesidir; H22 olumluysa bir sonraki basamak olarak önerilir. Karar kullanıcınındır.

## 6. Y seçeneği — aday yeni veri setleri (FastFit "FewMany" benchmark'ı; https://arxiv.org/html/2404.12365 Tablo 1/7)
**Dışlananlar:**
- TREC-50: v1 TREC testiyle aynı metinler; v1'de açıldı.
- DB70: DBpedia metinleri, dbpedia14 testiyle örtüşme riski.
- MASSIVE en-US: SLURP kökenli, HWU64 ile örtüşür; ikisinden yalnız biri alınabilir.
- SST-5: SST-2 testiyle aynı cümleler; v1'de açıldı.

| Veri | C | train / val / test (FastFit T7) | SetFit-S çıpa (5 / 10-shot) | adım (N = 8) | koşum dk (yerel; tahmin) | 4 kol × 20 GPU-sa (yerel) | Not |
|---|---|---|---|---|---|---|---|
| **HWU64** (öneri) | 64 | 8954 / 1076 / 1076 | **80.0 / 85.1** (köşeli çıpa) | 1280 | ≈ 8.5 (7–11): kısa ifade ≈ 0.38 s/adım | **≈ 11.3 (9–15)** · T4'te ≈ 5.4 | Çok sınıflı niyet. CLINC/Banking'den bağımsız kaynak. HF kopyası (`FastFit/hwu_64`?) ve lisans **doğrulanmadı** (veri-hazırlayıcı) |
| Amazon Products AP106 | 106 | 22036 / 2459 / 6148 | 45.9 / 53.6 | 2120 | **14–53** (metin uzunluğu bilinmiyor) | 19–71 | Doygun değil, büyük Δ alanı. Uzunluk önce ölçülmeli; pahalı olabilir |
| Claim Stance CS55 | 55 | 1675 / — / 480 | 84.1 / 87.7 | 1100 | ≈ 8.6 | ≈ 11.5 | Havuz ≈ 30/sınıf (val ayrılınca ≈ 25). %50 alt örneklem ≈ 12'den 8 seçer, adaylar büyük ölçüde örtüşür, yani H22 için zayıf sınama. Test 480 → düşük güç |
| Argument Topic AT71 | 71 | 6640 / 949 / 1898 | 94.8 / 95.5 | 1420 | ≈ 15 | ≈ 20 | **Doygun** → yalnız Pareto/dayanıklılık bulgusu (alan-protokolleri) |

**Öneri:** Y = **HWU64** (+ uzunluk ölçümü kısa çıkarsa AP106). Karar kuralı H22 ile aynıdır; k = 1–2. k = 1'de toplu test yoktur; karar G_HWU'nun eşli t + Wilcoxon'u ve Ḡ ≥ +0.5 ile verilir. Bu kural, Y seçilirse ayrı bir H22b kartında **koşumdan önce** yazılır.

## 7. Kullanıcı kararına bırakılan noktalar
1. **Koşturma:** H22 koşulsun mu? (Cumartesi; D0 G1 hükmünden sonra.) D0, kararı beklemeden Cuma CPU'da yapılabilir mi?
2. **Açılış yolu (§5):** E (açılış-1'i ≈ 2.5–3 gün ertele), Ü (açılış-3, taahhütlü) ya da Y (yeni veri; **veri ekleme onayı**). Ü seçilirse dondurma ve taahhüt kaydı açılış-1'den önce yapılmalıdır.
3. **Bütçe:** asgari ≈ 19 yerel GPU-sa + ≈ 7.5 Kaggle T4-sa. İsteğe bağlı eklemeler: D1 +1.1 ve ablasyon (`kapsecmin`, `mherd`) +2.1.
4. **Kaggle kotası:** banking77/clinc150 kolu için kota yoksa (a) sıfırlanmayı bekle ya da (b) k = 4 ile koş (Holm8; çok sınıflı iddia zayıflar; önceden beyan). Yerelde koşmak "aynı donanım" kuralını bozar → önerilmez.
5. **G2 başarısızsa** GPU'ya geçilsin mi? (Otomatik geçilmez.)
6. **B (sınıflar arası farkındalık) için H23:** D0 betimsel marj analizi güçlü çıkarsa H23 kartı açılış-1'den önce yazılsın mı? Ek ≈ 26 GPU-sa (+ Kaggle).
7. (Y seçilirse) HWU64'ün HF kaynağı/lisansı, val ayrımı ve replikasyon kapısı (köşeli çıpa 80.0–85.1).

## 8. Sıralama (Basamak 4)
| Kart | Kazanç (0–10) | P(bilgilendirici) | Maliyet | Oran | Gerekçe |
|---|---|---|---|---|---|
| H22 D0 (CPU) | 3 (ölçüt geçerliliği; GPU'suz mekanizma bulgusu) | 0.95 | ≈ 0 GPU | ∞ | Önce. G1 geçmezse GPU harcanmaz (H12 emsali) |
| H22 GPU | 8 (ÜSTÜN: yeni yöntem) / 4 (DENK/KARMA: "kmeans'in kalan varyansı etiketsiz ölçütle sömürülemiyor") | ÜSTÜN 0.15, bilgilendirici toplam ≈ 0.88 (koşul: G1) | ≈ 19 + 7.5 T4 | ≈ 0.15 | Tek kol. Ebeveyn ve typiclust kolları hazır olduğu için marjinal maliyet düşük |
| H23 (B, yazılmadı) | 4 | ? (yön belirsiz) | ≈ 26 | — | D0 betimsel sonucuna bağlı |

Kapanmış/ölmüş kartlara referans: H08 öldü (marj filtresi ek getiri vermedi; kmeans seçimleri zaten yüksek marjlı), bu yüzden B ertelendi. H06/H12: vekil iyiyi seçemiyor ve tipikliği ödüllendiriyor, bu yüzden H22 ölçütü etiketsiz kapsamadır ve GPU'dan önce D0'da kmeans adayları içinde ρ ile sınanır. H09 öldü (soğuk başlangıç belirsizliği), bu yüzden belirsizlik tabanlı aday (Uncertainty Herding) seçilmedi. UHerding'in düşük bütçe ucu MaxHerding'e indirgenir (Bae 2025b).

## 9. EK (ön-kayıt, 2026-10-09 akşam, D0 kodu yazılmadan ve hiçbir D0 sayısı görülmeden) — Genişletilmiş geliştirme
Kullanıcı kararı: "olur yapalım" (sınırlı, koşullu Basamak 4). Bu ek §2–§3'ün ÖNÜNE geçer; §1 kartının üst kısmı değişmez, değişen her şey burada.

**Geliştirme alanı = v1 (5 veri, val). v2 val yalnız tek kör teyittir (D0b/G2); v2 val'de seçim/ayar YASAK.**

1. **D0+ (CPU, v1 val, var olan seçim–val çiftleri):** ölçüt ailesi önceden sabit: (i) Cov_σ (MaxHerding, σ∈{0.5,1.0}), (ii) tipiklik ortalaması, (iii) sınıf içi yayılım (ortalama çift uzaklık), (iv) sınıflar arası marj (B), (v) kmeans inertia (naif kontrol), (vi) z-skor toplamı (i)+(iii). Her ölçüt için ρ_R (rastgele seçimler içinde) ve ρ_KM (kmeans seçimleri içinde), veri başına ve 5 veri ortalaması. **Seçim kuralı:** G1'i (ρ_R ≥ 0.15, ρ_KM ≥ 0.10) geçen ölçütler arasında ρ_KM'si en yüksek olan TEK ölçüt donar; eşitlikte (fark < 0.02) daha basit olan (listede önce gelen). Hiçbiri geçmezse H22 ÖLDÜ, Basamak 4 kapanır.
2. **M (aday sayısı):** M ∈ {8, 32}; GPU'suz seçilemez, bu yüzden ρ_KM ≥ 0.20 ise M = 32, değilse M = 8 (sıra-istatistiği kazancı ancak ölçüt güçlüyse M'yi büyütmeye değer). Kural önceden sabit.
3. **D1-v1 (GPU geliştirme, Kaggle T4, Basamak 3'ten SONRA):** v1'in typiclust kolu olan 2 verisi × 10 seed (s0–9), kol = dondurulmuş ölçüt + M ile kapsec. **Geçiş kuralı:** kapsec − typiclust (eşleştirilmiş, val) ortalama ≥ +0.5 VE iki veride de ≥ 6/10 seed kazanç. Geçmezse Basamak 4 kapanır, makaleye "başarısız denemeler" olarak girer. Geçerse kart dondurulur → §2 adım 2 (D0b/G2) → v2.
4. **Birincil soru (Holm Aile 4, tek hipotez):** v2 TEST'te kapsec > typiclust (toplu Wilcoxon, H19 ölçeği). "kmeans'i geçer" ikincil/betimsel. Seed 20 (H19 ile aynı, eşleştirme için).
5. **Sert takvim sınırı:** v2 koşumları en geç Pazar 11 Ekim 20:00'de başlamazsa Basamak 4 v2'ye taşınmaz (makale teslimi 16 Ekim Cuma'yı geçmez). Kaggle önceliği: Basamak 3 > D1-v1 > H22 v2 (banking77/clinc150).
6. Açılış yolu (E/Ü) açılış-1 öncesi kullanıcıya sorulur; varsayılan E.
