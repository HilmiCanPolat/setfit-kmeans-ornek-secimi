# Tur 3 Tahlili — 1.7 · Hangi 8 Örnek? (K4c, deney-tahlilci mod 2)

*2026-10-04 · Girdiler: H07 ve H09 kartları (ebeveyn H01, ilgili H05), `tur3-plan.md`, `tahlil-tur2.md`, kapı raporları `beklenti-tur3a-asama3.md` ve `beklenti-tur3b-asama3.md` (ikisi de GEÇTİ), `tek-kosum-tur3{a,b}-asama3.md` (GEÇTİ; yalnız BİLGİ satırları var: tesadüfi eşit doğruluk, kümeler farklı), koşum öncesi seçim denetimi `varyantlar/_ortak/denetim/secim_denetimi_tur3_<v>.json`, `runs/*/{config,.done,metrics,secim,preds_val}`, `data/<v>/{pool,val}.parquet`, gömme önbelleği `varyantlar/_ortak/cache/*.npz`. Yeni gömme hesaplanmadı.*

- **Test kilidi korundu.** `test.parquet`, `preds_test_kilitli.csv` ve `test_kilitli.json` okunmadı. 508 koşum dizininin hiçbirinde `test_*` anahtarı yok.
- **GPU kullanılmadı.** tur3c (H08) koşarken analiz CPU'da yapıldı (`CUDA_VISIBLE_DEVICES=""`).
- **Tekrar üretim:** `env/.venv/Scripts/python.exe scripts/tahlil_tur3.py` → `sonuclar/analiz_cache/tahlil_tur3_cikti.txt` (+ `tahlil_tur3.json`). Bu dosyadaki her sayı bu çıktıdan alındı. Puan = doğruluk × 100.
- **Süzme:**
  - Yalnız rc=0 olan ve `metrics.json`'u bulunan koşumlar sayıldı.
  - `onucus_*` ve `duman_*` koşumları varyant adının tam eşleşmesiyle dışlandı.
  - `temiz10_<v>` adı tur 1 ile ortak. Bu yüzden s10–19 aralığı ve `kuyruk == tur3a` koşuluyla süzüldü. Tur3a dışında s10–19 koşumu yok; `belirsiz4_*` koşumlarının hepsi tur3b'den.
  - Her kol × veri için tam 10 seed var ve seed başına tek koşum bulunuyor.
- **M1:** H07.md 16:57:32, H09.md 17:00:15, `tur3a/tur3b.beklenti.json` 17:20. İlk `temiz10` s10–19 koşumu 17:36'da, ilk `belirsiz4` koşumu (duman) 18:45'te başladı. Sıra doğru.

---

## 0. tur3a sırasında `rakip_kos.py` değişti: seçim tutarlılığı teyidi

**Durum.** tur3a koşarken `scripts/rakip_kos.py`'ye `--govde` ve `--secim-seed` bayrakları eklendi. Son düzenleme 18:20:20. Hangi koşumun hangi kodla çalıştığı `secim.json`'daki `secim_seed` alanının varlığından okundu:
- **Eski kod:** 34 koşum. Son başlangıç 18:18:27 (AG s13'e kadar).
- **Yeni kod:** 6 koşum, AG s14–s19. İlki 18:22:23'te başladı.
- tur3b'nin 52 koşumunun hepsi yeni kodla çalıştı.

| Denetim (40 koşum, kart tanımı ve ebeveyn ilişkisi) | Eski (34) | Yeni (6) |
|---|---|---|
| `config.ebeveyn` = aynı seed'li K0 koşumu | 34/34 | 6/6 |
| `tani.ebeveyn_havuz_idx` = K0 `havuz_idx` (kart (0b)) | 34/34 | 6/6 |
| `havuz_idx`'in ebeveynden ayrıldığı konumlar = `degisen_konumlar` = `isaretli_konumlar` | 34/34 | 6/6 |
| İşaret = kayıtlı `ebeveyn_marj` < τ_c; yeni üye işaretsiz ve aynı sınıftan | 34/34 | 6/6 |
| İşaret, önbellekten bağımsız yeniden hesapla aynı (marj farkı ≤ 5e−7) | 30/30 | (yalnız AG; ebeveynde önbellek dışı örnek var, atlandı) |
| τ_c, önbellekten yeniden hesapla aynı | ≤ 5e−7 | ≤ 5e−7 |
| `n_isaretli` = **koşum öncesi** CPU seçim denetimindeki değer (17:12–17:16) | 34/34 | **6/6** |
| `rng_seed` = 10 000 + s; `secim_seed` = seed; etiketler = havuz; 8/sınıf; tekrarsız | 34/34 | 6/6 |
| Protokol alanları (`n_egitim`, `govde_adim` 80, `param_sayisi` 109 486 464, setfit 1.2.0, grad_ckpt 1) | aynı | aynı |
| `metrics.json` anahtar farkı | — | yalnız eklenenler: `govde`, `govde_model`, `govde_rev`, `secim_seed` (`govde` = mpnet) |

**Eğitimin değişmediğine dair ek kanıt.** H08 dosyalarına bakılmadı; yalnız bir koşum bu amaçla kullanıldı:
- `onucus_kmeanstemiz_cr_s10` yeni kodla koştu. CR s10 bir plasebo seed'i, yani seçimi kmeans ile aynı.
- tur2a'daki `kmeans_cr_s10` eski kodla koşmuştu.
- İkisi **bit düzeyinde aynı**: Δval = 0, 338 tahminde 0 fark, olasılık farkı 0.

**Sonuç: tutarsızlık yok, kırmızı bayrak yok.** Kod değişikliği geriye uyumlu. Seçim kart tanımıyla ve beklenen ebeveyn ilişkisiyle 40/40 tutarlı.
- Değişiklik öncesi ve sonrası koşumlar karşılaştırılabilir.
- Determinizm (1b) seed'lerinin dördü de (SST-2 s11/s14, CR s11, AG s12) eski kod grubunda. Yeni kodun determinizmi yukarıdaki CR s10 eşleşmesiyle ayrıca teyit edildi.

---

## 1. Ölçüm tablosu (val_accuracy, s10–19, n=10)

| Kol | SST-2 | CR | TREC-6 | AG News |
|---|---|---|---|---|
| K0 `rastgele_taze` (ebeveyn) | 0.8891 ± 0.0158 (min 0.851) | 0.8970 ± 0.0182 (0.867) | 0.7810 ± 0.0426 (0.707) | 0.8217 ± 0.0303 (**0.755**, s14) |
| R20 (dondurulmuş) | 0.8858 | 0.8901 | 0.7838 | 0.8290 |
| `kmeans` s10–19 (H03b) | 0.8856 | 0.8976 | 0.8129 | 0.8614 |
| **H07** `temiz10` s10–19 | 0.8900 ± 0.0151 (0.851) | 0.8973 ± 0.0307 (**0.820**, s19) | 0.7746 ± 0.0407 (0.733) | 0.8408 ± 0.0171 (0.812) |
| `temiz10` s0–9 (H01, tur 1) | 0.8875 | 0.8932 | 0.7886 | 0.8455 |
| **H09** `belirsiz4` s10–19 | 0.8751 ± 0.0240 (0.830) | 0.8781 ± 0.0286 (0.817) | 0.7636 ± 0.0487 (**0.655**) | 0.8414 ± 0.0263 (0.775) |

---

## 2. H07 — temiz10 taze-seed doğrulaması (H01 koşul (b))

### Ölçüm (K0 ile eğitim-seed eşli; çiftler yalnız işaretli konumlarda farklı)

| Veri | Δ_v [boot %95 GA] | eşli t p (Holm4) | Wilcoxon p (Holm4) | K/E/K | Δ^R_v | r_v = std/K0 [GA] | std/R20 | m_v = min − K0 min | p_std / p_min (R20 alt-küme) |
|---|---|---|---|---|---|---|---|---|---|
| SST-2 | +0.09 [−0.45, +0.67] | 0.765 (1) | 0.938 (1) | 4/3/3 | +0.42 | 0.95 [0.46, 1.64] | 0.95 | 0.00 | 0.34 / 1.00 |
| CR | +0.03 [−1.86, +1.45] | 0.975 (1) | 0.547 (1) | 5/2/3 | +0.72 | **1.69** [0.45, 4.26] | 0.99 | **−4.73** | 0.50 / 0.50 |
| TREC | −0.63 [−1.77, +0.62] | 0.355 (1) | 0.416 (1) | 3/0/7 | −0.92 | 0.96 [0.71, 1.40] | 1.27 | +2.61 | 0.89 / 0.50 |
| AG | **+1.91** [+0.94, +3.03] | **0.0085 (0.034)** | **0.0039 (0.016)** | 9/1/0 | +1.18 | **0.57** [0.42, 1.01] | 0.70 | **+5.70** | 0.19 / 0.105 |
| **4 veri** | **Δ̄_taze = +0.35** | toplu 40 çift z-Wilcoxon p = 0.139 (ölçek K0 std; R20 std ile 0.18, ölçeksiz 0.23) | | 21/6/13 | **Δ̄^R = +0.35** | | | | |

### Ön-kayıtlı kural (birebir)

| Adım | Koşul | Bulgu | Sonuç |
|---|---|---|---|
| (0) | n<10 → YETERSİZ | 10 × 4 | ✓ |
| (0b) | `ebeveyn_havuz_idx` ≠ K0 | 40/40 aynı (§0) | ✓ |
| (1) tavan | Δ_v > +3.0 / CR ≥ 0.909 / AG ≥ 0.880 / std/R20 < 0.30; kesin sızıntı CR ≥ 0.924, AG ≥ 0.938 | en büyük Δ_v +1.91 · CR 0.8973 · AG 0.8408 · en küçük oran 0.70 | **tetiklenmedi** |
| (1b) | n_isaretli=0 seed'ler K0 ile birebir aynı mı | SST-2 s11/s14, CR s11, AG s12: Δval 0, Δmacro-F1 0, tahmin farkı 0, olasılık farkı 0 | ✓ |
| (2) A | Δ̄_taze ≥ +0.5 ∧ ∀v Δ_v > −1.0 ∧ Δ̄^R ≥ +0.5 | +0.35 ✗ | **sağlanmadı** |
| (2') B | Δ̄_taze ≥ 0 ∧ ∀v Δ_v > −1.0 ∧ en az bir v'de (m_v ≥ +3.0 ∧ r_v ≤ 0.75) | +0.35 ✓ · en kötü TREC −0.63 ✓ · **AG: m +5.70, r 0.57** ✓ (diğer verilerde m < 3) | **koşullar sağlandı → onay kolu gerekli** |
| (3) | (2) ve (2') yok ∧ (Δ̄_taze < +0.25 ∨ Δ̄^R < +0.25) | (2') sağlandı; ayrıca +0.35 ve +0.35 ≥ 0.25 | tetiklenmedi |

**Karar: B-BEKLEMEDE (AG).**
- Kart (2')'ye göre B yolu ancak onay koluyla geçerli olur. Onay kolu `temizrast10_agnews` s10–19 (10 koşum, ≈ 36 GPU-dk, tur3-plan §5 yedek kalemi 2).
- **Ön-kayıtlı onay ölçütü:** m_AG(temiz10) − m_AG(temizrast10) ≥ +2.0. Bu, min(temizrast10_agnews s10–19) ≤ **0.7920** demektir.
- **Onay kolu geçerse:** H07 DOĞRULANDI (B). H01 TUT kalır, ama iddia AG'nin kuyruğu ve min değeriyle sınırlanır.
- **Onay kolu geçmezse:** (2') düşer. Δ̄_taze ve Δ̄^R ≥ 0.25 olduğu için (3) tetiklenmez, karar **(4) ZAYIF** olur. H01 kapanır, makalede yalnız n=20 Δ ± GA raporlanır ve temiz10 kazanan adayı olamaz.
- **Her iki durumda da A yolu (ortalama kazanç) doğrulanmadı.** temiz10 ortalamada kazanan adayı değil.

> **KAPANIŞ (2026-10-05, onay kolu tur3e, 10/10 GEÇTİ):** `temizrast10_agnews` s10–19 ortalama 0.8236, **min 0.754 (s14) ≤ 0.7920** → m_AG(temizrast10) −0.10, fark +5.80 ≥ +2.0. Önceden sabit ölçüt sağlandı → **H07 DOĞRULANDI (B yolu, AG ile sınırlı); H01 TUT (iddia AG kuyruğu/min).** s14'te K0 0.755, temizrast10 0.754, temiz10 0.812. H08 adı "birleşim" kalır. Ayrıntı: H07/H01 kart Sonuç ekleri, `tahlil-tur4.md` (bütçe §6).

### Kırmızı bayrak taraması
- Tavan tetiklenmedi. Bit-bit aynılık yalnız plasebo seed'lerinde var; bu beklenen determinizm.
- n yeterli. Seçim ∩ val = 0 (tam ve alfanümerik eşleşme, 4 veri). Seçilen etiketler havuzla aynı. Jaccard ≤ 0.055.
- **Bayrak 0.**

**Beklenti sapmaları (bayrak değil, açıkça yazılır):**
1. **AG kuyruk kazancının büyük kısmı tek bir K0 kümesinden geliyor.** K0 AG s14 = 0.755 ve temiz10 bu kümede 0.812 veriyor (5 işaretli değişim). Kart bunu M1 notunda öngörmüştü; R20 koşulunu bu yüzden eklemişti.
   - s14 dışarıda bırakıldığında: AG Δ = +1.49 (t p = 0.008), r_v = 0.72. Ortalama kazanç uç kümeye bağlı değil.
   - Karşılaştırma: belirsiz4 aynı seed'de her sınıfın son 4 konumunu değiştiriyor ve s14'ü yalnız 0.775'e çıkarıyor. Uç kümeyi rastgele bir değişiklik "otomatik" kurtarmıyor. Yine de bu, onay kolunun yerini tutmaz.
2. **CR'de kuyruk tersine döndü.** temiz10 CR s19 = 0.820, K0 s19 = 0.891 (−7.1). Kart CR için r_v 0.8–1.2 bekliyordu; gözlenen r_v 1.69.
   - Mekanizma kısmen ölçüldü. s19'da 4 işaretli örnek değişti (eski marj −0.23 … −0.06, yeni marj +0.08 … +0.30). Pozitif sınıf doğruluğu 0.884'ten 0.749'a, pozitif tahmin oranı 0.598'den 0.497'ye düştü.
   - Yani işaretli örnekleri "çok tipik" örneklerle değiştirmek sınıflar arası sınırı kaydırabiliyor. Bu, s8'deki kurtarmanın ayna görüntüsü.
   - Tek seed olduğu için bayrak sayılmadı. Ama makaledeki "temiz10 kuyruğu kapatır" cümlesi CR için **kurulamaz**.
3. **TREC:** Δ −0.63, ödünleşim HUM −3.3 (p = 0.012). Kartın öngördüğü sınır bilgisi kaybı riski ölçüldü, ama −1 eşiğinin içinde kaldı.

### Makale tablosu (rapor, karar değil): temiz10 s0–19 (n=20) ↔ R20, seed-eşli 80 çift

| Veri | temiz10 n=20 | Δ [boot %95 GA] | eşli t p (Holm4) | Wilcoxon p | kazanç | std oranı |
|---|---|---|---|---|---|---|
| SST-2 | 0.8888 ± 0.0132 | +0.30 [−0.26, +0.84] | 0.317 (0.95) | 0.293 | 9/20 | 0.83 |
| CR | 0.8953 ± 0.0247 (min 0.820) | +0.52 [−0.87, +2.06] | 0.508 (1) | 0.391 | 9/20 | 0.79 |
| TREC | 0.7816 ± 0.0354 | −0.21 [−1.04, +0.60] | 0.624 (1) | 0.629 | 9/20 | 1.10 |
| AG | 0.8431 ± 0.0150 (min 0.812) | **+1.42** [+0.78, +2.15] | **0.0009 (0.0037)** | 0.0007 | 16/20 | 0.61 |
| **Δ̄** | | **+0.51** | 80 çift z-Wilcoxon p = 0.015 | | | |

- s0–9 ile s10–19 arasında seviye farkı yok (Welch p ≥ 0.39, 4 veri).
- "Anlamlı" kelimesi yalnız AG için kullanılabilir (D2: Holm4 < 0.01 ve marj +1.4).
- Yansız tahmin s10–19 yarısı (+1.91 vs K0; +1.18 vs R20).

### Sınıf kırılımı (temiz10 − K0, eşli; kısa)
- **AG:** World +1.9 (p = 0.050), Business **+3.0** (p = 0.029), Sci/Tech +2.0 (p = 0.10); macro-F1 **+1.93** (p = 0.008). Kazanç zor sınıflara yayılmış.
- **TREC:** HUM **−3.3** (p = 0.012), NUM −2.1 (p = 0.068), ENTY +4.2 (p = 0.17).
- **SST-2:** neg +2.1, pos −1.8 (ikisi de n.s.).
- **CR:** ECE 0.045 → 0.038 (p = 0.094).
- Süre, VRAM ve seçim maliyeti: eğitim süresi K0 ile aynı (AG 117 / 120 s). VRAM en fazla 2313 MB (AG s18). Seçim en fazla 4.9 s.

---

## 3. H09 — soğuk-başlangıç belirsizlik `belirsiz4` (katalog #3)

### Uygulama denetimi (0b)
- 4 veri × 10 seed için:
  - önyükleme konumları K0 ile aynı (40/40);
  - BT seçimleri B'nin dışında (40/40);
  - etiketler ve sınıf konumları doğru; 8/sınıf; tekrarsız;
  - `bt_secilen` artan sırada (40/40).
- **BT sıralaması bağımsız olarak yeniden hesaplandı.** Önbellekteki gömmelerle LogReg kuruldu ve her sınıfın en küçük 4 BT'si (eşitlikte küçük indeks) seçildi. SST-2, CR ve TREC'te sonuç 30/30 birebir aynı.
  - AG'de önyükleme örnekleri önbellek dışında kaldığı için yeniden hesap yapılmadı. AG için koşum öncesi CPU denetimi "en küçük 4 BT bağımsız hesapla aynı" sonucunu vermişti.
  - İşaretli oranları koşum öncesi denetimle 4/4 veride aynı.
- Seçim ∩ val = 0. Jaccard ≤ 0.032.

### Ölçüm

| Veri | D_v (vs K0) [GA] | eşli t p (Holm4) | Wilcoxon p (Holm4) | K/E/K | Δ^R_v | − kmeans s10–19 (p) | std/K0 [GA] | std/R20 | min − K0 min |
|---|---|---|---|---|---|---|---|---|---|
| SST-2 | **−1.40** [−2.59, −0.31] | 0.050 (0.100) | 0.053 (0.141) | 3/0/7 | −1.07 | −1.04 (0.29) | 1.51 [1.06, 4.26] | 1.51 | −2.06 |
| CR | **−1.89** [−3.20, −0.56] | 0.027 (0.081) | 0.047 (0.141) | 3/0/7 | −1.20 | −1.95 (0.049) | 1.57 [0.87, 2.69] | 0.92 | −5.03 |
| TREC | **−1.74** [−4.22, +0.71] | 0.224 (0.224) | 0.232 (0.232) | 3/0/7 | −2.02 | **−4.93** (0.016) | 1.14 [0.49, 2.34] | 1.51 | −5.22 |
| AG | **+1.97** [+0.77, +3.20] | 0.015 (0.061) | 0.020 (0.078) | 9/0/1 | +1.24 | −2.00 (0.076) | 0.87 [0.34, 1.16] | 1.07 | +2.00 |
| **4 veri** | **Δ̄_taze = −0.76** | toplu 40 çift z-Wilcoxon **p = 0.069** (R20 std ile 0.13, ölçeksiz 0.14) | | 18/0/22 | **Δ̄^R = −0.76** | Ort. −2.48 | | | |

### Ön-kayıtlı kural (birebir)

| Adım | Koşul | Bulgu | Sonuç |
|---|---|---|---|
| (0) | n<10 | 10 × 4 | ✓ |
| (0b) | önyükleme/BT bozuk | yukarıda: 40/40 doğru, BT 30/30 yeniden hesapla aynı | ✓ |
| (1) tavan | D_v > +3.0 / CR ≥ 0.909 / AG ≥ 0.880 / std/R20 < 0.30 | en büyük D_v +1.97 · CR 0.878 · AG 0.841 · en küçük oran 0.92 | tetiklenmedi |
| (2) TUT | Δ̄_taze ≥ +0.5 ∧ Δ̄^R ≥ +0.5 ∧ ∀v D_v > −1 ∧ p < 0.05 | −0.76 | sağlanmadı |
| **(3) ÖLDÜR** | Δ̄_taze < +0.25 ∨ Δ̄^R < +0.25 | −0.76 ∨ −0.76 | **TETİKLENDİ** |
| (3z) ZARARLI | Δ̄_taze ≤ −0.5 ∧ toplu p < 0.05 (yön negatif) | −0.76 ✓ ∧ **p = 0.069 ✗** | **sağlanmadı** |
| (3n) ETKİSİZ | diğer ÖLDÜR | — | **bu alt tür** |

**Karar: ÖLDÜR — alt tür (3n) "ETKİSİZ".**
- ZARARLI alt türünün yön ve büyüklük koşulu sağlandı, ama toplu test eşiği sağlanmadı (p = 0.069 > 0.05). Eşik gevşetilmedi.
- Bu bir sınır sonuç. D4 cümlesini olduğu gibi yazıyorum:

> "Soğuk-başlangıç breaking-ties (4 rastgele + 4 BT/sınıf), SetFit 8-shot'ta rastgele seçimden iyi değil: Δ̄ = −0.76 puan (vs K0 ve vs R20), toplu p = 0.069. Etki veriye göre değişiyor: SST-2 −1.40, CR −1.89, TREC −1.74, AG +1.97. Hiçbir veride Holm4 < 0.05 yok. Kazanan kmeans'in 2.5 puan altında."

**Bulgu olarak (makale için).**
- Bu kurguda belirsizlik örneklemesi rastgeleyi geçmiyor. Üç veride yön negatif. Bu, MEAL, PATRON ve Lowell 2019'un öngördüğü yönle uyumlu.
- AG'deki pozitif sonuç HAST'ın AGN'de BT için bildirdiği yönle aynı (+0.5). Büyüklüğün bir kısmı K0'ın AG çekilişinin düşük olmasından geliyor: R20'ye karşı +1.24.
- "ZARARLI" kelimesi kuralın p eşiğini geçmediği için **kullanılmaz**.
- Ön-kayıtlı olmayan, yalnız rapor amaçlı bir alt analiz: AG hariç 30 çiftte p = 0.002. Bu analiz post-hoc olduğundan karar değiştirmez; makalede yalnız "veri-heterojen" ifadesiyle anılabilir.

### Mekanizma tanısı (CPU, eğitimsiz)
- **İşaretli oranı** (temiz10 τ_c ile): SST-2 %16.3, CR %18.8, TREC %25.4, AG %16.9. Nominal oran %10, yani BT örnekleri işaretli örneklerde 1.6–2.5 kat fazla temsil ediliyor. Ama her veride oran **< %30**.
  - Kartın ön-kayıtlı tanı kuralı gereği "zarar etiket-belirsiz/aykırı örneklerle örtüşmeden geliyor" cümlesi **kurulamaz**. Mekanizma "açıklanamadı" diye yazılır. Bu kural ZARARLI için yazılmıştı; burada bilgi olarak uygulandı.
- **Toplu sorgu fazlalığı (hipotez 4) desteklenmedi.** Aynı sınıftaki BT örneklerinin ortalama kosinüs benzerliği K0'ın aynı konumlarından düşük: 0.244/0.218/0.187/0.099 ve 0.295/0.231/0.208/0.104. BT örnekleri birbirine benzemiyor, aksine daha dağınık ve daha az tipik.
  - Bu, H04'ün "kazancın kaynağı merkezlik" bulgusuyla tutarlı: belirsizlik, tipikliğin tersine giden bir seçim.
- **Sorgu modeli kalitesi ile zarar arasında ilişki yok.** Önyükleme LogReg'inin R doğruluğu ile D arasında ρ −0.12 … −0.25 (p ≥ 0.49). "Sorgu modeli kötüyse belirsizlik daha zararlı" önermesi desteklenmedi.
- **Varyans:** std/K0 SST-2'de 1.51 (GA [1.06, 4.26], 1'i dışlıyor), CR 1.57, TREC 1.14. Kartın beklediği aralık 1.0–1.6. TREC min 0.655 (s16): R20 min'in 5.2 puan altında, alt sınırın (0.587) üstünde.

### Sınıf kırılımı (belirsiz4 − K0; kısa)
- **SST-2:** neg **−5.5** (p = 0.050), pos +2.6. Pozitif tahmin oranı 0.518'den 0.558'e çıkıyor; sınıf dengesi pozitife kayıyor. macro-F1 −1.44 (p = 0.050).
- **CR:** pos −2.4, neg −1.0. macro-F1 **−1.97** (p = 0.025).
- **TREC:** DESC **−7.7** (p = 0.13), ENTY −2.7, ABBR +5.0. Kayıp, kmeans'in kazandığı sınıflarda (DESC/ENTY).
- **AG:** World +2.8, Business +3.6, Sci/Tech +1.2. macro-F1 +2.03 (p = 0.018).
- ECE dört veride de K0'dan farksız (p ≥ 0.40). Eğitim süresi ve VRAM K0 düzeyinde (VRAM en fazla 2149 MB). Seçim en fazla 3.8 s.

### Kırmızı bayrak taraması
- Tavan yok, bit-aynılık yok, n yeterli, uygulama doğru. **Bayrak 0.**
- **Beklenti sapması:** AG +1.97, kartın AG aralığının (−2.0 … +1.0) üstünde. Yön literatürdeki tek doğrudan SetFit kanıtıyla (HAST, AGN BT +0.5) aynı. Fazlanın yaklaşık 0.7 puanı K0'ın düşük AG çekilişinden. Sapma tavanın (+3) çok altında; İNCELE gerekmiyor.

---

## 4. H08 — `kmeanstemiz` (kmeans → temiz10 marj filtresi) — **ÖLDÜR ("ek getiri yok")**

*Ek tahlil, tur3c bittikten sonra yazıldı (40/40 rc=0). `beklenti-tur3c-asama3.md` ve `tek-kosum-tur3c-asama3.md` GEÇTİ. Tek-koşum kapısında yalnız 8 BİLGİ satırı var: farklı kümelerde tesadüfi eşit doğruluk.*
- **Tekrar üretim:** `CUDA_VISIBLE_DEVICES="" env/.venv/Scripts/python.exe scripts/tahlil_tur3_h08.py` → `sonuclar/analiz_cache/tahlil_tur3_h08_cikti.txt` (+ `.json`). Bu bölümdeki her sayı bu çıktıdan alındı.
  - Test dosyası okunmadı: 550 koşum dizininde `test_*` anahtarı 0.
  - GPU kullanılmadı (tur3e koşuyor).
- **Süzme:** `kmeanstemiz_<v>` s10–19 yalnız `kuyruk == tur3c`; ebeveyn `kmeans_<v>` s10–19 yalnız `tur2a`. Duman ve ön-uçuş koşumları ad eşleşmesiyle dışlandı. Her hücrede n = 10, seed başına tek koşum.
- **Koşumlar:** `runs/20261004-202320_kmeanstemiz_sst2_s10` … `runs/20261004-213138_kmeanstemiz_agnews_s19` (40).

### 4.1 Uygulama ve tek-değişken denetimi (kart (0b)/(0c))

| Denetim (koşum sonrası `secim.json`, 4 veri × 10 seed) | Sonuç |
|---|---|
| `config.ebeveyn` = aynı seed'li tur2a kmeans koşumu; `ebeveyn_havuz_idx` = kmeans `havuz_idx` | 40/40 |
| `kume_boylari` ve küme merkez kosinüsleri = kmeans `tani.sinif` | 40/40 |
| `havuz_idx`'in kmeans'ten ayrıldığı konumlar = `degisen_konumlar` = `isaretli_konumlar` − `yedeksiz` | 40/40 |
| İşaret = kayıtlı `ebeveyn_marj` < τ_c; önbellekten bağımsız yeniden hesapla aynı (marj farkı ≤ 5e−7; τ_c farkı ≤ 1e−5) | 40/40 |
| Yeni üye aynı kümede, aynı sınıfta ve işaretsiz (yeni marj ≥ τ_c; yeni marj önbellekten yeniden hesapla aynı) | 40/40 |
| `n_isaretli` ve `n_degisen` = koşum öncesi ön-tanı (`secim_denetimi_tur3_<v>.json`) | 40/40 |
| 8/sınıf, tekrarsız, etiket = havuz; seçilen ∩ val = 0 (tam + alfanümerik); Jaccard ≤ 0.143 | ✓ |

**Ön-tanı (seçim, eğitimsiz): işaretli oran ve değişen seed'ler**

| Veri | İşaretli oran (ort) | n_isaretli s10..19 | n_degisen s10..19 | Değişen seed | Plasebo seed |
|---|---|---|---|---|---|
| SST-2 | %1.9 | 1,0,0,0,0,1,0,0,0,1 | aynı | 3 (s10, s15, s19) | 7 |
| CR | %0.6 | yalnız s15'te 1 | aynı | 1 (s15) | 9 |
| TREC | **%11.0** | 6,6,8,4,5,6,5,5,4,4 | 6,5,8,3,4,4,4,5,3,4 | 10 (hepsi) | 0 |
| AG | %1.6 | 0,1,1,1,0,2,0,0,0,0 | aynı | 4 (s11, s12, s13, s15) | 6 |

- **TREC'te 7 konumda yedek bulunamadı** (`yedeksiz`). Kural gereği bu konumlardaki üye korundu.
  - Yedi konumun hepsi **ABBR** sınıfında: s11 ve s15 küme 6, s13 küme 3, s14 küme 2, s15 küme 7, s16 küme 0, s18 küme 0.
  - Bu kümelerin alt örneklem boyu 1–3. ABBR havuzda 76 örnek, alt örneklemde 38.
  - τ_ABBR = +0.046; diğer sınıflarda τ < 0. Küçük kümede işaretsiz aday kalmıyor.
  - Sonuç: TREC'te 53 işaretli konumdan 46'sı değişti.
- **Değişimin niteliği:**
  - Marj yükseldi: SST-2 −0.017 → +0.118; CR −0.038 → +0.076; TREC −0.103 → +0.023; AG −0.143 → +0.094.
  - Küme merkezine kosinüs biraz düştü: −0.017 / −0.060 / −0.060 / −0.029.
  - TREC'teki 46 değişimin sınıfları: NUM 15, DESC 10, HUM 9, ABBR 7, LOC 3, ENTY 2. Kartın hedef aldığı DESC/ENTY sınırı değişimlerin yalnız %26'sını oluşturuyor.

**(0b) Plasebo determinizmi: bit düzeyinde aynı.**
- Seçimi değişmeyen 22 seed (SST-2 7, CR 9, AG 6) kmeans ile karşılaştırıldı: `havuz_idx` 22/22 aynı, |Δval| = 0, |Δmacro-F1| = 0. 22 koşumun val tahminlerinde fark 0, olasılık farkı 0.
- Değişiklik bu seed'lerde gerçekten devreye girmedi ve eğitim deterministik.
- Değişen 18 seed'in hepsinde val tahmini kmeans'ten ayrılıyor (9–55 tahmin). Değişiklik devreye girdiği her yerde çıktıyı değiştirdi; bit-aynılık yalnız plasebolarda var.
- **R5/P-plasebo bayrağı yok.**

### 4.2 Ölçüm (val_accuracy, s10–19, kmeans ile eşli)

C_v kart tanımıyla hesaplandı: 10 çiftin ortalaması; değişmeyen seed'ler 0 fark (eşitlik) olarak sayıldı. "Değişen" sütunu yalnız seçimi değişen seed'lerdeki koşullu etkidir. Bu sütun rapor içindir; karar C_v ile verilir.

| Veri | kmeanstemiz | kmeans s10–19 | **C_v** [boot %95 GA] | eşli t p (Holm4) | Wilcoxon p (Holm4) | K/E/K | Değişen n · C_v(değişen) | std oranı [GA] | m_v | − K0 | − R20 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SST-2 | 0.8861 ± 0.0120 | 0.8856 ± 0.0115 | **+0.06** [−0.24, +0.38] | 0.72 (1) | 0.75 (1) | 2/7/1 | 3 · +0.19 | 1.04 [0.75, 1.34] | −0.23 | −0.30 | +0.03 |
| CR | 0.8991 ± 0.0172 | 0.8976 ± 0.0160 | **+0.15** [0.00, +0.44] | — (tek fark) | 1.0 (1) | 1/9/0 | 1 · +1.48 | 1.07 [1.00, 1.29] | 0.00 | +0.21 | +0.90 |
| TREC | 0.8134 ± 0.0171 | 0.8129 ± 0.0177 | **+0.06** [−1.12, +1.18] | 0.93 (1) | 0.77 (1) | 3/0/7 | 10 · +0.06 | 0.97 [0.37, 1.80] | 0.00 | **+3.25** (p 0.026) | +2.96 |
| AG | 0.8651 ± 0.0106 | 0.8614 ± 0.0112 | **+0.37** [+0.07, +0.81] | 0.10 (0.41) | 0.125 (0.50) | 4/6/0 | 4 · +0.93 | 0.94 [0.53, 1.18] | 0.00 | **+4.34** (p 0.003) | +3.61 |
| **4 veri** | | | **C̄ = +0.16** | toplu z-Wilcoxon (ölçek kmeans std; 18 sıfır-dışı çift) **p = 0.18** (R20 std ile 0.18, ölçeksiz 0.23) | | 10/22/8 | 18 · +0.35 (Wilcoxon p 0.23) | | | | |

- Ham ortalamalar görevde verilen değerlerle aynı: 0.8861 / 0.8991 / 0.8134 / 0.8651 ↔ kmeans 0.8856 / 0.8976 / 0.8129 / 0.8614.
- **TREC** seed farkları (puan): −0.19, +0.93, **−3.92** (s12, 8 değişim), +2.99, −0.37, −0.19, −0.19, +2.80, −0.56, −0.75. Etki ortalamada sıfır, seed başına ±4 puana kadar saçılıyor. Değişiklik TREC'te gürültü ekliyor, yön vermiyor.
- **AG:** 4 değişen seed'in dördü de pozitif (+2.00, +0.30, +0.70, +0.70). 4 çiftte Wilcoxon'un ulaşabileceği en küçük p 0.125. Yön tutarlı, ama n = 4 ile anlamlılık mümkün değil.
- **Kuyruk:** m_v CR, TREC ve AG'de 0.00; en kötü küme ya değişmeyen bir seed'de ya da aynı değere düşüyor. SST-2'de m_v −0.23. std oranı 0.94–1.07.
  - Kartın kuyruk hedefi (CR m_v 0…+2) gerçekleşmedi: CR'nin en kötü kümesi (s14, 0.8698) bir plasebo seed'i.

### 4.3 Ön-kayıtlı kural (birebir)

| Adım | Koşul | Bulgu | Sonuç |
|---|---|---|---|
| (0) | herhangi bir v'de n < 10 | 10 × 4 | ✓ |
| (0a) | ön-tanıda hiç değişmeyen v → UYGULANAMAZ_v | her veride ≥ 1 değişen seed (CR'de yalnız 1) | UYGULANAMAZ yok |
| (0b) | işaretli=0 (değişmeyen) seed'ler bit düzeyinde aynı değil → İNCELE | 22/22 aynı (val, macro-F1, tahmin, olasılık) | ✓ |
| (0c) | `kume_boylari` farklı / işaretsiz konum değişmiş / yeni üye başka kümeden → İNCELE | 40/40 temiz (§4.1) | ✓ |
| (1) tavan | C_v > +3.0 / CR ≥ 0.909 / AG ≥ 0.880 / SST-2 veya TREC − R20 > +4.0 / std/R20 < 0.30 | max C_v +0.37 · CR 0.8991 · AG 0.8651 · SST-2 +0.03, TREC +2.96 · min std/R20 0.43 | tetiklenmedi |
| (2) TUT (A) | C̄ ≥ +0.5 ∧ ∀v C_v > −1.0 ∧ toplu z-Wilcoxon p < 0.05 | **+0.16 ✗** · ✓ · 0.18 ✗ | sağlanmadı |
| **(3) ÖLDÜR** | C̄ < +0.25 | **+0.16 < 0.25** | **TETİKLENDİ** |
| (4) ZAYIF | diğer durumlar | — | — |

**Karar: ÖLDÜR ("ek getiri yok").**
- Kart kapanır; kmeans kazanan aday olarak kalır.
- Ek seed ve ablasyon yok (kart: ÖLDÜR/ZAYIF → ablasyon yok; M9).

**D4 cümlesi (kartın şablonuyla):**
> "Merkeze-en-yakın seçime marj filtresi eklemek val doğruluğunu artırmıyor (C̄ = +0.16 puan; toplu p = 0.18; işaretli oran SST-2 %1.9, CR %0.6, AG %1.6, TREC %11.0). temiz10'un etkisi merkezlik tarafından zaten karşılanıyor."

**Adlandırma.** Kart kuralına göre H07 (3) veya (4) çıkarsa ad "kmeans'e marj filtresi" olur. H07 onay kolu (tur3e) şu an koşuyor. Karar ve sayılar adlandırmadan bağımsız.

### 4.4 Yorum: 2×2 (kmeans × marj filtresi, s10–19) ve H07 ile ilişki

| s10–19 ort | K0 (yok × yok) | temiz10 (yok × var) | kmeans (var × yok) | kmeanstemiz (var × var) | filtre etkisi, K0 tabanında | filtre etkisi, kmeans tabanında | I_v (rapor) |
|---|---|---|---|---|---|---|---|
| SST-2 | 0.8891 | 0.8900 | 0.8856 | 0.8861 | +0.09 | +0.06 | −0.03 (p 0.92) |
| CR | 0.8970 | 0.8973 | 0.8976 | 0.8991 | +0.03 | +0.15 | +0.12 (p 0.90) |
| TREC | 0.7810 | 0.7746 | 0.8129 | 0.8134 | −0.63 | +0.06 | +0.69 (p 0.50) |
| AG | 0.8217 | 0.8408 | 0.8614 | 0.8651 | **+1.91** | +0.37 | **−1.54** (p 0.025, düzeltmesiz) |
| Ort. | | | | | +0.35 | +0.16 | Ī −0.19 |

- **Ana etki kmeans'ten geliyor.**
  - kmeans sütunundaki farklar büyük (TREC +3.2, AG +4.0), filtre sütunundakiler küçük.
  - kmeanstemiz − K0: TREC'te +3.25 (p 0.026), AG'de +4.34 (p 0.003). Bunun yaklaşık %90'ı kmeans'in tek başına etkisi.
- **Mekanizmalar örtüşüyor, toplanmıyor.** Kartın karşı argümanı doğrulandı: merkeze en yakın üye zaten düşük marjlı örnekleri dışlıyor.
  - İşaretli oran SST-2, CR ve AG'de %0.6–1.9. Rastgele seçimde nominal oran %10; temiz10 tur 1'de de ≈ %10.
  - Filtrenin üzerinde çalışacağı örnek neredeyse kalmıyor.
  - Bu, H04'ün "kmeans kazancının ≈ %90'ı küme içi tipiklikten" bulgusunun ayna görüntüsü: tipiklik ve marj temizliği aynı örnekleri hedefliyor.
- **H07'nin AG kuyruk bulgusuyla ilişki.**
  - temiz10'un AG kazancı (+1.91 vs K0) kısmen K0'ın kötü kümelerini kurtarmaktan geliyordu: s14 0.755 → 0.812. s14 hariç kazanç +1.49.
  - kmeans bu kuyruğu AG'de zaten yok ediyor: kmeans min 0.843, std 0.011; K0'da min 0.755, std 0.030.
  - Filtre kmeans'in üstüne yalnız 4 seed'de 5 örnek değiştirdi ve +0.37 getirdi.
  - Bu yüzden AG'deki negatif etkileşim beklenen yönde: I_AG −1.54, düzeltmesiz p 0.025; I_v kartta yalnız rapor amaçlı. **Filtrenin AG kazancı, kmeans'in zaten kapattığı kuyruktaydı.**
  - Bu gözlem H07 onay kolunun sonucundan bağımsız olarak geçerli. Onay kolu AG kuyruğunu temiz10'a özgü bulursa makale cümlesi şu olur: "marj filtresi rastgele seçimin AG kuyruğunu kapatıyor, ama bu kuyruk kmeans'te zaten yok."
- **TREC'te etkileşim pozitif, ama gürültü düzeyinde.**
  - Filtre K0 tabanında −0.63, kmeans tabanında +0.06 (I +0.69, p 0.50).
  - TREC'te kmeans seçimleri işaretli örnek bile içeriyor (%11.0). Nedeni, sınıf sınırına oturan küçük alt modlar (ABBR, NUM).
  - Değişimin net etkisi sıfır; seed başına saçılma ±4 puan. Bu, kartın "TREC'te hem temizlik hem bilgi kaybı" öngörüsüyle uyumlu.

**İkincil metrikler (kmeans ile eşli).**
- Hiçbir sınıfta Holm düzeyinde fark yok.
- TREC: NUM +1.16 (p 0.023, düzeltmesiz; 6 sınıf), HUM −1.16 (p 0.15). kmeans'in HUM bedeli değişmiyor.
- AG: macro-F1 +0.36 (p 0.09), Sci/Tech +0.36.
- ECE değişmedi (TREC 0.061 → 0.056).
- Eğitim süresi aynı (AG 153 s ↔ 150 s), seçim ≤ 0.8 s, VRAM ≤ 2146 MB.
- Ödünleşim yok.

### 4.5 Kırmızı bayrak taraması ve beklenti sapmaları

- Tavan tetiklenmedi.
- Bit-aynılık yalnız plasebo seed'lerinde var; bu beklenen determinizm. Değişen 18 seed'in hepsi kmeans'ten ayrışıyor.
- n yeterli, sızıntı 0, uygulama 40/40.
- **Bayrak 0.**

**Sapma 1 (ön-tanı).**
- Kartın işaretli oran beklentisi %2–8 idi. SST-2, CR ve AG bunun altında (%0.6–1.9), TREC üstünde (%11.0).
- TREC'te seed başına değişen örnek 4.6; beklenti 1–4 idi.
- CR'de plasebo payı 0.9; beklenti 0.3–0.7 idi.
- Karar bunlardan etkilenmiyor: kart (0a) yalnız hiç değişmeyen veri için tanımlı.

**Sapma 2 (TREC yedeksiz).**
- 7 ABBR konumunda kümede işaretsiz aday bulunamadı, bu yüzden üye korundu. Kart bu durumu "beklenmez" diye yazmıştı.
- Kural önceden yazıldığı için uygulama doğru. Etkisi: 53 işaretten 7'si değişmedi.

**Beklentiyle uyum.**
- Etki büyüklüğü kartın veri başına aralıklarının hepsinin içinde: SST-2 ±0.5, CR −0.5…+1.0, TREC ±1.0, AG −0.3…+0.8.
- C̄ +0.16, merkez beklentiye (+0.1) yakın.
- Kartın en olası sonucu (P(ÖLDÜR) ≈ 0.60) gerçekleşti.

---

## 5. S / D / I özeti

- **S (uygulama) — YEŞİL.**
  - Kod değişikliği öncesi ve sonrası seçim 40/40 tutarlı. Yeni kodun eğitim çıktısı eski kodla bit düzeyinde aynı (CR s10).
  - Plasebo seed'leri birebir aynı. BT yeniden hesapla 30/30 aynı.
  - Test anahtarı 0, seçilen ∩ val 0.
  - Tek-koşum kapılarındaki BİLGİ satırları tesadüfi eşit doğruluk (kümeler ve tahminler farklı).
- **D (davranış).**
  - temiz10'un ortalama etkisi yalnız AG'de tekrarlandı. AG'de iki bağımsız seed yarısında da pozitif (+0.93 vs baseline, +1.91 vs K0; n=20 Holm4 0.004).
  - Diğer üç veride etki ≈ 0, TREC'te hafif negatif.
  - Kuyruk etkisi veriye bağlı ve iki yönlü: AG'de uç küme kurtarıldı (+5.7), CR'de yeni bir kötü küme oluştu (−7.1, s19).
  - Belirsizlik ailesi üç veride negatif, AG'de pozitif. Mekanizma ne aykırı-örnek örtüşmesi ne de sorgu fazlalığı. Ölçülen tek tutarlı imza tipiklik kaybı.
- **I (iddia).**
  - "temiz10 ortalamayı artırır" iddiası **kurulamaz**: A yolu düştü, Δ̄_taze +0.35.
  - "temiz10 AG'de kazanç sağlar" iddiası n=20'de anlamlı ve raporlanabilir. Kuyruk iddiası onay koluna kadar askıda.
  - "Soğuk-başlangıç belirsizlik 8-shot'ta rastgeleyi geçmez" iddiası kurulabilir. "Zararlıdır" iddiası **kurulamaz** (p = 0.069).

**Kart kararları:**
- H07: **B-BEKLEMEDE** (AG; onay kolu `temizrast10_agnews` s10–19).
- H09: **ÖLDÜR (3n ETKİSİZ; ZARARLI sınırda, p = 0.069)**.
- H08: **ÖLDÜR ("ek getiri yok"; C̄ +0.16, toplu p 0.18)**. Ek tahlil §4, tur 3 kapanışı §8.
- H01: koşullu TUT → **askıda** (onay kolu geçerse TUT, iddia AG kuyruğuyla sınırlı; geçmezse ZAYIF, kapanır).

**Kırmızı bayrak: 0.** §0'daki kod değişikliği teyidi temiz.

---

## 6. Bütçe ve durma kuralı

| Kalem | GPU-saat (`.done sure_sn`, duvar) |
|---|---|
| Tur 2 sonu kullanılan (tahlil-tur2 §7) | ≈ 11.5 |
| tur3a (H07, 40) | 1.102 (plan 1.13) |
| tur3b (H09, 52: duman 4 + ön-uçuş 8 + tam 40) | 1.311 (plan 1.45) |
| **Tur 3 gerçekleşen (H07 + H09)** | **≈ 2.41** (plan 2.58; oran 0.94) |
| tur3c (H08) bu ana kadar (11 koşum) | 0.121 (koşuyor; plan 1.48) |
| **Kullanılan toplam (şu an)** | **≈ 14.0 / 28** (bütçe kullanıcı onayıyla 28 GPU-sa) |
| Kalan | **≈ 14.0** · tur3c'nin kalanı ≈ 1.35 düşülünce ≈ 12.6 |
| Planlı tur 4–5 kuyrukları (beklenen) | ≈ 10.4 → K5 yedeği ≈ 2.2 |
| H07 onay kolu `temizrast10_agnews` s10–19 | ≈ 0.6 → K5 yedeği ≈ 1.6 (K5 A+ yöntemi ≈ 0.3 ile yeterli) |

- 16:28'den sonra tur2 ve tur3 dışında koşum yok.
- Tur sayısı: 3/8 (tur 3, H08 bitince kapanır).

**Durma sayacı.** Tanım tahlil-tur1/tur2'deki gibi: turun performans kartının Δ̄'si ebeveyne karşı ≥ 0.5 ise sayaç sıfırlanır.
- H09 Δ̄ −0.76 < 0.5. H07 bir kapanış ölçümü ve H03b gibi sayılıyor; Δ̄_taze +0.35 < 0.5.
- Bu yüzden **sayaç H08'e bağlı**:
  - **Gevşek okuma:** H08 TUT ise 0/2, değilse **1/2**.
  - **Katı okuma:** H08 TUT ise 0/2, değilse 1/2.
  - H08 sonucu gelmeden iki okuma aynı noktada.
- Kullanıcı kararı (2026-10-04): durma kuralı tur 4'te tetiklense de tur 5 koşulur, sonra K5. Bu nedenle sayaç K5 zamanlamasını değiştirmiyor.

---

## 7. Öneriler (karar şef/kullanıcıda)

1. **H07 onay kolu** `temizrast10_agnews` s10–19 (10 koşum, ≈ 36 GPU-dk). Kart (2') gereği zorunlu, yoksa H07 B-BEKLEMEDE'de kalır.
   - Kod değişmedi (H05'in kodu ve `--secim temizrast10`). Duman ve ön-uçuş gerekmez; beklenti dosyası koşumdan önce yazılmalı.
   - Önerilen sıra: tur3c'den hemen sonra, tur4b'den önce. Bütçe K5 yedeğinden düşer (yukarıdaki tablo).
   - Ölçüt önceden sabit: min(temizrast10_agnews s10–19) ≤ 0.7920 → DOĞRULANDI (B). Aksi hâlde ZAYIF.
   - Varyant adı `temizrast10_agnews` tur 2 (s0–9) ile ortak → tahlilde seed aralığıyla süzülür.
2. **H09 ailesi kapandı.** GPU'lu ablasyon yok (kart). "BT + temiz10 filtresi" ya da "BT + çeşitlilik" kollarını önermiyorum: üç veride negatif yön var ve mekanizma tanısı fazlalık ya da aykırı örtüşmesi göstermiyor. Bütçe tur 4–5 kartlarında daha verimli.
3. **Makale haritası (katalog #3 satırı) tamam:** belirsizlik = ETKİSİZ / negatif eğilimli. Başarısız denemeler tablosuna (D4) H09 girer. H01 A yolu için "taze seed'de ortalama tekrarlanmadı" satırı onay kolunun sonucuna göre yazılır.
4. **K5 ana tablosu değişmiyor:** kazanan kmeans. temiz10 için yalnız AG satırı "anlamlı" (n=20). Kuyruk iddiası onay koluna bağlı.

---

## 8. Tur 3 kapanışı (genel özet; H08 eklendikten sonra)

*2026-10-04, tur3c bittikten sonra. H07 bölümü (§2) değiştirilmedi. **H07 onay kolu (`temizrast10_agnews` s10–19, tur3e) şu an koşuyor.** Sonucu §2'ye ek olarak yazılacak; tur 3'ün açık kalan tek kalemi bu.*

### 8.1 Kart kararları (tur 3)

| Kart | Ne | Ebeveyn | Ana ölçüm | Karar |
|---|---|---|---|---|
| H07 | temiz10 taze-seed (H01 koşul b) | K0 s10–19 | Δ̄_taze +0.35 (AG +1.91, Holm4 0.034) | **B-BEKLEMEDE** (onay kolu koşuyor; ölçüt min ≤ 0.7920 → DOĞRULANDI, aksi hâlde ZAYIF) |
| H09 | soğuk-başlangıç BT `belirsiz4` | K0 s10–19 | Δ̄_taze −0.76 (toplu p 0.069) | **ÖLDÜR (3n ETKİSİZ)** |
| H08 | `kmeanstemiz` (kmeans + marj filtresi) | kmeans s10–19 | C̄ +0.16 (toplu p 0.18) | **ÖLDÜR ("ek getiri yok")** |

- Tur 3 kırmızı bayrak sayısı **0** (§0, §2, §3, §4.5).
- S (uygulama) dört kart için de YEŞİL. H08'de 22 plasebo seed bit düzeyinde aynı; tek-değişken denetimi 40/40.

### 8.2 Kazanan aday: kmeans tek başına mı, kmeanstemiz mi?

| s10–19 (n=10, val) | SST-2 | CR | TREC | AG | Ort. − R20 (puan) |
|---|---|---|---|---|---|
| R20 (dondurulmuş taban) | 0.8858 | 0.8901 | 0.7838 | 0.8290 | — |
| **kmeans** (H03b TUT) | 0.8856 | 0.8976 | 0.8129 | 0.8614 | +1.72 |
| kmeanstemiz (H08 ÖLDÜR) | 0.8861 | 0.8991 | 0.8134 | 0.8651 | +1.88 |
| kmeanstemiz − kmeans (C_v) | +0.06 | +0.15 | +0.06 | +0.37 | C̄ +0.16 (p 0.18) |

**Kazanan aday: `kmeans` tek başına.**
- kmeanstemiz ham ortalamada 0.16 puan önde. Fark ön-kayıtlı ÖLDÜR eşiğinin (+0.25) altında ve toplu testte anlamsız (p 0.18).
- 40 çiftin 22'si tanım gereği eşit; değişen 18 çiftte 10 kazanç, 8 kayıp.
- Ek bir bileşen getirmeyen birleşim kazanan olarak seçilmez. "Kazananın laneti" riski de taşır.
- kmeans'in yansız kanıtı tahlil-tur2'de: n=20 ↔ R20, TREC +2.83 ve AG +3.08 (Holm4 < 0.01). H04 mekanizmayı merkezlik olarak açıkladı.
- K5 ana tablosu değişmiyor.
- tur3-plan §5'teki koşullu "H08 TUT → kmeanstemiz s0–9 taze-seed (≈ 1.2 GPU-sa)" kalemi **tetiklenmedi**. Bu bütçe K5 yedeğinde kalır.
- **Makaleye giren:** 2×2 tablo (K0 / temiz10 / kmeans / kmeanstemiz, s10–19; §4.4). "Mekanizmalar örtüşüyor" bulgusu ablasyon tablosuna ve başarısız denemeler tablosuna (D4) girer.

### 8.3 Tur 3 Δ ve durma sayacı

**Tanım (tahlil-tur1 §7 / konu.md):** ardışık 2 turda turun en iyi Δ̄'si (val, ortalama, kartın kendi ebeveynine/kontrolüne karşı) < 0.5 puan → durma.

| Tur | En iyi Δ̄ (kart) | ≥ 0.5? | Sayaç (gevşek = tahlil-tur1 tanımı) | Katı okuma ("en iyi val ortalamasında artış") |
|---|---|---|---|---|
| 1 | +1.95 (H03) / +0.66 (H01 TUT) | evet | 0/2 | 0/2 |
| 2 | +1.72 (H03b) | evet | 0/2 | 1/2 (kmeans'e yeni strateji eklenmedi) |
| **3** | **+0.35** (H07 Δ̄_taze; H08 C̄ +0.16; H09 −0.76) | **hayır** | **1/2** | **2/2** (H08 ÖLDÜR; en iyi val ortalaması kmeans'te sabit) |

- **Tahlil-tur1 tanımıyla tur 3 sonu durma sayacı 1/2.**
- Şeffaflık düzeltmesi: §6'da katı okuma için "H08 TUT değilse 1/2" yazılmıştı. O satır tahlil-tur2'deki katı sayacın zaten 1/2 olduğunu hesaba katmıyordu. Doğrusu katı okumada 2/2.
- **Kullanıcı kararı (2026-10-04): durma kuralı tetiklense de tur 4 ve tur 5 koşulur, sonra K5.** Bu nedenle iki okuma da K5 zamanlamasını değiştirmiyor.
- Tur 4 bir ablasyon/genelleme turu (H10, H13, H16, H15). Kazanç Δ'sı üretmezse gevşek sayaç tur 4 sonunda 2/2 olur. Kullanıcı kararı gereği tur 5 yine koşulur.

### 8.4 Bütçe (kullanıcı onaylı üst sınır 28 GPU-sa)

| Kalem | GPU-saat (`.done sure_sn`, duvar) |
|---|---|
| Tur 2 sonu kullanılan (tahlil-tur2 §7, H06 dahil) | ≈ 11.5 |
| tur3a (H07, 40) | 1.102 (plan 1.13) |
| tur3b (H09, 52) | 1.311 (plan 1.45) |
| tur3c (H08, 52: duman 4 + ön-uçuş 8 + tam 40) | **1.393** (plan 1.48) |
| **Tur 3 toplam** | **≈ 3.81** (plan 4.07; oran 0.94) |
| **Kullanılan toplam** | **≈ 15.3 / 28** |
| Kalan | **≈ 12.7** |
| tur3e (H07 onay kolu, koşuyor) | ≈ 0.6 → kalan ≈ 12.1 |
| Planlı tur 4–5 kuyrukları (tur4b, tur3d, tur4d, tur4e, tur5a–c) | ≈ 10.4 → **K5 yedeği ≈ 1.7** |

- Tur 3 / 8 kapandı (H07 onay kolu hariç).
- 16:28'den sonra tur 2–5 kuyrukları dışında koşum yok.
- K5 yedeği ≈ 1.7, A+ yönteminin ihtiyacını (≈ 0.3) ve reaper/yeniden koşum payını karşılıyor. Tetiklenmeyen H08 taze-seed kalemi (≈ 1.2) bu yedeğin içinde serbest kaldı.

### 8.5 Tur 3 S / D / I (kapanış)

- **S (uygulama): YEŞİL.** Üç kart; 120 tam koşum (+ 24 duman/ön-uçuş). Seçim denetimleri 40/40 (H07, H08) ve 30/30 BT yeniden hesap (H09). Plasebo determinizmi H07'de 4/4, H08'de 22/22 bit düzeyinde aynı. Test kilidi korundu.
- **D (davranış):** 8-shot SetFit'te seçim kazancının taşıyıcısı **küme içi tipiklik (kmeans)**.
  - Marj temizliği tek başına yalnız AG'de etkili. kmeans'in üstüne neredeyse hiçbir şey eklemiyor, çünkü kmeans seçimleri marj filtresine %0.6–1.9 oranında takılıyor (TREC %11).
  - Belirsizlik örneklemesi tipikliğin tersine gidiyor ve rastgeleyi geçmiyor.
- **I (iddia):**
  - "kmeans kazanan aday" iddiası değişmedi.
  - "Marj filtresi kmeans'i iyileştirir" iddiası **kurulamaz**.
  - "Tipiklik ve marj temizliği büyük ölçüde aynı örnekleri hedefliyor (işaretli oran %10 → %0.6–1.9; AG etkileşimi −1.54)" iddiası kurulabilir. Etkileşim testi düzeltmesiz ve kartta rapor amaçlı olduğu için yalnız "gözlem" düzeyinde.
  - temiz10'un AG kuyruk iddiası H07 onay koluna bağlı.

### 8.6 Sonraki adım (şef/kullanıcı)

1. **tur3e bitince H07 kapanışı:** §2'ye ek. Ölçüt önceden sabit: min(temizrast10_agnews s10–19) ≤ 0.7920. Bu sonuç H08'in adlandırmasını da belirler ("birleşim" ↔ "kmeans'e marj filtresi").
2. **Kuyruk sırası değişmiyor:** tur4b → tur3d (H10 tipik8; 2×2'nin "kapsama" ablasyonunu tamamlar) → tur4d → tur4e → tur5a–c.
3. H08 için tur 4'te taze-seed kalemi açılmaz (ÖLDÜR).
