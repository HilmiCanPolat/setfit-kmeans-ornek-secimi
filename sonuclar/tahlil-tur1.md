# Tur 1 Tahlili — 1.7 · Hangi 8 Örnek? (K4c, deney-tahlilci mod 2)

*2026-10-04 · girdi: `leaderboard-tur1-{sst2,cr,trec,agnews}.md/csv`, `beklenti-tur1-asama3-birlesik.md`,
H01–H03 kartları + SIRALAMA (K0), `hata-analizi.md`, `replikasyon.md`, `runs/*/{metrics.json,secim.json,.done,preds_val.csv}`.*
**Test kilidi korundu:** `test.parquet`, `preds_test_kilitli.csv`, `test_kilitli.json` okunmadı. 245 koşumun hiçbirinin `metrics.json`'unda `test_*` anahtarı yok.

**Tekrar üretim:** `env/.venv/Scripts/python.exe scripts/tahlil_tur1.py` → `sonuclar/analiz_cache/tahlil_tur1_cikti.txt`
(+ `tahlil_tur1.json`). Bu dosyadaki her sayı o çıktıdan alındı. Puan = doğruluk × 100. Yalnız rc=0 + `metrics.json`'lu
koşumlar sayıldı. Her kol × veri için tam 10 geçerli seed var; seed başına tek geçerli koşum bulundu, çift sayım yok.
`onucus_*`/`duman_*` satırları (n=1–2) dışarıda bırakıldı.

---

## 1. Leaderboard özeti (val_accuracy, n=10 seed)

| Veri | baseline (s0–9) | K0 rastgele_taze (s10–19) | R20 | temiz10 (H01) | vekil8 (H02) | kmeans (H03) |
|---|---|---|---|---|---|---|
| SST-2 | 0.8825 ± 0.0161 (min 0.853) | 0.8891 ± 0.0158 (0.851) | 0.8858 ± 0.0159 | 0.8875 ± 0.0118 (0.867) | 0.8875 ± 0.0129 (0.859) | 0.8876 ± 0.0145 (0.860) |
| CR | 0.8831 ± 0.0401 (0.778) | 0.8970 ± 0.0182 (0.867) | 0.8901 ± 0.0312 | 0.8932 ± 0.0182 (0.858) | **0.9065** ± 0.0161 (0.876) | **0.9095** ± 0.0097 (0.896) |
| TREC-6 | 0.7866 ± 0.0189 (0.759) | 0.7810 ± 0.0426 (0.707) | 0.7838 ± 0.0322 | 0.7886 ± 0.0296 (0.730) | 0.7925 ± 0.0209 (0.759) | **0.8112** ± 0.0161 (0.791) |
| AG News | 0.8362 ± 0.0157 (0.803) | 0.8217 ± 0.0303 (0.755) | 0.8290 ± 0.0246 | 0.8455 ± 0.0131 (0.817) | 0.8445 ± 0.0196 (0.803) | **0.8580** ± 0.0117 (0.837) |

R20 = baseline s0–9 ∪ K0 s10–19 (n=20), yani rastgele seçimin kalibre edilmiş tabanı. **K0 − baseline Δ̄ (4 veri) = +0.01 puan.**
Veri başına K0−baseline farkları SST-2 +0.66, CR +1.39, TREC −0.56, AG −1.45 puan ve hiçbiri anlamlı değil (Welch p 0.20–0.71).
Buradan iki sonuç çıkıyor. Baseline seed kümesi bütün olarak "şanssız" değil. Yalnız CR'de tek bir uç küme (s8 = 0.778) var ve bu küme baseline'ı aşağı çekiyor.

## 2. İstatistikler — eşleşik (baseline, aynı seed) ve kontrol kolu (K0, Welch)

Holm: kart içi (4 veri; kartların ön-kayıtlı tanımı) ve 3 kol × 4 veri = 12 karşılaştırma ailesi. "K/E/K" = eşleşik seed çiftlerinde kazanılan/eşit/kaybedilen.

| Kol | Veri | Δ vs base | eşli t p (Holm4 / Holm12) | Wilcoxon p (Holm4) | K/E/K | Δ vs K0 | Welch p (Holm12) | Δ vs R20 |
|---|---|---|---|---|---|---|---|---|
| temiz10 | SST-2 | +0.50 | 0.346 (1 / 1) | 0.297 (0.89) | 5/2/3 | −0.16 | 0.800 (1) | +0.17 |
| temiz10 | CR | +1.01 | 0.449 (1 / 1) | 0.563 (1) | 4/4/2 | −0.38 | 0.643 (1) | +0.31 |
| temiz10 | TREC | +0.21 | 0.725 (1 / 1) | 0.516 (1) | 6/1/3 | +0.76 | 0.647 (1) | +0.49 |
| temiz10 | AG | +0.93 | 0.054 (0.217 / 0.542) | 0.070 (0.28) | 7/1/2 | +2.38 | 0.041 (0.451) | +1.65 |
| **temiz10** | **Δ̄** | **+0.66** | toplu 40-çift z-Wilcoxon **p=0.032** | | 22/40 kazanç (4 eşit seed hariç) | +0.65 | | +0.66 |
| vekil8 | SST-2 | +0.50 | 0.460 (1 / 1) | 0.606 (1) | 6/0/4 | −0.16 | 0.807 (1) | +0.17 |
| vekil8 | CR | +2.34 | 0.097 (0.386 / 0.772) | 0.094 (0.38) | 7/1/2 | +0.95 | 0.234 (1) | +1.64 |
| vekil8 | TREC | +0.60 | 0.496 (1 / 1) | 0.301 (0.90) | 7/1/2 | +1.16 | 0.454 (1) | +0.88 |
| vekil8 | AG | +0.83 | 0.393 (1 / 1) | 0.557 (1) | 5/0/5 | +2.28 | 0.063 (0.585) | +1.55 |
| **vekil8** | **Δ̄** | **+1.07** | toplu z-Wilcoxon **p=0.060** | | 25/40 | +1.06 | | +1.06 |
| kmeans | SST-2 | +0.52 | 0.403 (0.403 / 1) | 0.570 (0.57) | 5/1/4 | −0.15 | 0.829 (1) | +0.18 |
| kmeans | CR | +2.63 | 0.065 (0.130 / 0.584) | **0.0098 (0.039)** | 9/0/1 | +1.24 | 0.078 (0.625) | +1.94 |
| kmeans | TREC | +2.46 | **0.0087 (0.026** / 0.095) | **0.0098 (0.039)** | 9/0/1 | +3.02 | 0.059 (0.585) | +2.74 |
| kmeans | AG | +2.18 | **0.0042 (0.017** / 0.050) | **0.012 (0.039)** | 8/0/2 | +3.63 | **0.0043** (0.051) | +2.90 |
| **kmeans** | **Δ̄** | **+1.95** | toplu z-Wilcoxon **p<0.0001** | | 31/40 | +1.94 | | +1.94 |

**Varyans / kuyruk.** Std oranı varyant std / referans std olarak verildi. Baseline için seed-eşli, K0 için bağımsız bootstrap %95 GA kullanıldı (10k). BF = Brown–Forsythe. B-yolu p'leri R20'nin C(20,10)=184 756 alt kümesine göre hesaplandı.

| Kol | Veri | r vs base [GA] | r vs K0 [GA] | r vs R20 | min farkı vs base / vs K0 (puan) | p_std / p_min (R20) |
|---|---|---|---|---|---|---|
| temiz10 | CR | 0.45 [0.22, 2.08] | 1.00 [0.54, 2.32] | 0.58 | +7.99 / −0.89 | 0.332 / 0.500 |
| temiz10 | AG | 0.83 [0.35, 1.69] | 0.43 [0.18, 1.00] | 0.53 | +1.40 / +6.20 | 0.022 / 0.016 |
| temiz10 | SST-2 / TREC | 0.73 / 1.56 | 0.74 / 0.70 | 0.74 / 0.92 | +1.38 / −2.99 (base) | 0.12/0.11 · 0.33/0.50 |
| vekil8 | CR | 0.40 [0.22, 1.68] | 0.88 [0.43, 2.08] | 0.52 | +9.76 / +0.89 | 0.181 / 0.043 |
| vekil8 | TREC | 1.11 [0.52, 2.03] | 0.49 [0.21, 1.01] | 0.65 | 0.00 / +5.22 | 0.078 / 0.105 |
| vekil8 | SST-2 / AG | 0.81 / 1.25 | 0.82 / 0.65 | 0.81 / 0.80 | +0.57 / 0.00 (base) | 0.18/0.24 · 0.38/0.24 |
| kmeans | CR | **0.24** [0.08, 0.98] | 0.53 [0.19, 1.22] | 0.31 | +11.83 / +2.96 | **0.011 / 0.002** |
| kmeans | TREC | 0.85 [0.38, 1.72] | 0.38 [0.18, 0.74] (BF p=0.041) | 0.50 | +3.17 / +8.40 | **0.004 / <0.001** |
| kmeans | AG | 0.74 [0.38, 1.77] | 0.39 [0.20, 0.83] | 0.47 | +3.40 / +8.20 | **0.006 / <0.001** |
| kmeans | SST-2 | 0.90 | 0.91 | 0.91 | +0.69 / +0.92 | 0.273 / 0.237 |

**H03 seed bağlılığı:** kmeans'te seed'ler arası ortalama ikili Jaccard SST-2 0.050, CR 0.095, TREC 0.082, AG 0.024 (en büyük 0.231). Hepsi ≤ 0.25, yani yarı-deterministik değil ve std kıyası geçerli. Baseline/K0/vekil8/temiz10 için ≈0–0.014.

**Sınıf kırılımı** (`alt_grup`, 10 seed ort ± std; eşli t baseline'a karşı):

| Veri · sınıf | baseline | K0 | temiz10 | vekil8 | kmeans |
|---|---|---|---|---|---|
| TREC DESC (Z2 zayıflığı) | 0.594 ± 0.117 | 0.642 ± 0.128 | 0.613 ± 0.116 (+1.9, p=0.51) | 0.615 ± 0.121 (+2.1, p=0.74) | **0.679 ± 0.088 (+8.5, p=0.13)** |
| TREC ENTY / HUM | 0.742 / 0.834 | 0.652 / 0.855 | 0.735 / 0.830 | 0.740 / 0.838 | 0.781 / **0.798** (HUM −3.6) |
| TREC macro-F1 | 0.7412 | 0.7356 | 0.7464 | 0.7442 | **0.7643** |
| AG Sci/Tech (Z3 zayıflığı) | 0.696 ± 0.078 | 0.706 ± 0.103 | 0.725 ± 0.042 (+3.0, p=0.19) | 0.763 ± 0.108 (+6.8, p=0.11) | **0.784 ± 0.044 (+8.8, p=0.0085)** |
| AG Business | 0.797 ± 0.057 | 0.756 ± 0.112 | 0.808 ± 0.050 | 0.780 ± 0.074 | 0.808 ± 0.040 |
| CR pos / neg | 0.901±0.078 / 0.851 | 0.911 / 0.873 | 0.905 / 0.872 | 0.933 / 0.861 | 0.909±0.020 / **0.910±0.023** |
| SST-2 neg / pos | 0.875 / 0.889 | 0.878 / 0.900 | 0.873 / 0.901 | 0.865 / 0.909 | **0.906 / 0.870** (neg↔pos kayması) |

Hata analizindeki iki zayıf nokta kmeans ile düzeldi. AG Sci/Tech'te kazanç +8.8 puan, eşli p=0.0085, std yarıya indi. TREC DESC'te kazanç +8.5 puan, std 0.117 → 0.088, ancak p=0.13 ile anlamlılığa ulaşmadı.
Bedel (M7, I-bedel): TREC HUM'da −3.6 puan. SST-2'de doğruluk kazancı yok ama sınıf dengesi neg lehine kayıyor (pos −1.9). AG News'te eğitim süresi 120 → 155 s (+%29). Bunun nedeni, merkeze yakın AG örneklerinin daha uzun olması. VRAM tepe değeri 2157 MB ve sorun yaratmıyor.

---

## 3. İhlal teşhisi (birleşik kapı: 3 İHLAL)

### İhlal (1) — mekanik: `20261004-004936_kmeans_agnews_s2` rc=96
- **Kanıt:** `.done` = `{"rc": 96, "hata": "yetim: süreç öldü, damga yoktu", "metrics_var": false}`; `progress.json` adım 1/80'de
  (`asama: govde`, 00:49:56) donmuş; `metrics.json` yok. Bu, tur1-v2'nin 00:50'deki reaper kesilmesiyle örtüşüyor (orkestrasyon_durumu).
  Yeniden koşum `20261004-094142_kmeans_agnews_s2` (tur1-v3) rc=0, 257.5 s sürdü. `metrics.json` tam: val 0.854, 80/80 adım, `progress.asama=bitti`.
  **Seçim yetimle birebir aynı** (`secim.json.havuz_idx` eşit, deterministik). Tahlilde kmeans_agnews s2 yalnız yeniden koşumdan geliyor (seed başına tek geçerli koşum).
- **Hüküm: ÇÖZÜLMÜŞ ALTYAPI ARTIĞI, sonuç ihlali değil.** Kural birleşik kapıda iki kuyruğun birleşimine uygulandığı için yetim koşum kapıya takıldı.
  Yetim analizden dışlandı ve geçersiz sayılır (günlük arıza tablosuna satır eklendi). Kapı betiğine öneri: birleşik modda aynı (varyant, seed) için sonradan rc=0 koşum varsa yetim "yerine-koşuldu" olarak işaretlensin, İHLAL sayılmasın.

### İhlal (2) `vekil8_cr` ort 0.9065 ve (3) `kmeans_cr` ort 0.9095 > 0.904 ("görülmemiş kadar iyi" tavanı)
Ek tetik: H03 tavanının üçüncü bileşeni olan "std oranı < 0.30" de tetiklendi: `kmeans_cr` baseline'a karşı **0.24**. Kapı betiği bunu denetlemiyor; tahlilci yakaladı.

**(a) Sızıntı — YOK.**
- Kod: `rakip_kos.py` seçim fonksiyonuna yalnız `havuz` (= `pool.parquet`) veriyor (satır 131, 141). `_ortak/gomme.py`, `vekil8/secim.py` ve `kmeans/secim.py`
  yalnız `pool.parquet` okuyor; dosya erişimi `pool.parquet`'e ve `_ortak/cache/gomme_havuz_<veri>.npz`'ye sınırlı. Önbellek anahtarı pool sha256 + model rev.
  Önbellek `ana_idx ∪ ref_idx` ⊂ havuz satırlarından kuruluyor. Hiçbir modül `val.parquet`, `test.parquet` ya da `sonuclar/analiz_cache` okumuyor (grep).
  Vekil skoru R ⊂ havuz (2000 havuz etiketi) üzerinde hesaplanıyor. Val etiketi seçim yoluna hiç girmiyor.
- Veri: her kolun bütün seçilmiş tekil örneklerinde **seçilen ∩ val = 0** (normalize tam eşleşme ve alfanümerik eşleşme). CR'de 92–156 tekil örnek, dört veride hepsi 0.
  TF-IDF char 3–5 en yüksek kosinüs CR'de vekil8 0.597, kmeans 0.587, baseline 0.576, K0 0.896. ≥0.9 yakın-kopya CR'de hiçbir kolda yok.
  **Havuz ∩ val = 0** (CR, tam ve alfanümerik). SST-2 ve TREC'te alfanümerik normalizasyonda havuz∩val = 1 metin var, ama hiçbir kol bu metni seçmemiş.
  TREC'te ≥0.9 TF-IDF yakın-kopyalar (2–4 örnek) baseline dahil bütün kollarda benzer sayıda görülüyor. Bunlar şablon sorular ("What is …"), kola özgü değil.
  Seçilen etiketler 160/160 koşumda `pool.parquet` ile birebir aynı.
- Metrik: `val_accuracy` hesabı baseline'la aynı köprüden geliyor (K3.5'te `preds_val` ile 40/40 yeniden hesaplanmıştı). n_val=338.

**(b) Kontrol kolu tavana zaten yakın; baseline tek kötü seed yüzünden düşük — DOĞRULANDI.**
Baseline CR'de s8 hariç ortalama 0.8948, K0 0.8970, R20 0.8901 (s8 hariç 0.8960). K0'da 10 seed'in 3'ü, baseline'da 3'ü
0.904'ü tek başına aşıyor. Rastgele seçimin 10'luk ortalaması (R20'nin C(20,10) alt kümelerinde) %0.69 olasılıkla ≥0.904, en yüksek alt-küme ortalaması 0.9077.
Yani tavan, rastgele seçimin val'deki dağılımının yalnız ≈1.4 puan üstünde. Baseline'a karşı Δ (+2.34 / +2.63) şişkin; bunun ≈1.1 puanı ortalamaya dönüş (s8).
K0'a karşı Δ +0.95 (p=0.23) ve +1.24 (p=0.078), R20'ye karşı +1.64 ve +1.94. kmeans'in std-oranı tetiği (0.24) de aynı uç noktanın ürünü:
K0'a karşı 0.53, R20'ye karşı 0.31. Kartın kendisi bunu öngörmüştü ("baseline min'i uç çekiliş → kıyas ortalamaya dönüşle şişer").

**(c) Protokol farkı — tavan val için gevşek değil, sıkı bir test-tavanı.** 0.904, SetFit **N=64 test** ortalaması (Tunstall 2022 T2). Bizim ölçümümüz **N=8 val** (338 örnek).
Tek val kümesinin örnekleme SE'si ≈1.70 puan ve bu hata bütün koşumlarda ortak olduğu için ortalamayla küçülmez. Aşımlar +0.25 puan (0.15 SE) ve +0.55 puan (0.32 SE),
yani val'in test'ten bu kadar kolay olması tek başına aşımı açıklar. Replikasyon kapısı da val≠test için yarı-genişliği 1.5× almıştı.
Bizim N=8 val ortalamamız (R20 0.890) literatürün N=8 test değerinin (0.885±0.019) +0.5 puan üstünde.
**Eşik gevşetilmez** (çıpa ilkesi). Daha iyi bir kaynak bulunmadıkça 0.904 yerinde kalır. Sonuç olarak "8 örnekle 64'ü geçtik" iddiası val'den kurulamaz; iddia K5'te test'te tek seferde sınanır.

**Hüküm (2) ve (3): ön-kayıtlı kural tetiği GERÇEK. Arıza alarmı olarak YANLIŞ ALARM.** Sızıntı, split veya metrik arızası kanıtı yok.
Aşım, (i) val/test protokol farkıyla (+0.15–0.32 val-SE) ve (ii) kontrol kolunun da tavana 0.7 puan yakın olmasıyla açıklanıyor.
M6 gereği ilgili kartlara **TUT verilmez, İNCELE** açılır (aşağıda kapanış ölçümleri). Arıza teşhisi bu raporla kapandı; açık kalan iş etkinin gerçekliğini doğrulamak.

---

## 4. S / D / I tahlili

- **S (uygulama doğru mu?) — YEŞİL.**
  - Seed bağlı: bütün kollarda farklı seed farklı sonuç veriyor. kmeans Jaccard ≤0.095.
  - Determinizm/plasebo (H01 1b): seçimi değişmeyen 4 seed'te (SST-2 s7, s9; CR s2, s3) temiz10 sonucu ebeveynle **birebir aynı**. Fark Δval = 0, Δmacro-F1 = 0 ve 338/872 val tahmininde 0 fark. Ebeveyn kümesi 40/40 seed'de baseline `havuz_idx` ile aynı. Yani boru hattı yalnız seçimi değiştiriyor.
  - Test anahtarı yok. Yetim koşum dışlandı.
  - vekil8 adaylarının ebeveynle kesişimi SST-2/CR'de ≤1, AG'de 0, TREC'te ≤3 (küçük ABBR sınıfı, 76 örnek). Döngüsellik önlemi tutuyor.
- **D (davranış makul mü?)**
  - D-temel çizgi: replikasyon CR ve AG YEŞİL.
  - D-etki: üç kolun hepsi baseline'a göre pozitif. Büyüklükler §5 literatür aralıklarıyla uyumlu: k-means +0.5…+2 (Chang 2021 +0.9…+1.7, PATRON T4 AG +1.8). kmeans TREC/AG +2.2…+2.5 aralığın üst kenarında ama kartın +4 tavanının altında.
  - D-ara katman: kmeans'te iddia edilen mekanizma (sınıf merkezini hizalama, alt-mod kapsama) ara katmanda da görünüyor. Kazanç tam olarak hata analizinin işaret ettiği sınıflarda yoğunlaşıyor: AG Sci/Tech +8.8, TREC DESC +8.5. CR'de pos/neg dengesi geri geliyor (0.910/0.909; baseline 0.851/0.901).
  - H02'de ara katman **desteklenmiyor**: seçilen vekil skoru ile val doğruluğu arasındaki veri içi Spearman ρ SST-2 +0.19, CR −0.12, TREC −0.12, AG +0.43 ve hiçbiri anlamlı değil. Kazanç var ama vekil sıralaması bu kazancı açıklamıyor.
  - SST-2'de üç kolun hepsi K0'ın −0.15/−0.16 puan altında. Bu, doygun bölgedeki seed gürültüsü: **ayrım yok**.
- **I (iddia dürüst mü?)**
  - I-temel çizgi patolojisi: baseline CR'deki s8 uç kümesi (z=−2.62), baseline'a karşı Δ'yı ve std oranını şişiriyor. Bu yüzden ana karşılaştırma tabanı **R20/K0** olarak raporlanmalı. Δ vs R20 bu turda Δ vs baseline ile Δ̄ düzeyinde aynı çıktı (+0.66 / +1.06 / +1.94), ama veri başına CR'de 0.7 puan küçülüyor.
  - I-aşırı etki: CR tavanı, §3'te ele alındı.
  - I-bedel: kmeans'te TREC HUM −3.6, SST-2'de sınıf kayması, AG eğitim süresi +%29. Makale bunları gizlemez.
  - Çoklu karşılaştırma: 12'li Holm altında yalnız kmeans AG eşli test sınırda (p_Holm12=0.050; Welch K0 p_Holm12=0.051). Kart içi Holm4 ile kmeans TREC/AG eşli t ve CR/TREC/AG Wilcoxon <0.05. "Anlamlı" kelimesi yalnız bu satırlar için kullanılabilir (D2).

---

## 5. Kart kararları (ön-kayıtlı kurallar birebir)

### H01 `temiz10` — **TUT (A yolu, zayıf; doğrulama koşullu)**
- (0) n=10 ✓ · (1) tavan tetiklenmedi: en büyük Δ_v +1.01 < +3; CR 0.8932 < 0.904; AG 0.8455 < 0.880; en küçük std oranı 0.45 ≥ 0.30 ✓.
- (1b) değişmeyen seed'lerde ebeveynle birebir aynı ✓.
- **(2) A yolu: Δ̄ = +0.66 ≥ +0.5 ✓ VE tüm Δ_v > −1.0 ✓** (SST-2 +0.50, CR +1.01, TREC +0.21, AG +0.93) → kural gereği TUT.
- Kırmızı bayrak yok. Ön-kayıtlı toplu test 40-çift z-Wilcoxon **p=0.032**, yön 4/4 veride pozitif.
- Zayıf yanlar (açıkça yazılır):
  - Veri başına hiçbir test anlamlı değil (en iyisi AG p=0.054, Holm4 0.22).
  - K0'a karşı SST-2 −0.16, CR −0.38. Yani CR kazancı büyük ölçüde s8'in düzelmesinden geliyor: 0.778 → 0.858, m_v +8.0.
  - Δ̄ kartın beklenti üst ucunda (0…+0.6). AG +0.93 beklentiyi (0…+0.5) aşıyor.
- Kuyruk: CR std 0.040 → 0.018 (oran 0.45, beklenti 0.50–0.75'ten biraz iyi), CR min 0.858 ≥ 0.84 ✓. B yolu temizrast10 olmadan geçersiz ve gerekmiyor.
- **Koşul:** ablasyon (a) `temizrast10` (kartta A yolunda "önerilir") ve taze-seed doğrulaması K5 öncesi zorunlu kabul edilsin.
  Bu iki koşum kuyruk düzelmesinin "belirli örnekler"den mi yoksa küme pertürbasyonundan mı geldiğini ayırır.

### H02 `vekil8` — **İNCELE** (kural 1: CR ort 0.9065 ≥ 0.904)
- Teşhis tamamlandı: sızıntı/metrik arızası yok (§3). Kural yine de TUT'u yasaklıyor.
- Tavan dışında A yolu harfiyen sağlanıyor: Δ̄ +1.06, tüm Δ_v ≥ +0.50.
- Kanıt zayıf:
  - Veri başına eşli p'lerin hepsi > 0.09; K0'a karşı Welch p'lerin hepsi > 0.06 (Holm12 ≥ 0.58).
  - Toplu z-Wilcoxon p=0.060.
  - B yolu hiçbir veride tam değil: CR'de p_min 0.043 ama p_std 0.18; TREC'te p_std 0.078 ama p_min 0.105.
  - **Mekanizma desteklenmiyor:** vekil skoru ↔ val ρ ≈ 0. Kartın tanı kuralına göre CR ve TREC'te ρ ≤ 0, yani "vekil örneklem-dışı genellemiyor" bulgusu yazılır.
- **Kapanış ölçümü:**
  - (i) anti-vekil `vekil8min` (argmin; nedensellik testi, Δ<0 beklenir).
  - (ii) taze seed 10–19 vekil8 ↔ K0 10–19.
  - Anti-vekil vekil8'den ≥1 puan kötü değilse **ÖLDÜR** önerilir: kazanç "en iyi-8 seçimi"nden değil şanstan gelmiş sayılır.
  - Bütçe darsa H02 tur 2'de en düşük önceliktir.

### H03 `kmeans` — **İNCELE (TUT adayı)** (kural 1 iki tetikle: CR ort 0.9095 ≥ 0.904 ve CR std oranı 0.24 < 0.30)
- Kartın sırası uygulandı: önce Jaccard (≤0.095, yarı-deterministik DEĞİL), sonra sızıntı (YOK). Std-oranı tetiği baseline s8 uç çekilişinden geliyor: K0'a karşı 0.53, R20'ye karşı 0.31.
- Tavan dışında hem A hem B yolu sağlanıyor:
  - A yolu: Δ̄ +1.95, tüm Δ_v ≥ +0.52.
  - B yolu: CR, TREC ve AG'de p_std ≤ 0.011 ve p_min ≤ 0.002; Jaccard ≤ 0.25.
- İstatistik bu turun en güçlüsü: kart içi Holm4 eşli t TREC 0.026, AG 0.017; Wilcoxon CR/TREC/AG 0.039; toplu p<0.0001; 31/40 seed çifti kazanç.
- Mekanizma ara katmanda görünüyor (AG Sci/Tech, TREC DESC, CR sınıf dengesi).
- K0'a karşı veri başına Welch Holm12'de sınırda: AG 0.051, diğerleri > 0.58. Bu yüzden "rastgeleden anlamlı iyi" iddiası henüz yalnız eşleşik testte geçerli.
- Ödünleşimler: TREC HUM −3.6, SST-2 sınıf kayması, AG eğitim +%29.
- **Kapanış ölçümü:**
  - (i) **taze-seed doğrulaması** kmeans s10–19, K0 s10–19 ile eğitim-seed eşli. Δ vs K0 > 0 ve CR'de sızıntısız tekrar beklenir.
  - (ii) ablasyon (a) `kmeansrast`: küme-içi rastgele üye. Tipiklik mi kapsama mı?
  - (iii) H03'ün kartında yazılı olmayan ama M6'nın istediği ek denetim: CR'de seçilen kmeans örneklerinin val'e yakınlık dağılımı rastgele seçimle aynı mı? Bu ölçüldü: TF-IDF max 0.587 vs baseline 0.576 → aynı.
  - (i) geçerse ve CR ortalaması yeniden ≥0.904 çıkarsa M6 hâlâ TUT'u engeller. Bu durumda karar kullanıcıya gider: kural gevşetilmez; iddia "val'de N=64 test düzeyi" olarak değil "R20'ye göre +Δ" olarak ifade edilir ve K5 testi belirler.

**Kırmızı bayrak sayısı: 4.** Bunlar: mekanik yetim (çözüldü), vekil8_cr tavan, kmeans_cr tavan, kmeans_cr std-oranı < 0.30 (kapı betiği atlamış). Arıza kanıtı: 0.

---

## 6. Tur 2 önerileri (hipotez-tasarimcisi'ne girdi)

Öncelik sırası, gerekçeyle. Hata kütlesi hâlâ TREC DESC (kmeans'le bile 0.679), TREC ENTY ve AG Sci/Tech'te. CR'de seed kuyruğu bütün kollarda kapandı (min ≥0.858).

| Sıra | Öneri | Amaç | Maliyet (GPU-dk, tahmin) |
|---|---|---|---|
| 1 | **H03 taze-seed doğrulaması** `kmeans_<v>` s10–19 (K0 s10–19 hazır; ebeveyn = `rastgele_taze_<v>`) | İNCELE kapanışı. Δ vs K0 eğitim-seed eşli. Baseline şansından bağımsız ikinci 10'lu örneklem | ≈ 80 (AG daha uzun) |
| 2 | **H03 ablasyon (a) `kmeansrast`** s0–9 (yeni kart H03a) | Merkeze-yakınlık (tipiklik) mi, küme kapsaması mı? Makalenin mekanizma satırı | ≈ 75 |
| 3 | **H01 ablasyon (a) `temizrast10`** s0–9; en azından CR+AG (kartta yazılı) | TUT'un doğrulaması: kuyruk düzelmesi işaretli örneklerden mi geliyor? | ≈ 45 (CR+AG) / 68 (4 veri) |
| 4 | **Birleşim kartı** `kmeans→temiz10` | Yalnız H03 TUT'a dönerse (M2: iki bileşen ayrı TUT). Bu turda açılmaz, kart taslağı hazırlanabilir | ≈ 75 |
| 5 | **H02 anti-vekil `vekil8min`** | Nedensellik; olumsuzsa H02 ÖLDÜR | ≈ 70 |
| 6 | SIRALAMA aday 7, **Z3/Z2 hibrit** (k merkez + sınır üyesi) | kmeans'in TREC HUM bedeli ve DESC/ENTY sınırı için. Yeni kart | ≈ 75 |
| — | A8 öncel/eşik düzeltmesi | CR s8 kaybının eşik payı. Seçim kolları kuyruğu zaten kapattığı için önceliği düştü | — |

Önerilen tur 2 paketi: 1 + 2 + 3 (≈ 3.3 GPU-saat). Kalan bütçede 5 ve 6 için yer var.

## 7. Bütçe ve durma kuralı

| Kalem | GPU-saat (duvar saati, `.done sure_sn` toplamı) |
|---|---|
| Toplam bütçe | 20.0 (8 tur) |
| K3 (k3-baseline v1+v2+v3) | 1.66 |
| Dumanlar (kuyruksuz, K3+tur1) | 0.22 |
| **Tur 1** (tur1 ön-uçuş 0.45 + tur1-v2 2.46 + tur1-v3 1.96; yetim koşum ≈0.02 dahil değil; gömme önbelleği ≈0.13) | **≈ 5.0** |
| **Kullanılan toplam** | **≈ 6.9** |
| **Kalan** | **≈ 13.1 GPU-saat · 7 tur** |

Tur 1 planı 5.9 saatti, gerçekleşen ≈5.0 saat. Not: süreler test-kilitli tahmin yazımı dahil koşum duvar süresidir. Saf GPU eğitimi bunun ≈%55'i.
**Durma kuralı** (ardışık 2 turda Δ̄ < 0.5 puan): tur 1'in en iyi Δ̄ değeri TUT alan H01'de +0.66, İNCELE'deki H03'te +1.95. İkisi de ≥ 0.5, sayaç **0/2**. K5'e geçilmez.
Bütçe görüşü: kalan bütçenin en verimli kullanımı H03'ün doğrulama ve mekanizma koşumları. Yeni strateji ailesi (AL/belirsizlik, katalog #3) haritanın zorunlu satırı ve tur 3'te açılmalı.
