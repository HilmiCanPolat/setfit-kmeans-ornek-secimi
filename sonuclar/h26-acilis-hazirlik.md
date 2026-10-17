# H26 açılış-5 hazırlığı (deney-yürütücü, 2026-10-16 ~06:10)

Kart `hipotezler/H26.md` sha256 `2c9d98f4…f9d3` (değiştirilmedi). Hiçbir koşum başlatılmadı. GPU kullanılmadı. h26-k kuyruğuna dokunulmadı (yazım sırasında 4/62).
Hiçbir test dosyası açılmadı ya da hash'lenmedi: `test_kilitli.json`, `preds_test_kilitli.csv`, `test.parquet`. Kuru sınamalarda bu dosyaların yalnız var olup olmadığına bakıldı.

## 1. Dosyalar
| dosya | ne | sha256 |
|---|---|---|
| `scripts/kuyruk_h26_yaz.py` | geriye uyumlu `--teyit` kipi eklendi. Argümansız davranış aynı (var olan dosyanın üzerine yazmaz, rc 1). Önceki sha `341ba5b4…` | `817a4664e9261ebcc1025c9bfd38854f070072b01b6b0b3516ec7dce130c3e9d` |
| `kuyruk/h26-teyit.jsonl` | 2 satır, aşama 3: `baseline_enron-test` s10 ve `kmeans_amzcf-test` s10. Komut ve kural asıl h26-r/h26-k satırlarıyla birebir, yalnız `--out` farklı (betik geri okuyarak doğruladı). **BAŞLATILMADI** | `843b8e5361911155a10f233fb67a5e9e5923224c9b547929964c2179dbefb0d2` |
| `kuyruk/h26-teyit.beklenti.json` | sonlu, min_kosum 2, asıl `_tek_kosum` mekanik aralığı, ORTAK3, `_teyit` ve `_teyit_kuyruk` eşlemesi, `_tek_kosum`/`_alan` | `73694537d87c83ea525e174d29c7eda73de6573e70a59efa4a8d5d2830aea76b` |
| `scripts/v2_test_ac_h26.py` | açılış-5 betiği. Alt komutlar `hash-teyit [--kuru]` ve `ac [--kuru] --onay --imdb {aile,betimsel} [--sari-kabul] [--disla v:neden] [--teyitsiz]`. Kilit `.test_kilidi_acildi_v2_a5` (O_EXCL). Sabit sha'lar: kart, `v2_test_ac.py` `7a99…`, a1 json `f67e…`, v1 json `670b…`, manifest v3 `93da…`. Kilit kaydına önceki kilitlerin sha'ları da yazılır. **ÇALIŞTIRILMADI** (yalnız `--kuru`) | `87fc87c5a4d9fac77e392f0b4fe8e5fca53d59d9d735bb087bcd1695b617192c` |
| `scripts/tahlil_h26.py` | karar kuralının VAL üzerindeki hesabı. Analiz yolu açılış betiğiyle aynıdır (modül olarak içe aktarır, sha'sını çıktıya yazar). İki imdb kipini birlikte raporlar. Çıktı `sonuclar/h26-tahlil.{md,json}` | `ff10a6480d5f515c9b33069333a127fd2d8fa4d1c9f800824082fc5fe9d04940` |
| `scripts/denetim_h26_kosum.py` | koşum sonrası `_tek_kosum`/`_alan`/`_teyit` kapısı (`denetim_h21.py` emsali; `kapi_birlesik` gibi `--ek-kuyruk` ve `--yetim-disla` destekler). ∩test sınaması manifestten yapılır, test açılmaz | `28340ae029db3d58ff01a3f1f15159725b43c37bdfef62f3579007d05057e290` |

## 2. Kuru sınamalar (06:00–06:10)
- `v2_test_ac_h26.py ac --kuru`: sahte analiz yolu **12/12 dalda doğru**. Sınanan dallar GENELLENİR, KISMEN, DENK, BELİRSİZ, TERS ve İNCELE; her biri imdb için {betimsel k = 2, aile k = 3} kiplerinde koşuldu. Sha kayıtları beşi de "=". Eşleme sorunu 62 (kmeans kolu henüz yok), bu yüzden **KURU SINAMA: GEÇMEDİ (beklenen)**. `ac` reddetme yolları da sınandı: `--imdb` yok → red; `--onay` ile birlikte eksik koşum → red. Kilit yazılmadı.
- `hash-teyit --kuru` → GEÇMEDİ (beklenen): teyit koşumu 0; asıl kmeans_amzcf s10 henüz yok.
- `tahlil_h26.py` → rc 3, "TAHLİL YAPILMADI — kmeans_enron 18/20, kmeans_amzcf 20/20, kmeans_imdb 20/20 eksik" (istenen düzgün hata). `--sahte {GENELLENİR, DENK, TERS}` → beklenen kararlar çıktı (yalnız scratchpad'e yazıldı).
- `denetim_h26_kosum.py --kuyruk h26-r --asama 3` → **GEÇTİ (SARI notlu), rc 1**: 799 OK. Tek not `baseline_amzcf/s16` val_macro_f1 0.367 < 0.45 (sabit tahmin bekçisi; kart: "teşhis; ölçüm geçerli"). Aşama 1 → GEÇTİ. (g) teyit yolu kendisiyle eşlenmiş sahte beklentiyle sınandı → BİREBİR.

## 3. Şefin çalıştıracağı komutlar (sırasıyla; WS kökü, Git Bash)
Ortam `h26-uygulama.md` §4'teki gibi (`PY`, `SK`, `PYTHONIOENCODING=utf-8 NO_COLOR=1 HF_HUB_OFFLINE=1 HF_HOME`). Denetim ve tahlil adımları CPU'da: `CUDA_VISIBLE_DEVICES=`.
1. **h26-k kapısı** (h26-k 62/62 BİTTİ olduktan sonra):
   `$PY $SK/beklenti_kontrol.py --kok . --kuyruk h26-k --asama 3` ve `$PY scripts/denetim_h26_kosum.py --kuyruk h26-k --asama 3`. Sonuç 0 ya da 1 (SARI notlu) ise devam edilir; 2 (İHLAL) ise durulur. h26-r aşama-3 denetimi zaten koşuldu: `sonuclar/tek-kosum-h26-r-asama3.md`. Yetim koşum yeniden koşulduysa `--ek-kuyruk h26-k-v2 --yetim-disla` (ayrıca §4-e'ye bakın).
2. **h26-teyit** (≈ 6 dk GPU; h26-k bittikten sonra, aynı GPU'da sırayla):
   `$PY $SK/kuyruk.py --kok . kos h26-teyit --paralel 1` (bg) + `izle h26-teyit`. Ardından `$PY $SK/beklenti_kontrol.py --kok . --kuyruk h26-teyit --asama 3`, `$PY scripts/denetim_h26_kosum.py --kuyruk h26-teyit --asama 3` ve `$PY scripts/v2_test_ac_h26.py hash-teyit` (gerçek kip). Gerçek kip `sonuclar/v2-a5-hash-teyit.{json,md}` yazar; preds_test için yalnız bayt SHA-256 alır, içeriği okumaz.
3. **tahlil (val):** `$PY scripts/tahlil_h26.py` → `sonuclar/h26-tahlil.{md,json}`. Bu bir H26 kararı değildir; val ↔ test tutarlılığı için hesaplanır.
4. `$PY scripts/v2_test_ac_h26.py ac --kuru` → "KURU SINAMA: GEÇTİ" görülmeli. Ardından betiğin sha256'sı (`87fc87c5…`; değişirse yeni değer) günlüğe yazılır.
5. **[KULLANICI ONAYI: açılış-5 + `--imdb` kipi]**
6. **Açılış-5 (tek sefer):** `$PY scripts/v2_test_ac_h26.py ac --onay "<tarih/kanal>" --imdb {aile|betimsel}` → `sonuclar/test-sonuclari-v2-a5.{md,json}` ve kilit `.test_kilidi_acildi_v2_a5`.

## 4. Şef kararı gerekenler
- **(a) imdb aile mi, betimsel mi?** Kartın S-D satırı "k = 3 → Holm3, sayım 2/2" der (imdb kapısız SARI-eşdeğeri, kullanıcı onayıyla ailede). Şef talimatı ve `h26-uygulama.md` ise "imdb betimsel" der (k = 2). Bu ikisi çelişiyor. Betik varsayılan kip içermez; `--imdb` açılıştan önce kararlaştırılıp kilide yazılır. Tahlil iki kipi de raporlar.
- **(b) imdb anlamlılık marjı.** Kart imdb için marj tanımlamıyor. Betikte 0.5 acc puanı kullanıldı (enron'un marjı) ve [TÜRETİLMİŞ] diye işaretlendi. Yalnız `--imdb aile` seçilirse etkili olur.
- **(c) baseline_amzcf/s16 val makro-F1 0.367.** Sabit tahmin bekçisine takıldı. Kart bu durumda teşhis ister ve ölçümü geçerli sayar. Teşhis notu (tahmin önseli) şefçe yazılmalı. Koşum aileden çıkarılmaz.
- **(d) Teyit beklentisinde bit-bit `aralik` satırı yok.** Asıl kmeans_amzcf s10 henüz koşulmadığı için konamadı. Bağlayıcı eşitlik `hash-teyit` ve `denetim_h26_kosum.py` (g) adımlarında sınanır. İstenirse h26-k bittikten sonra, teyit koşulmadan önce eklenebilir.
- **(e) Yeniden koşum kuyruğu açılırsa** (örn. h26-k-v2), açılış betiğinin `KUYRUK` sabiti açılıştan önce güncellenmeli ve yeni sha günlüğe yazılmalı.
- **(f) Yorum seçimleri (kart muğlak):** "felaket seed" eşiği için σ olarak baseline örneklem std'si kullanıldı. (b) ve (c) eşikleri yalnız enron/amzcf'ye uygulandı; imdb için yalnız (d) std oranı uygulandı. İNCELE (a/b) bayrağı karara "[İNCELE …]" eki olarak düşülür; KIRMIZI bayrağı kararı askıya alır.

## Şef kararları (2026-10-16 ~06:30; hiçbir h26-k val değeri görülmeden)
1. **imdb ailede (`--imdb aile`).** Kartın S-D satırı: "S-A + imdb × 2 kol × s0–19 (çıpasız → kapısız …) · k = 3 → Holm3, sayım 2/2". "Kapısız" yalnız Aşama V replikasyon kapısını kaldırır; aile üyeliği kartta S-D ile tanımlı. Kullanıcı S-D'yi seçti (2026-10-15). Önceki günlük/raporlardaki "kapısız" ifadeleri replikasyon kapısını anlatır.
2. **imdb anlamlılık marjı = +0.5 acc puanı [TÜRETİLMİŞ].** Kart tanımlamıyor. imdb birincil metriği doğruluk ve dengeli ikili; aynı metrikli enron'un marjı aynen alınır. Açılıştan ve h26-k sonuçlarından önce sabitlenir, makalede türetilmiş diye beyan edilir.
3. **amzcf baseline s16 teşhis notu (kartın "teşhis; ölçüm geçerli" kuralı):** val makro-F1 0.367 < bekçi 0.45. Karışıklık (val, 499): gerçek 0 → 143 doğru / 303 pozitif tahmin; gerçek 1 → 51/53 doğru. Neden: 8/8 dengeli eğitim seçiminin azınlık sınıfını aşırı tahmin ettirmesi (kartın karşı-kanıt (a) mekanizması); boru hattı arızası değil. Koşum ailede kalır.
4. Teyit beklentisinde bit-bit aralık yok — eşitlik hash-teyit + denetim adımında sınanır (kabul).
