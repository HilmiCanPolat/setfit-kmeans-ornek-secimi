# H26 veri hazırlığı (veri-hazırlayıcı, 2026-10-16)

Kart: `hipotezler/H26.md` sha256 `2c9d98f463183ccfc88d3b18dc144e792157854c0410c64994850c9e1180f9d3` (betik başta doğrular; kart değiştirilmedi).
Betik: `scripts/veri_hazirla_v3.py` (sha256 `3bb4f6e5…`; kartın uygulama notundaki ad). Kuralları `veri_hazirla_v2.py`'den import eder (norm, katmanlı ayırma, hash), v2 betiği değişmedi.
Komut: `HF_HOME=~\hf17 HF_HUB_OFFLINE=1 env\.venv\Scripts\python.exe scripts\veri_hazirla_v3.py` (ağ yok, GPU yok).
Ayrıntılı manifest: `data/data_manifest_v3.md` (sha256 `02f9acea…`), `data/data_manifest_v3.json` (sha256 `93dafe4c…`). Her sayı betik çıktısıdır.
Kullanıcı kararları (2026-10-15 19:41): bütçe S-D; enron + amzcf karar ailesinde (Aile 7); IMDB yalnız S-D ek verisi, kapısız.

## Kurallar (kartın veri bölümü = v2 kuralları, mekanik)
- Normalize: lowercase, `\s+` → tek boşluk, strip; tam eşleme.
- Train temizliği: boş metin çıkarılır → train içi normalize yinelenenler (ilki kalır) çıkarılır → **tam** test ile çakışan train satırları çıkarılır. Test satırlarına dokunulmaz.
- Val: üç veride de resmî val yok → temiz train'den sınıf-katmanlı, **seed 1234**, n_val = min(1000, ⌊0.1·n_aday⌋) (`sklearn train_test_split(stratify)`); kalan = havuz.
- Test: resmî test; > 5000 ise seed 1234 katmanlı 5000 (yalnız IMDB 25000 → 5000).
- Havuz > 20000 (enron, imdb): `gomme.py` aday evreni kuralı (RandomState(1234), 20k) otomatik uygulanır; havuz küçültülmez, idx sha256 manifestte.
- **Test kilidi:** test yalnız metin kesişimi, satır sayısı ve dosya hash'i için okundu. Test sınıf dağılımı, test uzunluk istatistiği ve train/test etiket karşılaştırması hesaplanmadı. Test etiketleri yalnız IMDB 5000'lik alt örnekleminde katmanlama için kullanıldı (kartın v2 kuralı). Hiçbir değer raporlanmadı.

## Boylar
| veri | ham train | ham test | boş | train içi yinelenen | test ile çakışan (çıkarılan) | aday | havuz | val | test (kull./tam) |
|---|---|---|---|---|---|---|---|---|---|
| enron | 31716 | 2000 | 51 | 3137 | 372 | 28156 | **27156** | **1000** | **2000** / 2000 |
| amzcf | 5000 | 5000 | 0 | 2 | 2 | 4996 | **4497** | **499** | **5000** / 5000 |
| imdb | 25000 | 25000 | 0 | 96 | 123 | 24781 | **23781** | **1000** | **5000** / 25000 |

Ham train∩test (normalize): enron 397 satır / 372 benzersiz metin; amzcf 4 / 2; imdb 123 / 123. Train içi etiket çatışmalı metin: 0 / 0 / 0.
Son denetim (assert): havuz∩test (kullanılan ve tam) = 0, havuz∩val = 0, val∩test = 0, havuz ve val içi yinelenen = 0 (üç veri).
Bilgi (çıkarma yapılmadı): gevşek eşleme ([0-9a-z]) havuz∩test enron **5**, amzcf 0, imdb 0; val∩test 0. Enron message_id train∩test 0. Test içi yinelenen metin (dokunulmadı): enron 19, amzcf 1, imdb (tam test) 199.

## Sınıf dağılımı (yalnız havuz/val)
| veri | etiketler | havuz | val | azınlık payı havuz / val |
|---|---|---|---|---|
| enron | 0 ham, 1 spam | 14083 / 13073 | 519 / 481 | 0.481 / 0.481 |
| amzcf | 0 not-cf, 1 counterfactual | 4023 / 474 | 446 / **53** | 0.105 / 0.106 |
| imdb | 0 neg, 1 pos | 11839 / 11942 | 498 / 502 | 0.498 / 0.498 |

Aday evreni (20k): enron {0: 10318, 1: 9682} idx sha256 `32f5e693…`; imdb {0: 9975, 1: 10025} idx sha256 `3b8e8380…`.
Havuz boyları v1+v2'deki 10 veriden ve birbirinden farklı (`gomme.veri_adi` uzunluk eşlemesi için benzersiz): True.

## Sha'lar (dosya / içerik)
- Revizyonlar: enron `1916f66c89d52221ae33eb57d44498b4f3a5df22`, amzcf `bb7e3bd207c48e2c4046f0c16107beda80c91342`, imdb `e6281661ce1c48d982bc483cf8a173c1bbeb5d31`.
- pool.parquet sha256 (gömme önbellek anahtarı): enron `8760f689…`, amzcf `6bab7e34…`, imdb `925d038b…`. Tam liste, val/test/splits.json ve `icerik_sha256` değerleri manifestte.
- Ham dosya sha256 / git blob sha1 ölçüldü ve manifestte. **Resmî LFS/blob değeriyle eşleştirme yapılamadı.** Önbellekte `blobs/` boş (Windows, symlink yok) ve Hub ağacı çevrimdışı okunamadı.

## Gömme önbelleği
Kurulmadı (GPU yasak; kart sırası `h26-g0` kuyruğu). `gomme.py` kod değişikliği gerektirmez: `kur/yukle(veri)` her ad için çalışır, > 20k kuralı otomatik uygulanır. Kurulum: `python varyantlar/_ortak/gomme.py enron amzcf imdb` ya da `scripts/gomme_kur_v2.py --veri enron,amzcf,imdb`. `rakip_kos.py` içindeki `VERILER` (argparse choices) genişletmesi ayrı kod adımıdır.

## Karttan sapma / notlar
- Sapma yok. Kartın "LFS sha256 eşleşmesi" maddesi çevrimdışı uygulanamadı (yukarıda). Ölçülen hash'ler kayıtlıdır.
- Kartta "train∩test, train∩val, val∩test, etiket çatışması" tablosu isteniyor. "Aynı metin farklı etiket (train↔test)" sütunu test etiketi gerektirdiği için test kilidi gereği hesaplanmadı. Train içi çatışma 0.
- Enron `text` alanı SetFit'in hazır konu + gövde birleşimidir (kartın birincil tercihi). Satırların ≈ %70'i tam olarak `subject + ' ' + message`; geri kalanında konu kısaltılmış/farklı biçimli. Ham metin değiştirilmedi.
- amzcf val 499 (53 karşı-olgusal) kartın beklentisiyle uyumlu (≈ 500 / ≈ 50). Val MCC gürültülü olacak (kart risk b).
- Enron'da gevşek eşlemeyle 5 havuz satırı testle yalnız noktalama/boşluk farkıyla eşleşiyor. v2 kuralı gereği çıkarılmadı (yalnız bilgi). Kart risk (a) ile ilgili.
- IMDB metinlerinde `<br />` etiketleri ham bırakıldı.
- Lisans: kullanıcı kararı (enron/imdb yalnız araştırma amaçlı, pakete konmaz; amzcf CC BY-SA 4.0). Kart lisansı çevrimdışı yeniden teyit edilmedi.

## Şef ekleri (2026-10-16 ~01:30)
- **Ham hash doğrulaması (çevrimiçi, salt okuma `HfApi.dataset_info(files_metadata=True)` @ sabit revizyonlar):** 6/6 ham dosyanın sha256'sı Hub resmî LFS sha256'sıyla BİREBİR; boyutlar BİREBİR. (git blob sha1 farkı beklenen: LFS dosyasında Hub blob_id işaretçi dosyasınındır.) Lisans alanı: enron/amzcf kart meta verisinde yok, imdb 'other' — kullanıcı kararı (Enron/IMDB yalnız araştırma, amzcf CC BY-SA 4.0) geçerli.
- **Enron 5 gevşek (noktalama/boşluk) havuz↔test eşleşmesi:** ŞEF KARARI — v2 kuralı korunur (tam normalize eşleme ayıklar; gevşek eşleme yalnız bilgi). Çıkarılmaz; makalede beyan edilir (27156 havuzda 5 satır). Protokol değişikliği yapılmadı.
- amzcf val 499 (53 pozitif): kartın öngördüğü gürültü; değişiklik yok.
