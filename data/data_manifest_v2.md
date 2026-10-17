# Veri Manifesti v2 — Banking77 / CLINC150 / DBpedia-14 / Emotion / 20 Newsgroups / TTC4900 (1.7 / nlp-7)

Bu dosya `scripts/veri_hazirla_v2.py` tarafindan uretildi; her sayi betigin ciktisidir (elle duzenlemeyin). v1 verileri (`data/{sst2,cr,trec,agnews}`, `data_manifest.md`) bu betikten etkilenmez.

Indirme komutu (PowerShell, proje kokunden):
```powershell
$env:HF_HOME='~\hf17'; $env:HF_HUB_OFFLINE='0'; $env:PYTHONIOENCODING='utf-8'; $env:NO_COLOR='1'
& "deney_workspace\1-7-which-8-examples-sample-selection-strategies-for\env\.venv\Scripts\python.exe" "deney_workspace\1-7-which-8-examples-sample-selection-strategies-for\scripts\veri_hazirla_v2.py"
```
Icerde: `hf_hub_download(<hf_id>, <dosya>, revision=<sha>)` (hash denetimi) + `datasets.load_dataset('parquet', data_files=...)` veya jsonl okuma. Koşumlarda `HF_HUB_OFFLINE=1`.

Tarih: 2026-10-07T20:53:00+03:00 · Hedef makine: DESKTOP-8JQSS5K (yerel, Windows-10-10.0.19045-SP0) · Ortam: `env/.venv` Python 3.11.9 · datasets 5.0.1 · huggingface_hub 1.33.0 · pandas 3.0.6 · pyarrow 25.0.1 · sklearn 1.9.1 · numpy 2.4.6
HF_HOME: `~\hf17` · seed=1234 · val kurali: resmi val (>1000 ise katmanli 1000 alt orneklem) yoksa min(1000, floor(0.1*n_aday)) · test kurali: test > 5000 ise seed=1234 katmanli 5000 · normalizasyon: lowercase + \s+ -> ' ' + strip

## Secilen HF kimlikleri ve gerekce
- **banking77** (`legacy-datasets/banking77`): `PolyAI/banking77` yalniz yukleme betigi (banking77.py) iceriyor; datasets 5.x betikli veri yuklemiyor ve depoda refs/convert/parquet yok. `legacy-datasets/banking77`, HF'nin eski kanonik `banking77` kopyasinin parquet donusumudur (ayni ClassLabel listesi, cc-by-4.0). Icerik, PolyAI GitHub ham CSV'leriyle karsilastirildi (asagida 'kaynak capraz denetim'). SetFit org'unda banking77 yok.
- **clinc150** (`clinc/clinc_oos`): `clinc_oos` kimligi `clinc/clinc_oos`'a yonleniyor; 'plus' yapilandirmasi (resmi; oos egitim orneklerinin arttirildigi surum). Out-of-scope ('oos') sinifi TUM bolunmelerden CIKARILDI -> 150 in-scope niyet; gorev kapali kume siniflandirma.
- **dbpedia14** (`fancyzhx/dbpedia_14`): Kanonik `fancyzhx/dbpedia_14` (eski `dbpedia_14`). Metin = title + ' ' + content (Zhang vd. 2015 ve v1 SetFit/ag_news ile ayni birlestirme kurali: baslik + govde).
- **emotion** (`dair-ai/emotion`): Kanonik `dair-ai/emotion`, 'split' yapilandirmasi (16k/2k/2k resmi bolunme). `SetFit/emotion` ayni bolunmenin jsonl kopyasidir; kart lisans bilgisi tasidigi icin kanonik surum secildi.
- **ng20** (`SetFit/20_newsgroups`): `SetFit/20_newsgroups` secildi: depodaki `create_dataset.py` dogrudan `sklearn.datasets.fetch_20newsgroups(subset=split, remove=('headers','footers','quotes'))` cagirir -> istenen sklearn esdegeri, bylate train/test bolunmesi; baslik/imza/alinti sizintisi onlenmis. Sabit commit + hash ile sklearn'in calisma aninda indirmesinden daha tekrar uretilebilir.
- **ttc4900** (`savasy/ttc4900`): `savasy/ttc4900` (TTC4900 yazarinin Hub kopyasi; 'ttc4900' kimligi buraya yonleniyor). Resmi bolunme YOK (tek 'train' bolunmesi, 4900 haber) -> seed=0 sinif-katmanli %80/%20 train/test ayrildi; val bu train'den ayrildi.

| ad | HF id | revision (commit) | Hub son degisiklik | kart lisansi | kaynak kart |
|---|---|---|---|---|---|
| banking77 | `legacy-datasets/banking77` | `f54121560de48f2852f90be299010d1d6dc612ec` | 2024-01-10 08:23:17+00:00 | ['cc-by-4.0'] | PolyAI/banking77: ['cc-by-4.0'] |
| clinc150 | `clinc/clinc_oos` | `155b9c710419136e17307b80d0a13e68cd46b4ec` | 2024-01-18 14:33:10+00:00 | ['cc-by-3.0'] | —: — |
| dbpedia14 | `fancyzhx/dbpedia_14` | `9abd46cf7fc8b4c64290f26993c540b92aa145ac` | 2024-01-22 11:57:58+00:00 | ['cc-by-sa-3.0'] | —: — |
| emotion | `dair-ai/emotion` | `cab853a1dbdf4c42c2b3ef2173804746df8825fe` | 2024-08-08 06:10:47+00:00 | ['other'] | —: — |
| ng20 | `SetFit/20_newsgroups` | `f1b91292074e7cfb69be58b642d583ec262f30ed` | 2022-02-03 08:27:00+00:00 | None | —: — |
| ttc4900 | `savasy/ttc4900` | `236e17b0c497ceb5437c175cb1ffaae201bfb287` | 2024-07-16 11:37:49+00:00 | ['unknown'] | —: — |

## Butunluk
| ad | ham dosya | boyut (B) | olculen sha256 | resmi ref | eslesme |
|---|---|---|---|---|---|
| banking77 | data/train-00000-of-00001.parquet | 298170 | `3c648a31689f4ab3acbd4f4f4d120944bb521cf6ba57da77aa87c57e8979be81` | LFS sha256 `3c648a31689f4ab3acbd4f4f4d120944bb521cf6ba57da77aa87c57e8979be81` | True |
| banking77 | data/test-00000-of-00001.parquet | 93870 | `318da70fb77a0e01bcfaecc97ef6e3645313aab98c429f0f0630c9d48e703ecc` | LFS sha256 `318da70fb77a0e01bcfaecc97ef6e3645313aab98c429f0f0630c9d48e703ecc` | True |
| clinc150 | plus/train-00000-of-00001.parquet | 312096 | `30188119cf9f86fc9db27e1c22442d091cb5cb0913c9496f945fe11e7a02a28f` | LFS sha256 `30188119cf9f86fc9db27e1c22442d091cb5cb0913c9496f945fe11e7a02a28f` | True |
| clinc150 | plus/validation-00000-of-00001.parquet | 77789 | `fbd545b46c611c4a7ba4b48cae6c7f09bb5b59f33ff56206ad1cd366c85cdfaa` | LFS sha256 `fbd545b46c611c4a7ba4b48cae6c7f09bb5b59f33ff56206ad1cd366c85cdfaa` | True |
| clinc150 | plus/test-00000-of-00001.parquet | 135844 | `3e60e45b25bf86543aa5df8ba4fcc674114164e6184f0197690648c2908d0102` | LFS sha256 `3e60e45b25bf86543aa5df8ba4fcc674114164e6184f0197690648c2908d0102` | True |
| dbpedia14 | dbpedia_14/train-00000-of-00001.parquet | 106151899 | `0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee` | LFS sha256 `0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee` | True |
| dbpedia14 | dbpedia_14/test-00000-of-00001.parquet | 13272475 | `05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631` | LFS sha256 `05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631` | True |
| emotion | split/train-00000-of-00001.parquet | 1030740 | `10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417` | LFS sha256 `10817f0f2ea42358bc62f69a09dfb8bd71701727df6d5a387bea742f3ea06417` | True |
| emotion | split/validation-00000-of-00001.parquet | 127466 | `c70f0e660b5ebd1ea9a37d2a851f516f08a6d6477cdfc11be204e22a2f1102fd` | LFS sha256 `c70f0e660b5ebd1ea9a37d2a851f516f08a6d6477cdfc11be204e22a2f1102fd` | True |
| emotion | split/test-00000-of-00001.parquet | 128987 | `6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b` | LFS sha256 `6f8407fa1ca9c310f55781f082ed73812f6551e8dda2c61973123a121869245b` | True |
| ng20 | train.jsonl | 14810848 | `b696a1d6a43a306b2ea21cdf20be62c1e56a04908053f24e606707454e84a728` | LFS sha256 `b696a1d6a43a306b2ea21cdf20be62c1e56a04908053f24e606707454e84a728` | True |
| ng20 | test.jsonl | 8906768 | `a0c1f20c01fa77f6b832fdb5e6218018660781e762f3e68ee3e6f279e7839bcc` | LFS sha256 `a0c1f20c01fa77f6b832fdb5e6218018660781e762f3e68ee3e6f279e7839bcc` | True |
| ttc4900 | ttc4900/train-00000-of-00001.parquet | 5511518 | `a58925b89509467ff8b0b12a75c02d72db2405bda1a5195721a671db95330ded` | LFS sha256 `a58925b89509467ff8b0b12a75c02d72db2405bda1a5195721a671db95330ded` | True |

Kaynak capraz denetim (banking77, PolyAI GitHub ham CSV ↔ Hub parquet, (metin, etiket adi) coklu kume):

- train: GitHub 10003 / Hub 10003 satir · esit=True · yalniz GitHub 0 · yalniz Hub 0 · GitHub sha256 `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b`
- test: GitHub 3080 / Hub 3080 satir · esit=True · yalniz GitHub 0 · yalniz Hub 0 · GitHub sha256 `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d`

Uretilen dosyalar (`icerik_sha256` = sha256(`label\ttext\n` satirlari), pyarrow surumunden bagimsiz):

| ad | dosya | satir | sha256 (dosya) | icerik_sha256 | boyut |
|---|---|---|---|---|---|
| banking77 | `data/banking77/pool.parquet` | 8993 | `e064f470630816e70e47d96f7344f512f51026c19fa6e95504747ffe35547f9c` | `b6c26c3b673d06badd12bc7ffe6eebb3e8077646bc287d6efcbf2eceb82dbc4d` | 259807 B |
| banking77 | `data/banking77/val.parquet` | 999 | `19a7c0b69bac848bc4d7cbb7e698f12ff1564332e55a9294cd65161b896d88ef` | `ea76c978a7c6d2cfd0906d37f1ac35526f7e78a69d7f81c7c92d2bba2822738c` | 34978 B |
| banking77 | `data/banking77/test.parquet` | 3080 | `bd78d8e9bbfa07331945c36a6ea598bdf5b3b587fd42066290fd776bd11c6a61` | `4e2c39668233155262e80dd24d908cb9fd4bfc34302f50b20f291c82742bb3f7` | 87735 B |
| banking77 | `data/banking77/splits.json` | — | `48cce37f986aa689909abda8fd8c9389ae3c4c5a9c380de25c08f0862e7e9d21` | — | — |
| clinc150 | `data/clinc150/pool.parquet` | 14998 | `789dd68b53d282a1f2ef881258cdda86a0d7525885ba95e2f227829d04cdf384` | `204c5f89e216f1144e3084fa9b9ce930b49b15eec7433e859a7702f6d77bee38` | 293878 B |
| clinc150 | `data/clinc150/val.parquet` | 1000 | `028f9f8c03e37c690fd799721895a4cc6c7100c807acb4742829613a6849818c` | `1246e301d79e96fc5144647060e64ea7ee02d735b5f486717383af727995b979` | 27610 B |
| clinc150 | `data/clinc150/test.parquet` | 4500 | `e1ba185bb183db2b2fad79c10727707ca1b9673092b067d11be7588a55797db0` | `876784a24d8349bf1bcb73907f7e208aeb19250bb0c5cb1aedd9f28fa438a3d9` | 96614 B |
| clinc150 | `data/clinc150/splits.json` | — | `57c2506ff2a7566483833082f5fdaebb4711b7e96334d98173b54b73168716c9` | — | — |
| dbpedia14 | `data/dbpedia14/pool.parquet` | 558999 | `1cd0364592cace6e57279375eaffe640e24451755b4ababc12c2ab94116b7192` | `94a9159080f468868b307e79e7b7e791d3302dc14ac1fa60cacc6f4084742e54` | 96019817 B |
| dbpedia14 | `data/dbpedia14/val.parquet` | 1000 | `0cdfe29da0ccb1291d9e32428a1e6f540fb46368f954465c00d35c7512712b75` | `1fdeaf41c6ed5de40f1314dd4dd07739dca3e30279df7a3351c8b04cd211e61e` | 181505 B |
| dbpedia14 | `data/dbpedia14/test.parquet` | 5000 | `b3c918aeb44dad0e5b5a33d7e1856fffd525ee00f98cd877ac0129ac22bee7be` | `f57a0a36bcd297ee26c86bcb3a248b0b440dd5c34a2cc5b018045c2455596c5f` | 884154 B |
| dbpedia14 | `data/dbpedia14/splits.json` | — | `5bf997a62ec3a234e6c5679539f7f8ac48fa4815de76badb6d2d7eff824e3bb0` | — | — |
| emotion | `data/emotion/pool.parquet` | 15956 | `be7a7866c521550d8bcf57a497cea3e44c8025ea1948e32422797990752067a1` | `4c9450191d2d5ac39012dc752863badd3edd32c2ea7f4edc00e94b67584399ea` | 990266 B |
| emotion | `data/emotion/val.parquet` | 1000 | `1afcb5b58230394d8c9ef565284889354eadffa5036c9b057b9b9a9931f169a2` | `ff6b69a0fc607f4af5f36b062ed6ee672eee40c6f9a491b11d2b406ed578d6cd` | 63932 B |
| emotion | `data/emotion/test.parquet` | 2000 | `3e26bd6a3bea387bd7e78141493b9e10f63776fabcec4c091779a8a0809140b5` | `13b36536800fad763015c408aa4bb83053a5fc76f341b25ccf5136b21c0b6705` | 126052 B |
| emotion | `data/emotion/splits.json` | — | `50fbe49f029c2e035786fb4f537c7571679168739ed2b7f6dabbf17553694f7a` | — | — |
| ng20 | `data/ng20/pool.parquet` | 9957 | `55024358f6c21f9125c31bfd02abf8044d167c9de01d2020b39eb650f47bc302` | `b4b068228ee42dc326cf0c6758091dff994d6ad6071815a22feb3aea7bc00b66` | 8014865 B |
| ng20 | `data/ng20/val.parquet` | 1000 | `f72b07ed2497f41822798a1fbd8259fec076728cd5ed2101ae99fdfbb48be587` | `530d452b9313353e6f641c50ea59e9b8d621459f6ec132f426947eed1af4d6ec` | 705154 B |
| ng20 | `data/ng20/test.parquet` | 5000 | `d16d31533184881271376f83c89e58b43781ef4c68c241d0096c32bb853a553c` | `5a113a31a3c5b36df43e24d080bd1d78c006216d505a6e37bd03ac6c7d1b76da` | 3613479 B |
| ng20 | `data/ng20/splits.json` | — | `78fb9e3b31426fc4099a676a6e0c82d1f3a24b4e2dd748656704b3142c0ea802` | — | — |
| ttc4900 | `data/ttc4900/pool.parquet` | 3268 | `52aab9a444181450541bc15d87737774a59facd44c170c4b0194263f33da0f64` | `ead844dc056079248a1071de7d4b8a16505cff20bdd2779f7f233af7989e57a0` | 3874805 B |
| ttc4900 | `data/ttc4900/val.parquet` | 363 | `6c2e68bbd71d57cbcf8f5284f69fd70f1dd5a010aa764c8ebff20949cdedbf30` | `13691121e3f7e30a32a0110ef5cb47bd1ffaf921a411d0fddda34b4680b98737` | 435133 B |
| ttc4900 | `data/ttc4900/test.parquet` | 908 | `2b836ff70036a83726d63615e7e87adedede12dbb676db48948bb2a53a273f8a` | `045fe6f44e0790420ac4bd8aefd72728f13318b4eea6530ce078b6ef39cfb5c6` | 1065650 B |
| ttc4900 | `data/ttc4900/splits.json` | — | `16a0cd777e4e8ef1a0a4b288a4ed4ddb8b424c870ae8ea197720a386a4bc094b` | — | — |

v2 veri klasorleri toplam: 24 dosya, 116.02 MB. HF onbellegi `~\hf17` (v1 + v2 + modeller): 144 dosya, 927.62 MB.

## Split
| ad | ham train | ham val | ham test | sinif (ham→kullanilan) | havuz (pool) | val | test (kullanilan / tam) | val kaynagi |
|---|---|---|---|---|---|---|---|---|
| banking77 | 10003 | — | 3080 | 77→77 | 8993 | 999 | 3080 / 3080 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*9992))=999 (aday = bos-olmayan tekil + testle cakismayan train) |
| clinc150 | 15000 | 3000 | 4500 | 151→150 | 14998 | 1000 | 4500 / 4500 | resmi validation; bos/test-cakisan cikarildi (3000 kaldi) -> seed=1234 sinif-katmanli 1000 alt orneklem (kalan 2000 resmi val satiri kullanilmaz) |
| dbpedia14 | 560000 | — | 70000 | 14→14 | 558999 | 1000 | 5000 / 70000 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*559999))=1000 (aday = bos-olmayan tekil + testle cakismayan train) |
| emotion | 16000 | 2000 | 2000 | 6→6 | 15956 | 1000 | 2000 / 2000 | resmi validation; bos/test-cakisan cikarildi (1997 kaldi) -> seed=1234 sinif-katmanli 1000 alt orneklem (kalan 997 resmi val satiri kullanilmaz) |
| ng20 | 11314 | — | 7532 | 20→20 | 9957 | 1000 | 5000 / 7532 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*10957))=1000 (aday = bos-olmayan tekil + testle cakismayan train) |
| ttc4900 | 3631 | — | 908 | 7→7 | 3268 | 363 | 908 / 908 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*3631))=363 (aday = bos-olmayan tekil + testle cakismayan train) |

Notlar:
- **clinc150**: 'oos' (out-of-scope, id 42) sinifi cikarildi — satir: train 250, validation 100, test 1000. orijinal id -> yeni id: sirali in-scope (150 sinif), 'oos' (id 42) cikarildi. Gorev 150 in-scope niyetle kapali kume siniflandirmadir; OOS tespiti degerlendirilmez.
- **dbpedia14**: test 70000 > 5000 → seed=1234 sinif-katmanli 5000 alt orneklem (sklearn train_test_split(stratify=label) -- yalniz etiket sayimi); koşumdan once sabitlendi (`splits.json` → `test_idx`). Havuz temizligi TAM teste gore yapildi.
- **dbpedia14**: havuz 558999 > 20000 → aday evreni notu: secim stratejileri v1 AG News gibi sabit 20000'lik alt orneklemde calisir (np.random.RandomState(1234).choice(len(havuz), 20000, replace=False), sirali (varyantlar/_ortak/gomme.py ana_idx; su an yalniz 'agnews' icin kodlu -- v2 veri adlari eklenmeli)); bu alt orneklemde sinif basina min/max 1394/1475; idx sha256 `9c9b1d21b1746020…`. Havuz kucultulmedi.
- **ng20**: test 7532 > 5000 → seed=1234 sinif-katmanli 5000 alt orneklem (sklearn train_test_split(stratify=label) -- yalniz etiket sayimi); koşumdan once sabitlendi (`splits.json` → `test_idx`). Havuz temizligi TAM teste gore yapildi.
- **ttc4900**: bolmeden once normalize-tekillestirme: ham 4900 → 361 yinelenen (etiket catismali metin 1, ilki kalir) ve 0 bos cikarildi (test henuz olusmadigi icin; train↔test yapisal sizintisi onlenir; idx `splits.json` → `ttc_bolme_oncesi_yinelenen_idx`).
- **ttc4900**: resmi bolunme yok → seed=0 80/20 sinif-katmanli (train 3631 / test 908); indeksler `splits.json` → `ttc_train_idx` / `test_idx`.
- Val sinif kapsami (sinif basina min): banking77 77/77 sinif, min 4 · clinc150 150/150 sinif, min 6 · dbpedia14 14/14 sinif, min 71 · emotion 6/6 sinif, min 40 · ng20 20/20 sinif, min 33 · ttc4900 7/7 sinif, min 45
- Havuz boylari v1 ve birbirinden farkli (kmeans/secim.py `_veri_adi` havuz uzunluguyla eslestirir): True

## Dagilim
### banking77 (sinif sayisi 77)
| bolunme | satir | sinif | sinif basina min / medyan / max | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|
| pool | 8993 | 77 | 31 / 114.0 / 168 | 5.419 | 11.95 / 10.0 / 30.0 / 79 |
| val | 999 | 77 | 4 / 13.0 / 19 | 4.75 | 11.91 / 10.0 / 29.0 / 59 |
| test | 3080 | 77 | 40 / 40.0 / 40 | 1.0 | 10.95 / 9.0 / 24.0 / 69 |

Sinif basina tam sayimlar `data_manifest_v2.json` → `veri.<ad>.dagilim`.

### clinc150 (sinif sayisi 150)
| bolunme | satir | sinif | sinif basina min / medyan / max | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|
| pool | 14998 | 150 | 99 / 100.0 / 100 | 1.01 | 8.34 / 8.0 / 14.0 / 28 |
| val | 1000 | 150 | 6 / 7.0 / 7 | 1.167 | 8.27 / 8.0 / 15.0 / 24 |
| test | 4500 | 150 | 30 / 30.0 / 30 | 1.0 | 8.19 / 8.0 / 14.0 / 25 |

Sinif basina tam sayimlar `data_manifest_v2.json` → `veri.<ad>.dagilim`.

### dbpedia14 (sinif sayisi 14)
| bolunme | 0:Company | 1:EducationalInstitution | 2:Artist | 3:Athlete | 4:OfficeHolder | 5:MeanOfTransportation | 6:Building | 7:NaturalPlace | 8:Village | 9:Animal | 10:Plant | 11:Album | 12:Film | 13:WrittenWork | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pool | 39928 | 39929 | 39928 | 39929 | 39928 | 39928 | 39928 | 39928 | 39929 | 39928 | 39929 | 39929 | 39929 | 39929 | 1.0 | 48.87 / 49.0 / 83.0 / 1485 |
| val | 71 | 71 | 72 | 71 | 72 | 72 | 72 | 72 | 71 | 72 | 71 | 71 | 71 | 71 | 1.014 | 48.47 / 48.0 / 82.0 / 169 |
| test | 357 | 357 | 357 | 358 | 357 | 357 | 358 | 357 | 357 | 357 | 357 | 357 | 357 | 357 | 1.003 | 49.4 / 50.0 / 83.0 / 158 |

### emotion (sinif sayisi 6)
| bolunme | 0:sadness | 1:joy | 2:love | 3:anger | 4:fear | 5:surprise | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|---|---|---|
| pool | 4663 | 5346 | 1295 | 2155 | 1930 | 567 | 9.429 | 19.17 / 17.0 / 41.0 / 66 |
| val | 275 | 352 | 89 | 138 | 106 | 40 | 8.8 | 19.09 / 17.0 / 40.0 / 61 |
| test | 581 | 695 | 159 | 275 | 224 | 66 | 10.53 | 19.15 / 17.0 / 41.0 / 61 |

### ng20 (sinif sayisi 20)
| bolunme | 0:alt.atheism | 1:comp.graphics | 2:comp.os.ms-windows.misc | 3:comp.sys.ibm.pc.hardware | 4:comp.sys.mac.hardware | 5:comp.windows.x | 6:misc.forsale | 7:rec.autos | 8:rec.motorcycles | 9:rec.sport.baseball | 10:rec.sport.hockey | 11:sci.crypt | 12:sci.electronics | 13:sci.med | 14:sci.space | 15:soc.religion.christian | 16:talk.politics.guns | 17:talk.politics.mideast | 18:talk.politics.misc | 19:talk.religion.misc | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pool | 424 | 515 | 510 | 524 | 505 | 524 | 514 | 509 | 527 | 523 | 532 | 529 | 520 | 523 | 523 | 536 | 484 | 496 | 412 | 327 | 1.639 | 193.01 / 87.0 / 586.0 / 11765 |
| val | 43 | 52 | 51 | 53 | 51 | 53 | 52 | 51 | 53 | 52 | 53 | 53 | 52 | 52 | 53 | 54 | 48 | 50 | 41 | 33 | 1.636 | 171.41 / 84.5 / 581.2 / 6109 |
| test | 212 | 258 | 261 | 260 | 256 | 262 | 259 | 263 | 264 | 263 | 265 | 263 | 261 | 263 | 261 | 264 | 242 | 250 | 206 | 167 | 1.587 | 177.22 / 82.0 / 549.1 / 9507 |

### ttc4900 (sinif sayisi 7)
| bolunme | 0:siyaset | 1:dunya | 2:ekonomi | 3:kultur | 4:saglik | 5:spor | 6:teknoloji | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|---|---|---|---|
| pool | 497 | 487 | 497 | 409 | 455 | 458 | 465 | 1.215 | 270.42 / 207.5 / 673.6 / 2711 |
| val | 55 | 54 | 55 | 45 | 51 | 51 | 52 | 1.222 | 269.81 / 204.0 / 739.1 / 1222 |
| test | 138 | 136 | 138 | 113 | 126 | 127 | 130 | 1.221 | 266.07 / 207.0 / 651.5 / 2033 |

## Sizinti denetimi
Ham (temizlik oncesi; test = TAM test), normalize tam esleme; 'satir' = A'daki eslesen satir, 'benz.' = benzersiz metin:

| ad | train∩test | train∩val | val∩test | ayni metin farkli etiket (train/test) | train ici yineleme | train ici etiket catismasi | test ici yineleme | bos metin (train/val/test) | gevsek train∩test (bilgi) |
|---|---|---|---|---|---|---|---|---|---|
| banking77 | 7 (7 benz.) | — | — | 0 | 4 | 0 | 1 | 0/—/0 | 29 (29 benz.) |
| clinc150 | 2 (2 benz.) | 3 (3 benz.) | 0 (0 benz.) | 2 | 0 | 0 | 0 | 0/0/0 | 33 (32 benz.) |
| dbpedia14 | 0 (0 benz.) | — | — | 0 | 1 | 0 | 0 | 0/—/0 | 1 (1 benz.) |
| emotion | 11 (11 benz.) | 5 (5 benz.) | 3 (3 benz.) | 11 | 31 | 30 | 0 | 0/0/0 | 11 (11 benz.) |
| ng20 | 314 (14 benz.) | — | — | 286 | 343 | 9 | 235 | 300/—/215 | 323 (14 benz.) |
| ttc4900 | 0 (0 benz.) | — | — | 0 | 0 | 0 | 0 | 0/—/0 | 2 (2 benz.) |

Cikarilan satirlar (indeksler `data/<ad>/splits.json` → `cikarilan`) ve temizlik sonrasi denetim (kullanilan test):

| ad | bos (havuzdan) | train ici yinelenen | test ile cakisan (havuzdan) | val ile cakisan (havuzdan) | val'den bos / test-cakisan | son: havuz∩test (kull./tam) | havuz∩val | val∩test | havuz ici yin. | test ici yin. / bos (dokunulmadi) |
|---|---|---|---|---|---|---|---|---|---|---|
| banking77 | 0 | 4 | 7 | 0 | — / — | 0/0 | 0 | 0 | 0 | 1 / 0 |
| clinc150 | 0 | 0 | 2 | 0 | 0 / 0 | 0/0 | 0 | 0 | 0 | 0 / 0 |
| dbpedia14 | 0 | 1 | 0 | 0 | — / — | 0/0 | 0 | 0 | 0 | 0 / 0 |
| emotion | 0 | 31 | 11 | 2 | 0 / 3 | 0/0 | 0 | 0 | 0 | 0 / 0 |
| ng20 | 300 | 44 | 13 | 0 | — / — | 0/0 | 0 | 0 | 0 | 145 / 137 |
| ttc4900 | 0 | 0 | 0 | 0 | — / — | 0/0 | 0 | 0 | 0 | 0 / 0 |

Bolme turu: resmi train/test (TTC4900: seed=0 katmanli uretilmis); cumle/haber/ileti duzeyi, belge/kullanici kimligi yok. Gevsek esleme (yalniz [0-9a-z]; Turkce harfler icin bilgi degeri dusuk) bilgi amaclidir; ondan satir cikarilmadi. Test satirlari hicbir asamada degistirilmedi; test icerigi yalniz hash/sayim/kesisim icin okundu.

## Lisans ve etik
- **banking77** (`legacy-datasets/banking77`): CC BY 4.0 (Hub karti + PolyAI deposu). Atif: Casanueva vd. 2020. Ticari kullanim atifla serbest. Musteri hizmeti sorgulari sentetik/derlenmis; kisisel veri beyani yok.
- **clinc150** (`clinc/clinc_oos`): Hub kartinda 'cc-by-3.0' (Lisans bolumu 'More Information Needed'); kaynak depo clinc/oos-eval CC BY 3.0. Atif: Larson vd. 2019. Kitle kaynakli (crowdsourced) sorgular; kisisel veri beyani yok.
- **dbpedia14** (`fancyzhx/dbpedia_14`): CC BY-SA 3.0 + GNU FDL (Hub karti ve Lisans bolumu). Atif: Zhang vd. 2015; Lehmann vd. 2015 (DBpedia). Wikipedia ozetleri; ShareAlike yukumlulugu turev veri dagitiminda gecerlidir.
- **emotion** (`dair-ai/emotion`): Hub karti 'other'; Lisans bolumu: 'The dataset should be used for educational and research purposes only' -> yalniz egitim/arastirma. Atif: Saravia vd. 2018. Twitter iletileri (kullanici adi icermeyen islenmis metin); ek anonimlestirme yapilmadi.
- **ng20** (`SetFit/20_newsgroups`): SetFit kartinda lisans beyani yok; orijinal derlem (Lang 1995, qwone.com/~jason/20Newsgroups) icin acik lisans yok, arastirmada yaygin kullanim. Usenet iletileri: basliklar (e-posta adresleri) cikarildi, govdede ad/e-posta kalabilir. Ticari kullanim icin acik izin yok.
- **ttc4900** (`savasy/ttc4900`): Hub karti 'unknown'; kart: 'Kaggle sayfasina dipnot + makalelerden birine atif'. Kaynak: Yildiz Teknik Universitesi kemik grubu haberleri. Ticari kullanim icin acik izin yok; arastirma amacli.
- Calisma akademik/arastirma amaclidir; Emotion (yalniz egitim/arastirma), 20NG ve TTC4900 (lisans belirsiz) icin ticari kullanim varsayilmaz. DBpedia CC BY-SA: turev veri paylasilirsa ayni lisans. Tibbi veri yok.

## Literaturle uyum
| ad | kaynak | bolunme | literatur | HF ham (olculen) | fark |
|---|---|---|---|---|---|
| banking77 | Casanueva vd. 2020 (NLP4ConvAI), BANKING77 | train | 10003 | 10003 | 0 |
| banking77 | Casanueva vd. 2020 (NLP4ConvAI), BANKING77 | test | 3080 | 3080 | 0 |
| banking77 | Casanueva vd. 2020 (NLP4ConvAI), BANKING77 | sinif_sayisi | 77 | 77 | — |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | train | 15250 | 15250 | 0 |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | validation | 3100 | 3100 | 0 |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | test | 5500 | 5500 | 0 |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | sinif_sayisi | 151 | 151 | — |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | inscope_train | 15000 | 15000 | 0 |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | inscope_validation | 3000 | 3000 | 0 |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | inscope_test | 4500 | 4500 | 0 |
| clinc150 | Larson vd. 2019 (EMNLP), CLINC150 'plus' (in-scope + oos) | inscope_sinif_sayisi | 150 | 150 | — |
| dbpedia14 | Zhang vd. 2015 (NeurIPS), DBpedia-14 | train | 560000 | 560000 | 0 |
| dbpedia14 | Zhang vd. 2015 (NeurIPS), DBpedia-14 | test | 70000 | 70000 | 0 |
| dbpedia14 | Zhang vd. 2015 (NeurIPS), DBpedia-14 | sinif_sayisi | 14 | 14 | — |
| emotion | Saravia vd. 2018 (EMNLP), CARER / emotion | train | 16000 | 16000 | 0 |
| emotion | Saravia vd. 2018 (EMNLP), CARER / emotion | validation | 2000 | 2000 | 0 |
| emotion | Saravia vd. 2018 (EMNLP), CARER / emotion | test | 2000 | 2000 | 0 |
| emotion | Saravia vd. 2018 (EMNLP), CARER / emotion | sinif_sayisi | 6 | 6 | — |
| ng20 | Lang 1995; sklearn 20newsgroups-bydate | train | 11314 | 11314 | 0 |
| ng20 | Lang 1995; sklearn 20newsgroups-bydate | test | 7532 | 7532 | 0 |
| ng20 | Lang 1995; sklearn 20newsgroups-bydate | sinif_sayisi | 20 | 20 | — |
| ttc4900 | Yildirim & Yildiz 2018 (SDU FBED); kemik grubu, TTC4900 | toplam | 4900 | 4900 | 0 |
| ttc4900 | Yildirim & Yildiz 2018 (SDU FBED); kemik grubu, TTC4900 | sinif_sayisi | 7 | 7 | — |

Fark != 0 ise nedeni 'Belirsizlikler'e elle eklenmelidir (betik yalniz olcer).

## Belirsizlikler
- Banking77: kanonik PolyAI deposu betikli oldugu icin `legacy-datasets/banking77` parquet kopyasi kullanildi; esdegerlik GitHub ham CSV capraz denetimiyle olculdu (yukarida).
- Resmi val'i 1000'den buyuk olan setlerde (CLINC150, Emotion) val 1000'e katmanli alt orneklendi (v1 tavaniyla tutarli secim maliyeti); kalan resmi val satirlari havuza EKLENMEDI (havuz = resmi train).
- Test alt orneklemi (DBpedia-14, 20NG) literaturdeki tam-test sayilariyla dogrudan karsilastirmayi sinirlar; makalede 'katmanli 5000 alt test' olarak beyan edilmelidir.
- Havuz > 20000 (DBpedia-14) icin aday evreni kurali `varyantlar/_ortak/gomme.py` icinde su an yalniz 'agnews'e kodlu; v2 koşumundan once genisletilmeli (bu betik kodu degistirmez).
- banking77: val'de sinif basina min 4 (< 5) — katmanli %10 kurali en kucuk siniflarda (train'de az ornekli niyetler) 5'in altina dusuyor; v1 kurali korunarak beyan edildi.
- banking77: kullanilan testte 0 bos metin ve 1 test-ici yinelenen satir var (test degistirilmez kurali; yalniz sayim). Bos test metinleri siniflandirilamaz gurultudur; dislanmalari gerekirse KOSUMDAN ONCE ve tum kollar icin ayni kararla verilmelidir.
- ng20: kullanilan testte 137 bos metin ve 145 test-ici yinelenen satir var (test degistirilmez kurali; yalniz sayim). Bos test metinleri siniflandirilamaz gurultudur; dislanmalari gerekirse KOSUMDAN ONCE ve tum kollar icin ayni kararla verilmelidir.
- `.parquet` dosya sha256'si pyarrow surumune baglidir; tekrar uretilebilirlik icin `icerik_sha256` esas alinmalidir.
