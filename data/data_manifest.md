# Veri Manifesti — SST-2 / CR / TREC / AG News (1.7 / nlp-7)

Bu dosya `scripts/veri_hazirla.py` tarafindan uretildi; her sayi betigin ciktisidir (elle duzenlemeyin).

Indirme komutu (PowerShell, proje kokunden):
```powershell
$env:HF_HOME='~\hf17'; $env:PYTHONIOENCODING='utf-8'; $env:NO_COLOR='1'
& "deney_workspace\1-7-which-8-examples-sample-selection-strategies-for\env\.venv\Scripts\python.exe" "deney_workspace\1-7-which-8-examples-sample-selection-strategies-for\scripts\veri_hazirla.py"
```
Icerde: `datasets.load_dataset(<hf_id>, revision=<sha>, data_files=...)` + `hf_hub_download` (hash denetimi).

Tarih: 2026-10-03T15:24:26+03:00 · Hedef makine: DESKTOP-8JQSS5K (yerel, Windows-10-10.0.19045-SP0) · Ortam: `env/.venv` Python 3.11.9 · datasets 5.0.1 · huggingface_hub 1.33.0 · pandas 3.0.6 · pyarrow 25.0.1 · sklearn 1.9.1 · numpy 2.4.6
HF_HOME: `~\hf17` (KURULUM.md sapma notu: MAX_PATH) · seed=1234 · val kurali: min(1000, floor(0.1*n_aday)) · normalizasyon: lowercase + \s+ -> ' ' + strip

## Secilen HF kimlikleri ve gerekce
Dort veri seti de SetFit ekibinin Hub org'u `SetFit/*` altindaki surumlerden alindi (SetFit kutuphanesi ornekleri ve Tunstall vd. 2022 deneyleri bu org'daki hazirlanmis kopyalari kullanir; hangi setin makalenin test/gelistirme grubunda oldugu `literatur` asamasinda dogrulanmali). Hepsinde test etiketlidir. SST-2 icin `SetFit/sst2` (cumle duzeyi, etiketli test) secildi — `stanfordnlp/sst2` (GLUE) testi etiketsizdir. TREC icin `SetFit/TREC-QC` secildi ve `label_coarse` (6 kaba sinif) kullanildi; ayni org'dan almak on isleme tutarliligi saglar.

| ad | HF id | revision (commit) | Hub son degisiklik | kart lisansi | kaynak kart lisansi |
|---|---|---|---|---|---|
| sst2 | `SetFit/sst2` | `00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0` | 2021-12-25 06:16:15+00:00 | None | stanfordnlp/sst2: ['unknown'] |
| cr | `SetFit/CR` | `01e427e689e9d3a9097f85eab7a91ce937cf5f98` | 2022-06-21 09:04:33+00:00 | None | —: — |
| trec | `SetFit/TREC-QC` | `0a34640b3cac3affef6f0abdfb81e3d0ecffcf92` | 2022-01-15 22:42:56+00:00 | None | CogComp/trec: ['unknown'] |
| agnews | `SetFit/ag_news` | `ca5ba619eb034211db5f70932b6702efd21e7c73` | 2022-01-19 21:21:07+00:00 | None | fancyzhx/ag_news: ['unknown'] |

## Butunluk
| ad | ham dosya | boyut (B) | olculen sha256 | resmi ref | eslesme |
|---|---|---|---|---|---|
| sst2 | train.jsonl | 1071431 | `7a4b1cfdd65be1dc48339404db86528bb2427e1d8772860ef838b76b8c38c4a8` | LFS sha256 `7a4b1cfdd65be1dc48339404db86528bb2427e1d8772860ef838b76b8c38c4a8` | True |
| sst2 | dev.jsonl | 136292 | `573c3ed18d96aa0a79a6e5980a544b80543317a319f18bd4f1660c16b2f6b939` | LFS sha256 `573c3ed18d96aa0a79a6e5980a544b80543317a319f18bd4f1660c16b2f6b939` | True |
| sst2 | test.jsonl | 281037 | `08c1dbec23b2a6f5752158463da7e31b4376cb51997ef63a95abd75f0a29f67e` | LFS sha256 `08c1dbec23b2a6f5752158463da7e31b4376cb51997ef63a95abd75f0a29f67e` | True |
| cr | train.jsonl | 493095 | `d3dd784ef9d13e296439b7ccbabee5eb52590805fe3dd2a2ae24d265c0acd080` | git blob sha1 `4ea0b7ac9037d7990eb40492994e24f4a6e8124d` | True |
| cr | test.jsonl | 52095 | `d50ecbeafbb9f29bdb7fb36c1d5a3583680949cd94b6897ce2a631289e91908b` | git blob sha1 `2f440fea2fd9012f556598e60d280bc24325d59f` | True |
| trec | train.jsonl | 1272405 | `2ccf359da160a8e461c4d85cc4b20aafe5defc3175489fc4f93e9ede20f0f215` | LFS sha256 `2ccf359da160a8e461c4d85cc4b20aafe5defc3175489fc4f93e9ede20f0f215` | True |
| trec | test.jsonl | 109385 | `fafc3f4576ccfb08a8d8e95a3a93041ebf61deaa8a020e26963617f171bdc6e6` | LFS sha256 `fafc3f4576ccfb08a8d8e95a3a93041ebf61deaa8a020e26963617f171bdc6e6` | True |
| agnews | train.jsonl | 33838305 | `ea432c816ef5219d8bd1e049d63f5e05ad76b35e5efd15420d48a96f15ddaa94` | LFS sha256 `ea432c816ef5219d8bd1e049d63f5e05ad76b35e5efd15420d48a96f15ddaa94` | True |
| agnews | test.jsonl | 2133843 | `68290dee715edcb5a28ff1f3fc933ea7649fb0f01263af94411cfec255c55284` | LFS sha256 `68290dee715edcb5a28ff1f3fc933ea7649fb0f01263af94411cfec255c55284` | True |

Uretilen dosyalar (`icerik_sha256` = sha256(`label\ttext\n` satirlari), pyarrow surumunden bagimsiz):

| ad | dosya | satir | sha256 (dosya) | icerik_sha256 | boyut |
|---|---|---|---|---|---|
| sst2 | `data/sst2/pool.parquet` | 6909 | `9438d9b4e1e259e8e188972296dbb664415fdb3146c374ec39d49c7e8ef2f403` | `82743ceae212181d736bfb927365a4d257aa9362d8841adb63253e84ce2e80c2` | 502890 B |
| sst2 | `data/sst2/val.parquet` | 872 | `45c78c582dadf0784cdc2df5480b9a124ab7693e883f51564fde71b2442e0f40` | `ecff64a246f7527d9222f044a6b704a0f1480df8bd1335467356c80a93549a0c` | 66641 B |
| sst2 | `data/sst2/test.parquet` | 1821 | `3eae519bde810a7b59161748dc31dc1ed485ac9fee735091526371734b5e3606` | `899e95cf02d91ad0577f133dc68567edfa994bfb18c72cfd9dd4a08e6aae11b6` | 133189 B |
| sst2 | `data/sst2/splits.json` | — | `9f011c768cdab85dab3c8fbb38d777d992fe558660e001b0d200e3f187861cb4` | — | — |
| cr | `data/cr/pool.parquet` | 3051 | `8d6f9ed973f2179b105d874a78367212e2182f576163b486c46e3af0d5b9e25e` | `61039e4ee6ddfd3376fbfc27dd1b7ca1df279668170644e82b7429e5b4c1f1c4` | 187361 B |
| cr | `data/cr/val.parquet` | 338 | `d3fca7fd6489d5ddf76d989693f8bf621d442e82d5b94d3906b4863acfd7b957` | `288e39fa0bf304c4b537818bbdd8015ff18c610724eea8ac76636a0c6480b568` | 23210 B |
| cr | `data/cr/test.parquet` | 376 | `ff5bd3745d2257f318815fc59bb925d3ff9ec19ec1c1e2f3ba7918237534e7e2` | `234082846ce128a792cb9d89ede04440b2483957aea067bf6f7454bbd21496d3` | 23983 B |
| cr | `data/cr/splits.json` | — | `58c63b2a18c9182f22231db85bec5e870faa1ec4e74481c0662c449883f80998` | — | — |
| trec | `data/trec/pool.parquet` | 4833 | `2bc7d391c9f8e04e4fc2276fbf9a9b8fa5c78c31ed105e8f2c60d751c2adc8ac` | `a96f37411f9bcf5854b76ed2a6fc3584113ad77b71dcc94f7d8e94dcb11b54d1` | 176277 B |
| trec | `data/trec/val.parquet` | 536 | `e47d3caaa6086fcb50d7dfee6a25bb981add98b61568bc259ad5eb658405db81` | `9ed975220e2933cf97b17f1e8c91143719dfe3349d7d7e65dae6426a28b25615` | 22180 B |
| trec | `data/trec/test.parquet` | 500 | `71491be57704940f1a0f309f8727ef684f6a5c2044b6898b1bde3879bac45a97` | `3fd4448cca441c216805c0bdd8954f1c89de909db01953b64196b86a3262f03a` | 14541 B |
| trec | `data/trec/splits.json` | — | `bd3f12b69351cc0c7d6f26ebaca3d52f9ab4ff4d5065ced6b2b099f1ce960104` | — | — |
| agnews | `data/agnews/pool.parquet` | 118839 | `c2624a6b8334fa714d5e4835f35f0c2a58138fa5243a3add88672cd97fe3ad10` | `af7c8148a1b05d4df081d275ebdc24ba2f0914cf8cec7c0bdb0bae89b0256df2` | 17663764 B |
| agnews | `data/agnews/val.parquet` | 1000 | `fcae443fa71cb39dd4c540d0a20bb8efd2225c44a93c8a6699cc3e98c60933eb` | `56f1fc69e66e7e2644931f3cf8f9d7909d459dc4f2515dc50af76cb7bad43c99` | 162644 B |
| agnews | `data/agnews/test.parquet` | 7600 | `936a969ac67242befe245e022612b03d9d2814f7999a70d1d8f1260ee7239786` | `8e15073022edc0b748e5720f5ad6026817b5734ab18475aa2887c95aeae499ad` | 1199733 B |
| agnews | `data/agnews/splits.json` | — | `290ceb3d6479a77fd0e81a1bc1897c573bc3d3c78ae75ff598f8c57b3b90eb82` | — | — |

WS/data toplam: 18 dosya, 20.22 MB. HF onbellegi `~\hf17`: 76 dosya, 490.05 MB (alt: hub 46 dosya/455.92 MB, datasets 13 dosya/33.93 MB, modules 12 dosya/0.01 MB, xet 2 dosya/0.19 MB; `hub` env duman testindeki modeli de icerir).

## Split
| ad | ham train | ham val | ham test | havuz (pool) | val | test | val kaynagi |
|---|---|---|---|---|---|---|---|
| sst2 | 6920 | 872 | 1821 | 6909 | 872 | 1821 | resmi (dev.jsonl); test ile cakisan val satirlari cikarildi |
| cr | 3394 | — | 376 | 3051 | 338 | 376 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*3389))=338 (aday = tekil + testle cakismayan train) |
| trec | 5452 | — | 500 | 4833 | 536 | 500 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*5369))=536 (aday = tekil + testle cakismayan train) |
| agnews | 120000 | — | 7600 | 118839 | 1000 | 7600 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*119839))=1000 (aday = tekil + testle cakismayan train) |

Karar (V4, alan-protokolleri NLP): GLUE SST-2'de test etiketsiz oldugu icin literatur dev raporlar; burada `SetFit/sst2`'nin etiketli testi var, dolayisiyla resmi dev = val (secim), resmi test = kilitli test. Bu, deney-sozlesmesi V4'teki 'train'den %5 val' orneginden farklidir; gerekce: test etiketli resmi bolunme mevcut. Diger uc veri setinde resmi val yok; val train'den ayrildi (kural yukarida). Tum secim/arama val'de; test kilitli, tam test kullanilir.

## Dagilim
### sst2 (sinif sayisi 2)
| bolunme | 0:negative | 1:positive | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|
| pool | 3304 | 3605 | 1.091 | 19.32 / 19.0 / 36.0 / 52 |
| val | 428 | 444 | 1.037 | 19.55 / 19.0 / 34.44999999999993 / 47 |
| test | 912 | 909 | 1.003 | 19.23 / 18.0 / 35.0 / 56 |

### cr (sinif sayisi 2)
| bolunme | 0:negative | 1:positive | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|
| pool | 1106 | 1945 | 1.759 | 19.31 / 17.0 / 42.0 / 105 |
| val | 123 | 215 | 1.748 | 19.4 / 17.0 / 42.299999999999955 / 83 |
| test | 136 | 240 | 1.765 | 17.5 / 15.0 / 35.0 / 95 |

### trec (sinif sayisi 6)
| bolunme | 0:description and abstract concepts | 1:entities | 2:abbreviation | 3:human beings | 4:numeric values | 5:locations | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|---|---|---|
| pool | 1031 | 1121 | 76 | 1094 | 770 | 741 | 14.75 | 10.23 / 10.0 / 17.0 / 37 |
| val | 115 | 124 | 8 | 121 | 86 | 82 | 15.5 | 10.15 / 10.0 / 18.0 / 27 |
| test | 138 | 94 | 9 | 65 | 113 | 81 | 15.333 | 7.52 / 7.0 / 13.0 / 17 |

### agnews (sinif sayisi 4)
| bolunme | 0:World | 1:Sports | 2:Business | 3:Sci/Tech | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|---|
| pool | 29731 | 29724 | 29715 | 29669 | 1.002 | 37.85 / 37.0 / 53.0 / 177 |
| val | 250 | 250 | 250 | 250 | 1.0 | 37.61 / 37.0 / 54.0 / 133 |
| test | 1900 | 1900 | 1900 | 1900 | 1.0 | 37.72 / 37.0 / 52.0 / 137 |

## Sizinti denetimi
Ham (temizlik oncesi), normalize tam esleme; 'satir' = A'daki eslesen satir, 'benz.' = benzersiz metin:

| ad | train∩test | train∩val | val∩test | ayni metin farkli etiket (train/test) | train ici yineleme | train ici etiket catismasi | test ici yineleme | gevsek train∩test (bilgi) |
|---|---|---|---|---|---|---|---|---|
| sst2 | 3 (2 benz.) | 0 (0 benz.) | 0 (0 benz.) | 0 | 9 | 0 | 0 | 3 (2 benz.) |
| cr | 0 (0 benz.) | — | — | 0 | 5 | 0 | 0 | 1 (1 benz.) |
| trec | 11 (11 benz.) | — | — | 1 | 72 | 0 | 0 | 11 (11 benz.) |
| agnews | 10 (10 benz.) | — | — | 0 | 151 | 22 | 0 | 19 (19 benz.) |

Cikarilan satirlar (indeksler `data/<ad>/splits.json` → `cikarilan`) ve temizlik sonrasi denetim:

| ad | train ici yinelenen (havuzdan) | test ile cakisan (havuzdan) | val ile cakisan (havuzdan) | test ile cakisan (val'den) | son: havuz∩test | havuz∩val | val∩test | havuz ici yineleme | test ici yineleme (dokunulmadi) |
|---|---|---|---|---|---|---|---|---|---|
| sst2 | 9 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cr | 5 | 0 | 0 | — | 0 | 0 | 0 | 0 | 0 |
| trec | 72 | 11 | 0 | — | 0 | 0 | 0 | 0 | 0 |
| agnews | 151 | 10 | 0 | — | 0 | 0 | 0 | 0 | 0 |

Bolme turu: tum veri setlerinde resmi train/test (cumle/haber duzeyi; belge/kullanici kimligi yok). Gevsek esleme (yalniz [0-9a-z]) bilgi amaclidir; ondan satir cikarilmadi.

## Lisans ve etik
- **sst2** (`SetFit/sst2`): SetFit/sst2 kartinda lisans beyani yok; kaynak stanfordnlp/sst2 HF karti 'unknown'. Atif: Socher vd. 2013 (EMNLP). Ticari kullanim icin acik izin yok.
- **cr** (`SetFit/CR`): SetFit/CR kartinda lisans beyani yok; orijinal veri Hu & Liu 2004 (KDD) -- acik lisans bulunamadi. Atif zorunlu kabul edilir. Ticari kullanim icin acik izin yok.
- **trec** (`SetFit/TREC-QC`): SetFit/TREC-QC kartinda lisans beyani yok; CogComp/trec HF karti 'unknown'. Atif: Li & Roth 2002. Ticari kullanim icin acik izin yok.
- **agnews** (`SetFit/ag_news`): SetFit/ag_news kartinda lisans beyani yok; fancyzhx/ag_news karti 'unknown' ve ozet: 'provided by the academic comunity for research purposes ... and any other non-commercial activity' -> yalniz arastirma/ticari olmayan kullanim. Atif: Zhang vd. 2015; AG corpus (Gulli).
- Hicbiri acik ticari lisans tasimiyor; calisma akademik/arastirma amaclidir. Kisisel veri: musteri yorumlari ve haber metinleri kamuya acik derlemlerdir; ek anonimlestirme yapilmadi. Tibbi veri yok.

## Literaturle uyum
| ad | kaynak | bolunme | literatur | HF ham (olculen) | fark |
|---|---|---|---|---|---|
| sst2 | Socher vd. 2013 (SST, cumle duzeyi ikili; SentEval/SetFit surumu) | train | 6920 | 6920 | 0 |
| sst2 | Socher vd. 2013 (SST, cumle duzeyi ikili; SentEval/SetFit surumu) | validation | 872 | 872 | 0 |
| sst2 | Socher vd. 2013 (SST, cumle duzeyi ikili; SentEval/SetFit surumu) | test | 1821 | 1821 | 0 |
| sst2 | Socher vd. 2013 (SST, cumle duzeyi ikili; SentEval/SetFit surumu) | sinif sayisi | 2 | 2 | — |
| cr | Hu & Liu 2004 (KDD); SentEval CR toplam 3775 cumle, resmi bolunme yok | toplam | 3775 | 3770 | -5 |
| cr | Hu & Liu 2004 (KDD); SentEval CR toplam 3775 cumle, resmi bolunme yok | sinif sayisi | 2 | 2 | — |
| trec | Li & Roth 2002 (COLING), TREC-6 kaba etiket | train | 5452 | 5452 | 0 |
| trec | Li & Roth 2002 (COLING), TREC-6 kaba etiket | test | 500 | 500 | 0 |
| trec | Li & Roth 2002 (COLING), TREC-6 kaba etiket | sinif sayisi | 6 | 6 | — |
| agnews | Zhang vd. 2015 (NeurIPS), AG News | train | 120000 | 120000 | 0 |
| agnews | Zhang vd. 2015 (NeurIPS), AG News | test | 7600 | 7600 | 0 |
| agnews | Zhang vd. 2015 (NeurIPS), AG News | sinif sayisi | 4 | 4 | — |

Fark != 0 ise nedeni asagida 'Belirsizlikler'e elle eklenmelidir (betik yalniz olcer).

## Belirsizlikler
- CR'nin resmi bir train/test bolunmesi yoktur; `SetFit/CR` bolunmesi kaynagi belirsiz yerel JSON'lardan (`create_dataset.py`) uretilmistir; `create_dataset.py` dosyaya 'a' (ekle) kipinde yazar — yinelenme sayisi yukarida olculdu.
- (Şef notu, 2026-10-03) CR toplamı 3770, SentEval'in 3775'inden 5 eksik: `SetFit/CR` hazırlığında kaynağı belirsiz bir eleme (muhtemelen boş/yinelenen satır). Bölünme resmî olmadığı için replikasyon çıpasını etkilemez; makalenin veri bölümünde beyan edilir.
- (Şef notu) TREC'te 1 metin train ve testte farklı etiketle geçiyor (havuzdan çıkarıldı); TREC kaba sınıflarda max/min dengesizliği ~15 → sınıf-dengeli seçim hipotezi için hammadde.
- Lisanslar Hub kartlarinda 'unknown'/beyansiz; ticari kullanim icin izin varsayilmamalidir.
- `.parquet` dosya sha256'si pyarrow surumune baglidir; tekrar uretilebilirlik icin `icerik_sha256` esas alinmalidir.
