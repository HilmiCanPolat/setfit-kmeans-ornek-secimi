# Veri Manifesti v3 — Enron Spam / Amazon Counterfactual-EN / IMDB (H26)

`scripts/veri_hazirla_v3.py` tarafindan uretildi; her sayi betigin ciktisidir (elle duzenlemeyin). v1/v2 verileri etkilenmez.

```
HF_HOME=~\hf17 HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 NO_COLOR=1 env\.venv\Scripts\python.exe scripts\veri_hazirla_v3.py
```
Tarih: 2026-10-16T00:43:07+03:00 · makine DESKTOP-8JQSS5K (Windows-10-10.0.19045-SP0) · Python 3.11.9 · datasets 5.0.1 · huggingface_hub 1.33.0 · pandas 3.0.6 · pyarrow 25.0.1 · sklearn 1.9.1 · numpy 2.4.6
Kart `hipotezler/H26.md` sha256 `2c9d98f463183ccfc88d3b18dc144e792157854c0410c64994850c9e1180f9d3` · indirme kaydi `data/h26_indirme.json` sha256 `5dadb69bad19e5227cc1507948d6d5ebf663a95594d88b5324402fd34af224d3` · betik sha256 `3bb4f6e537609cda6a338dfa8207cbc885fb721f96b8ec694661d64bcddfef78`
seed=1234 · val: resmi val yok -> train'den sinif-katmanli seed=1234, n_val=min(1000, floor(0.1*n_aday)) · test: resmi test; > 5000 ise seed=1234 sinif-katmanli 5000 (etiket yalniz katmanlama icin) · normalizasyon: lowercase + \s+ -> ' ' + strip
**Test kilidi:** test yalniz metin (normalize kesisim) + satir sayisi + dosya hash icin okundu; test etiket dagilimi, test uzunluk istatistigi, train/test etiket karsilastirmasi HESAPLANMADI.

## Kaynak ve butunluk
| ad | HF id | revision | aile | ham dosya | boyut (B) | sha256 (olculen) | git blob sha1 (olculen) | resmi ref |
|---|---|---|---|---|---|---|---|---|
| enron | `SetFit/enron_spam` | `1916f66c89d52221ae33eb57d44498b4f3a5df22` | H26 Aile 7 (karar) | train.jsonl | 101069043 | `b846cf15bcad7676c37ea3535622e39e6bff5c9c004f634513e4f9c2951e5f02` | `d045e4bcf751ca863e44da4cd6605f5775758e39` | cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI |
| enron | `SetFit/enron_spam` | `1916f66c89d52221ae33eb57d44498b4f3a5df22` | H26 Aile 7 (karar) | test.jsonl | 6273613 | `f07a4cca7bfc1d845d4ff59650e69a0ad31d9b5c0409ddad088219f7fc32bb52` | `b2f29f19d3cdfb9414258a21eeb429b863b7d785` | cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI |
| amzcf | `SetFit/amazon_counterfactual_en` | `bb7e3bd207c48e2c4046f0c16107beda80c91342` | H26 Aile 7 (karar) | train.jsonl | 814811 | `bbbf41050834d7ca88a9edc47f9035e06d0b72b9bf81263e84ea4c9af7b84860` | `89b3d51c04d061106bbe2266c0c8ae31a8363a95` | cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI |
| amzcf | `SetFit/amazon_counterfactual_en` | `bb7e3bd207c48e2c4046f0c16107beda80c91342` | H26 Aile 7 (karar) | test.jsonl | 815592 | `4a8d0d50f925f984a9ae51a42e913178387825bd50cf36372077cfacb1d7b3aa` | `d45b391c038e712b8a53291e019a2cac8ca65e86` | cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI |
| imdb | `stanfordnlp/imdb` | `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` | S-D ek veri, KAPISIZ (cipasiz; replikasyon kapisi yok) | plain_text/train-00000-of-00001.parquet | 20979968 | `db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c` | `44485fa36409cccb4ee2a6d1786cb71522b7833a` | cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI |
| imdb | `stanfordnlp/imdb` | `e6281661ce1c48d982bc483cf8a173c1bbeb5d31` | S-D ek veri, KAPISIZ (cipasiz; replikasyon kapisi yok) | plain_text/test-00000-of-00001.parquet | 20470363 | `b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da` | `625f16e70b62177fb56a4cca3bda5e6b5fd1c1c1` | cevrimdisi: Hub agaci okunamadi, eslestirme YAPILMADI |

| ad | dosya | satir | sha256 (dosya) | icerik_sha256 | boyut |
|---|---|---|---|---|---|
| enron | `data/enron/pool.parquet` | 27156 | `8760f68956b7f4abf8614ae2e170f1e0214ae9918982878d68fa954b7635eff9` | `16be3021a86d149279675ebbaa72c05a03a034eec85102e83844d3734e5431db` | 23515795 |
| enron | `data/enron/val.parquet` | 1000 | `cd816dbb7b9ee026c121a9a6cc1c32e221dc7d63dc72ffb1e4cf92ec9c21ef25` | `c999540e3e3c20672c6794a2f2b92d858e28e43e96a9b2142c10bece077b7715` | 1121778 |
| enron | `data/enron/test.parquet` | 2000 | `fcc7e8e7fec5747eb60b4d5891b9f54952ce807fe7c024fc3874b433ae27016d` | `62c4f2d8d54cd30677cb9e69d5f19d5f8366d5b751e196650a70ce6eedcd0158` | 1744061 |
| enron | `data/enron/splits.json` | — | `642e36f4130d7628713629b5ef5917a6d9b8e7d54611a2c0156b797d6569373c` | — | — |
| amzcf | `data/amzcf/pool.parquet` | 4497 | `6bab7e34bc87da9422a2f0ea3d02b75141d25ab206473e44f1163896096dad50` | `b27c10145d0e384834e40a02ea48ea9016bf78578b48797456a78da54d2aee31` | 315330 |
| amzcf | `data/amzcf/val.parquet` | 499 | `b49a665598f1af67fc8f6b8c981294ef8568b425886994b358195947fc9cbbc3` | `5f830323420f85d24bc0c14f85e50205a82b439ebb2b5f663f13bc8e96a3b5fc` | 37667 |
| amzcf | `data/amzcf/test.parquet` | 5000 | `9b5d332ea7bff94d6a9cc22b01b8848e316d2ea6f481ce797446b38c919fffea` | `57654c0e914ca34ec55c48cc54f434ef64492e39f6cca5214923ad496d5dbefa` | 350442 |
| amzcf | `data/amzcf/splits.json` | — | `188838208a1fdb1150421441dba2c399b9800127ec267116e53e65ed18ab2e39` | — | — |
| imdb | `data/imdb/pool.parquet` | 23781 | `925d038b4dabb58ea98fff5716167eff2e1489447a83e55b8b43c5362299aa55` | `de080d5d81a5cf87f3bc4b0bbbf1f665fd126b4db0674a4f4c88e8b503648ca4` | 19573854 |
| imdb | `data/imdb/val.parquet` | 1000 | `21c85b4ba9933ff0cc7987a86cf9980d17a6c0c68dbdbbbf69812eec37301ace` | `f1784bc8e19eea91dfa06764395d8d000abc79b81302705f21d97cb959d7c40c` | 866208 |
| imdb | `data/imdb/test.parquet` | 5000 | `951fbba3f4162867607079427efae1addfb9868667a20ab6480a897400e08921` | `4e8c7871cbfc295da29667a417b09cf85de67c6b4139519293eccb42ad35d380` | 4079593 |
| imdb | `data/imdb/splits.json` | — | `a5cab0f50641cb8770adaaf93db1877951019530f9ba7dc83750cdfbbc3ff07d` | — | — |

## Split
| ad | ham train | ham test | aday (temiz train) | havuz | val | test (kullanilan / tam) | val kaynagi |
|---|---|---|---|---|---|---|---|
| enron | 31716 | 2000 | 28156 | 27156 | 1000 | 2000 / 2000 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*28156))=1000 (aday = bos-olmayan, normalize-tekil, TAM testle cakismayan train) |
| amzcf | 5000 | 5000 | 4996 | 4497 | 499 | 5000 / 5000 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*4996))=499 (aday = bos-olmayan, normalize-tekil, TAM testle cakismayan train) |
| imdb | 25000 | 25000 | 24781 | 23781 | 1000 | 5000 / 25000 | train'den sinif-katmanli ayrildi: seed=1234, n_val=min(1000, floor(0.1*24781))=1000 (aday = bos-olmayan, normalize-tekil, TAM testle cakismayan train) |

- enron: havuz 27156 > 20000 → aday evreni 20000 (np.random.RandomState(1234).choice(len(havuz), 20000, replace=False), sirali (gomme.py ana_idx; n_havuz > 20000 dali)); aday sinif sayimlari {0: 10318, 1: 9682}; idx sha256 `32f5e693e063c2dd6a70a4c5831a84a771b9ca5c3473b6059c56a24778e56e9e`.
- imdb: test 25000 > 5000 → sklearn train_test_split(stratify=label, random_state=1234) -- etiket yalniz katmanlama; havuz temizligi TAM teste gore.
- imdb: havuz 23781 > 20000 → aday evreni 20000 (np.random.RandomState(1234).choice(len(havuz), 20000, replace=False), sirali (gomme.py ana_idx; n_havuz > 20000 dali)); aday sinif sayimlari {0: 9975, 1: 10025}; idx sha256 `3b8e8380fbd3d048555b3b481970441627797038a5e41da6c44c6cc5bd52a9a0`.
- Havuz boylari v1+v2 ve birbirinden farkli: True (onceki: {'agnews': 118839, 'banking77': 8993, 'clinc150': 14998, 'cr': 3051, 'dbpedia14': 558999, 'emotion': 15956, 'ng20': 9957, 'sst2': 6909, 'trec': 4833, 'ttc4900': 3268}).

## Dagilim (yalniz havuz ve val; test dagilimi kilit geregi hesaplanmadi)
### enron — etiketler {0: 'ham', 1: 'spam'}; ham train {0: 15553, 1: 16163}
| bolunme | 0:ham | 1:spam | azinlik payi | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|
| pool | 14083 | 13073 | 0.4814 | 1.077 | 302.77 / 153.0 / 941.0 / 34912 |
| val | 519 | 481 | 0.4810 | 1.079 | 396.85 / 171.0 / 940.6 / 45450 |

### amzcf — etiketler {0: 'not-counterfactual', 1: 'counterfactual'}; ham train {0: 4473, 1: 527}
| bolunme | 0:not-counterfactual | 1:counterfactual | azinlik payi | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|
| pool | 4023 | 474 | 0.1054 | 8.487 | 19.6 / 17.0 / 41.0 / 88 |
| val | 446 | 53 | 0.1062 | 8.415 | 19.85 / 16.0 / 41.0 / 92 |

### imdb — etiketler {0: 'neg', 1: 'pos'}; ham train {0: 12500, 1: 12500}
| bolunme | 0:neg | 1:pos | azinlik payi | max/min | kelime ort / medyan / p95 / max |
|---|---|---|---|---|---|
| pool | 11839 | 11942 | 0.4978 | 1.009 | 233.85 / 174.0 / 598.0 / 2470 |
| val | 498 | 502 | 0.4980 | 1.008 | 237.24 / 173.5 / 603.3 / 1186 |

## Sizinti denetimi (normalize tam esleme; yalniz metin)
| ad | ham train∩test (satir / benz.) | gevsek train∩test (bilgi) | train ici yinelenen satir (grup) | train ici etiket catismali metin | bos (train) | test ici yinelenen / bos (dokunulmadi) | message_id train∩test (bilgi) |
|---|---|---|---|---|---|---|---|
| enron | 397 / 372 | 402 | 3187 (2995) | 0 | 51 | 19 / 0 | 0 |
| amzcf | 4 / 2 | 4 | 2 (1) | 0 | 0 | 1 / 0 | — |
| imdb | 123 / 123 | 123 | 96 (92) | 0 | 0 | 199 / 0 | — |

| ad | cikarilan: bos | train ici yinelenen | test ile cakisan | val ile cakisan | son: havuz∩test (kull./tam) | havuz∩val | val∩test (kull./tam) | gevsek havuz∩test / val∩test (bilgi) |
|---|---|---|---|---|---|---|---|---|
| enron | 51 | 3137 | 372 | 0 | 0/0 | 0 | 0/0 | 5 / 0 |
| amzcf | 0 | 2 | 2 | 0 | 0/0 | 0 | 0/0 | 0 / 0 |
| imdb | 0 | 96 | 123 | 0 | 0/0 | 0 | 0/0 | 0 / 0 |

Bolme turu: resmi train/test (HF); e-posta/cumle/yorum duzeyi. Indeksler `data/<ad>/splits.json` → `cikarilan`. Gevsek esleme (yalniz [0-9a-z]) bilgi amaclidir; ondan satir cikarilmadi.

## Lisans ve etik
- **enron** (`SetFit/enron_spam`, kart lisansi None): HF kartinda lisans beyani yok (h26_indirme.json kart_lisans=null). Kullanici karari 2026-10-15: yalniz arastirma amacli; veri pakete konmaz, beyan edilir. Kaynak: Enron-Spam (Metsis vd. 2006). E-postalarda kisi adi/e-posta adresi gecebilir; ek anonimlestirme yapilmadi.
- **amzcf** (`SetFit/amazon_counterfactual_en`, kart lisansi None): HF kartinda lisans beyani yok (h26_indirme.json kart_lisans=null); kaynak depo (amazon-science/amazon-multilingual-counterfactual-dataset) CC BY-SA 4.0 -- kullanici karari 2026-10-15 ile kabul (cevrimdisi; depo lisansi bu betikte yeniden teyit edilmedi). Atif: O'Neill vd. 2021.
- **imdb** (`stanfordnlp/imdb`, kart lisansi ['other']): HF karti 'other' (h26_indirme.json). Kullanici karari 2026-10-15: yalniz arastirma amacli; veri pakete konmaz, beyan edilir. Atif: Maas vd. 2011.

## Literaturle uyum
| ad | kaynak | train lit / HF | test lit / HF | sinif lit / train |
|---|---|---|---|---|
| enron | SetFit/enron_spam (Tunstall vd. 2022 T2/T6; Metsis vd. 2006) | 31716 / 31716 | 2000 / 2000 | 2 / 2 |
| amzcf | SetFit/amazon_counterfactual_en (O'Neill vd. 2021; Tunstall vd. 2022 T2) | 5000 / 5000 | 5000 / 5000 | 2 / 2 |
| imdb | Maas vd. 2011 (ACL), Large Movie Review Dataset | 25000 / 25000 | 25000 / 25000 | 2 / 2 |

## Gomme onbellegi
KURULMADI (GPU yasak; kart sirasi: kuyruk h26-g0). Komut: `python varyantlar/_ortak/gomme.py enron amzcf imdb  (ya da scripts/gomme_kur_v2.py --veri enron,amzcf,imdb)`. Beklenen: `varyantlar/_ortak/cache/gomme_havuz_enron.npz`, `varyantlar/_ortak/cache/gomme_havuz_amzcf.npz`, `varyantlar/_ortak/cache/gomme_havuz_imdb.npz`. Anahtar = pool.parquet sha256 (yukarida) + model rev 6cc9279.

## Belirsizlikler
- Ham dosya hash'leri cevrimdisi resmi degerle eslestirilemedi (onbellek blob dizini bos; Hub agaci okunmadi). Olculen sha256 kayitlidir; gerekirse tek seferlik cevrimici `HfApi.list_repo_tree(revision=<sha>)` ile teyit edilir.
- Metin uzunlugu: enron ve imdb uzun metinlerdir; koşumda 256 token kesme uygulanir (kart).
- `.parquet` sha256'si pyarrow surumune baglidir; tekrar uretilebilirlik icin `icerik_sha256` esastir.
