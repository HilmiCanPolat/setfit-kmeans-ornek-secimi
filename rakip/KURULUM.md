# Rakip Kurulumu — SetFit (rastgele N=8 seçim) · K3

## Pin (R1)
| Kalem | Değer |
|---|---|
| Resmî depo | https://github.com/huggingface/setfit → `rakip/setfit/` |
| Commit | `6cb5556359ca558c6321e34986cf0b37320042af` (etiket `v1.2.0`, "Release v1.2.0", 2026-09-04) |
| Çalışan kütüphane | `env/.venv` içindeki pip `setfit==1.2.0` (`setfit.__version__` = `1.2.0`) |
| Pip ↔ commit denetimi | `rakip/setfit/src/setfit/**/*.py` (22 dosya) ile `site-packages/setfit/**/*.py` (22 dosya) satır sonu normalize sha256 ile karşılaştırıldı: **22/22 özdeş**, eksik/fazla dosya yok (2026-10-03) |
| Model | `sentence-transformers/paraphrase-mpnet-base-v2`, revision `6cc9279c672dc57f94445ef259b28a1b736fec8f` (rakip_kos.py'de sabit), 109 486 464 parametre |
| Bağımlılıklar | değişiklik yok — `env/requirements.lock` (torch 2.6.0+cu124, sentence-transformers 6.1.0, transformers 5.18.0, datasets 5.0.1, scikit-learn 1.9.1) |
| Rakip koduna yama | YOK (`YAMALAR.md` gerekmedi). Köprü setfit'i yalnız import eder. |

```powershell
$WS = "deney_workspace/1-7-which-8-examples-sample-selection-strategies-for"
git clone https://github.com/huggingface/setfit "$WS/rakip/setfit"
git -C "$WS/rakip/setfit" checkout 6cb5556359ca558c6321e34986cf0b37320042af
# kütüphane env/KURULUM.md'deki gibi pip'ten (setfit==1.2.0); pip==commit denetimi yukarıda
$env:HF_HOME="~\hf17"; $env:PYTHONIOENCODING="utf-8"
& "$WS/env/.venv/Scripts/python.exe" "$WS/scripts/rakip_kos.py" --veri cr --seed 0 --n 8 --out "<RUN_DIR>/metrics.json"
```

## Köprü — `scripts/rakip_kos.py`
- Seçim: `SECIMLER["rastgele"]` = `setfit.data.create_samples(havuz, 8, seed)` — resmî `create_fewshot_splits`'in
  (run_fewshot.py → `load_data_splits`) kullandığı fonksiyon: her etiketten `pandas.sample(8, random_state=seed)`.
  Seed bağlılığı doğrulandı: SST-2 s0∩s1 = 0/16 ortak örnek, TREC s0∩s1 = 2/48; aynı seed aynı küme.
  Varyantlar `SECIMLER`'e `f(havuz, n, seed) -> havuz satır indeksleri` imzalı fonksiyon ekler, `--secim <ad>`.
- Eğitim örnekleri yalnız `data/<veri>/pool.parquet`; karar metriği `val.parquet` → `metrics.json:val_accuracy`.
  Test → yalnız `{RUN_DIR}/test_kilitli.json` + `preds_test_kilitli.csv`.
- Ek çıktılar: `secim.json` (havuz_idx + hf_train_idx), `preds_val.csv` (idx,label,pred,proba_*), `progress.json`
  (her 10 adımda `adim/loss`, sonda `val_accuracy`).

## Protokol farkları (R3)
| Ayar | Makale (Tunstall 2022) / resmî betik | Bizim | Gerekçe / etki |
|---|---|---|---|
| Gövde lr | metin 1e-3; `run_fewshot.py` `--lr`'yi gövdeye geçirmiyor → fiilen trainer varsayılanı **2e-5** (issue #208) | `body_learning_rate=2e-5` | Yayımlanmış sayıları üreten fiilî ayar (çıpa §4). 1e-3 denenmedi. |
| Çift sayısı | `num_iterations=20` (R=20) → örnek×2×20 çift | `num_iterations=20` | setfit 1.x varsayılanı `None` → `sampling_strategy="oversampling"`; makaleyi üretmek için açıkça verildi. SST-2/CR 40 adım, AG News 80, TREC 120. |
| Epoch | gövde 1 | `num_epochs=1` | 1.x varsayılanı `(1,16)`; ikinci değer yalnız diferansiyellenebilir başta kullanılır (LogReg'de etkisiz). |
| Batch | 16 | `batch_size=16` | 1.x varsayılanı `(16,2)`; ikinci değer LogReg'de etkisiz. |
| Maks. uzunluk | `model.model_body.max_seq_length = 256` | aynısı + `TrainingArguments(max_length=256)` | 1.x'te `max_length` yalnız diferansiyellenebilir başa gider; gövde için betikteki atama birebir kopyalandı. |
| Baş | LogisticRegression (sklearn varsayılanı) | aynı (`SetFitModel.from_pretrained` varsayılanı) | — |
| Eğitim seed'i | `SetFitTrainer` varsayılanı **42** her bölmede sabit; yalnız bölme seed'i 0..9 | bölme seed'i = eğitim seed'i = s | Görev tanımı `seed=s`; seed varyansı haritası için seçim+eğitim birlikte değişir (Pauli 2023 de tekrar başına farklı). Ortalama üzerinde etkisi beklenmez, std'ye eğitim gürültüsü dahil (literatür std'si de bölme+eğitimi içerir). |
| API | `SetFitTrainer(... num_iterations=...)` (eski imza) | `Trainer` + `TrainingArguments` (1.x) | Aynı ContrastiveDataset/CosineSimilarityLoss yolu. |
| Değerlendirme | test (tam) | val (karar) + test (kilitli) | Test kilidi (M4). Literatür test raporlar → kapı val'de 1.5× tolerans (çıpa §3). |
| Eğitim havuzu | tam HF train | `pool.parquet` (train − val − yinelenen − test çakışanı) | CR 3051/3394, AG News 118839/120000; N=8 seçimde etkisi ihmal edilebilir beklenir. |
| Warmup / AMP | `warmup_proportion=0.1`, AMP yok | aynı (varsayılan) | — |
| Performansı etkilemeyen | — | `report_to="none"`, `save_strategy="no"`, `logging_steps=10`, değerlendirme batch 16 | GTX 1650'de batch 64 değerlendirme AG News'te VRAM'i paylaşımlı belleğe taşırdı (ayrılan 4988 MB, değerlendirme 237 s → batch 16 ile 78 s; val_accuracy değişmedi: 0.847). |
| Gradyan checkpointing (k3-baseline-v3'ten itibaren) | yok | `--grad-ckpt`: MPNet'in 12 encoder katmanı elle `torch.utils.checkpoint` ile sarılır (`use_reentrant=False`, `preserve_rng_state=True`; yalnız eğitimde). `MPNetModel` HF `gradient_checkpointing_enable()`'ı desteklemiyor. | Uzun metin seçildiğinde eğitim VRAM'i 4 GB'ı aşıp WDDM paylaşımlı belleğe taşıyordu (agnews s1: 4375 MB, eğitim 313 s; k3-baseline-v2 aşama 2 İHLAL). **Denklik testi:** agnews s0 val 0.847 / macro-F1 0.84483 ve s1 val 0.850 / macro-F1 0.84853 checkpointing'li ve checkpointing'siz BİREBİR aynı; eğitim VRAM 3311→2125 ve 4375→2132 MB; eğitim süresi s0 76→103 s, s1 313→128 s. Matematik değişmez; yalnız bellek/süre. |
| HF hub erişimi | — | Koşumlar `HF_HUB_OFFLINE=1` ile (model `~\hf17` önbelleğinde, sabit revizyon) | Ağ kopması (`httpx.RemoteProtocolError`) bir test koşumunu model yüklemede düşürdü; sonuca etkisi yok. |

## Duman (aşama 1, foreground, tam protokol, seed 0) — 2026-10-03, GTX 1650 4 GB
| Run | val_accuracy | eğitim (s) | toplam damga (s) | tepe VRAM ayrılmış/allocated (MB) | adım |
|---|---|---|---|---|---|
| `20261003-154157_duman_sst2_s0` | 0.8911 (çoğunluk 0.509) | 25.5 | 62.4 | 2780 / 2476 | 40 |
| `20261003-154326_duman_trec_s0` | 0.7724 (çoğunluk 0.231) | 42.0 | 68.1 | 2536 / 2110 | 120 |
| `20261003-155115_duman_agnews_s0` | 0.8470 (çoğunluk 0.25) | 75.9 | 176.0 | 3764 / 3311 | 80 |
AG News aynı seed ile iki kez koşuldu (değerlendirme batch 64 → 16): val_accuracy iki koşumda da 0.847 → aynı seed tekrarlanabilir.

## Süre
Tahmin: koşum başına ~1 dk (SST-2, CR, TREC) / ~3 dk (AG News) → 4 veri seti × 1 seed ≈ 6 dk.
Kuyruk `k3-baseline`: 8 (aşama 2) + 40 (aşama 3) = 48 koşum ≈ 75–80 dk GPU. Gerçek toplam kuyruk bitince buraya yazılır.

## v2 genişleme (2026-10-07) — 6 yeni veri, protokol v1 ile birebir
- Kod (geriye uyumlu): `scripts/rakip_kos.py --veri` + {banking77, clinc150, dbpedia14, emotion, ng20, ttc4900} (veri `data/<ad>/`);
  `havuz.attrs["veri"]` açık parametre; `metrics.json`'a `max_seq_length`=256 (v1 ile aynı kesme), `sinif_sayisi`, `num_iterations`.
  `varyantlar/_ortak/gomme.py`: `veri_adi()` (attrs → v1+v2 uzunluk eşlemesi), havuz > 20000 olan her veri 20k aday evreni
  (dbpedia14 idx sha256 manifestle aynı `9c9b1d21…`); `varyantlar/kmeans/secim.py::_veri_adi` buna devreder.
  Regresyon: v1 4 veri × {rastgele,kmeans,typiclust,kcenter} s10 `--yalniz-secim` → 16/16 havuz_idx ve tani birebir.
- Duman (foreground, `--hizli --grad-ckpt`, s0; runs/*_duman2_*): eğitim adımı/süre/VRAM tepe (ayrılan) →
  emotion 12 adım 10 s 2.3 GB · banking77 154 adım 109 s 2.4 GB · clinc150 300 adım 126 s 2.3 GB · dbpedia14 28 adım 53 s 2.4 GB ·
  ng20 40 adım 190 s 2.8 GB (≈4.7 s/adım, 256 token) · ttc4900 14 adım 68 s 2.8 GB. Hepsi rc=0, test_ anahtarı yok.
- Tam koşum tahmini (adım ×10, değerlendirme satır oranıyla): emotion ~2 dk · banking77 ~19 dk · clinc150 ~22 dk · dbpedia14 ~11 dk ·
  ng20 ~35 dk · ttc4900 ~12 dk → seed başına ~100 dk. Kuyruk `v2-rakip`: 6 duman + 12 ön-uçuş + 120 tam = 138 satır ≈ 37 GPU-sa.
