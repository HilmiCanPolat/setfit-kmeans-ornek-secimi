# SetFit k-means örnek seçimi — yeniden üretim paketi

Makale: **"Text Classification with SetFit and Eight Examples per Class: Are Examples Chosen by
Class-Conditional k-Means Better than Random Ones?"** — Hilmi Can POLAT, Ufuk ASIL (OSTİM Teknik Üniversitesi).

Bu depo makalenin kodunu, ön-kayıt kayıtlarını (`hipotezler/`, `kuyruk/*.beklenti.json`, `PREREG_MANIFEST.tsv`)
ve sonuç özetlerini (`sonuclar/`) içerir. Makale hakem değerlendirmesindedir; PDF'i yayımlandıktan sonra eklenecektir. Ham veri, koşum klasörleri (`runs/`), gömme önbellekleri, model
ağırlıkları ve kilitli test dosyaları **yoktur**; veri HF Hub'dan sabit commit'lerle `scripts/veri_hazirla*.py`
ile yeniden kurulur, bölmeler `data/*/splits.json` indeksleriyle doğrulanır.

Akış: veri hazırlama → koşum kuyrukları (`scripts/kuyruk_*_yaz.py`, `tools/kuyruk.py`) → kapılar
(`tools/beklenti_kontrol.py`, `tools/replikasyon_kapisi.py`) → val tahlilleri (`scripts/tahlil_*.py`) →
tek seferlik test açılış betikleri (`scripts/*test_ac*.py`). Ayrıntı, kurulum ve donanım (GTX 1650 + Kaggle T4,
vLLM 0.11.0): `README.md`.

Yayın öncesi yerel mutlak yollar yer tutucularla (`<WS>`, `~`) değiştirildi; ön-kayıt dosyalarının özgün
SHA-256'ları `PREREG_MANIFEST.tsv`'de, doğrulama: `python tools/restore_local_paths.py`.

Lisans: kod MIT (varsayılan; yazarlar değiştirebilir). Veri setlerinin lisansları: `data/data_manifest*.md`.
