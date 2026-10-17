# Ortam Kurulumu — 1.7 SetFit örnek seçimi

**Hesaplama hedefi:** A — bu makine, GPU (kullanıcı seçimi 2026-10-03).
Ölçüm: `env/ortam-yerel.md` (Windows 10, Python 3.11.9, GTX 1650 4096 MB, sürücü 560.70, RAM 7.8 GB, disk 31.5 GB boş).

## Sıfırdan kurulum (PowerShell, proje kökünden)
```powershell
# ön koşul (2026-10-03'te kullanıcı onayıyla kuruldu)
winget install --id Python.Python.3.11 -e --scope user
winget install --id astral-sh.uv -e
winget install --id Git.Git -e

$WS = "deney_workspace/1-7-which-8-examples-sample-selection-strategies-for"
uv venv "$WS/env/.venv" -p 3.11
uv pip install --python "$WS/env/.venv/Scripts/python.exe" torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$WS/env/.venv/Scripts/python.exe" "setfit==1.2.0" datasets scikit-learn pandas
# birebir yeniden kurulum:
uv pip install --python "$WS/env/.venv/Scripts/python.exe" -r "$WS/env/requirements.lock" --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
```

## Ortam değişkenleri (her koşumda)
```powershell
$env:HF_HOME = "~\hf17"     # bkz. sapma notu
$env:PYTHONIOENCODING = "utf-8"
$env:NO_COLOR = "1"
```

## Doğrulama
```
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
→ 2.6.0+cu124 12.4 True NVIDIA GeForce GTX 1650
```
Duman (2026-10-03): `SetFitModel.from_pretrained("sentence-transformers/paraphrase-mpnet-base-v2")`, 16 örnek,
batch 16, 1 epoch → eğitim 10.5 sn, cihaz `cuda:0`, en yüksek VRAM 2104 MB. setfit 1.2.0 `Trainer`/`TrainingArguments`
API'si sentence-transformers 6.1.0 + transformers 5.18.0 ile çalışıyor.

## Pinli ana sürümler (`requirements.lock`, 65 paket)
torch 2.6.0+cu124 · setfit 1.2.0 · sentence-transformers 6.1.0 · transformers 5.18.0 · datasets 5.0.1 ·
scikit-learn 1.9.1 · numpy 2.4.6

## Sapma notu — HF önbelleği WS dışında
`hesaplama-hedefi.md` §4.5 önbelleği `WS/data/hf_cache` ister. Workspace yolu uzun olduğu için
`huggingface_hub` snapshot dosyası Windows MAX_PATH (260) sınırını aştı (`FileNotFoundError ... config_sentence_transformers.json`).
Dizin bağlantısı (junction) işe yaramadı (hub gerçek yolu çözüyor). Çözüm: önbellek kısa, projeye ayrılmış
`~\hf17` klasöründe (kişisel `~/.cache/huggingface` ile karışmaz). Boyut K2'de ölçülür.
Alternatif: yönetici olarak `LongPathsEnabled=1` (registry) — uygulanmadı.

## Yazım araçları (makale hattı için, 2026-10-03)
tectonic 0.17.0 (`%LOCALAPPDATA%\Programs\tectonic`, kullanıcı PATH'inde) · PyMuPDF 1.28.2 (sistem Python, --user) ·
Antigravity IDE 2.5.5 (winget). `yazim_araclari.py denetle` → rc=0.

## İkinci gövde — H13 (2026-10-04, deney-yürütücü)
`sentence-transformers/all-MiniLM-L6-v2` @ **`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`** (HfApi main sha, indirme anı)
bir kez çevrimiçi indirildi (`HF_HUB_OFFLINE=0` yalnız bu adımda; `HF_HOME=~\hf17`; onnx/openvino/tf/pytorch_model.bin
hariç, `model.safetensors` 90.9 MB). setfit/sentence-transformers yükleme yolu `revision`'ı config aramasına taşımadığı için
çevrimdışı yüklemede `refs/main` gerekir → `hub/models--sentence-transformers--all-MiniLM-L6-v2/refs/main` = aynı hash
(elle yazıldı; snapshot_download(revision="main")'in yazacağıyla özdeş). Köprü: `scripts/rakip_kos.py --govde minilm6`
(`MODELLER` sözlüğünde pinli rev; `metrics.json` → `govde`, `govde_model`, `govde_rev`). CPU yükleme testi (HF_HUB_OFFLINE=1):
BertModel, 6 katman, `param_sayisi` 22 713 216, Pooling mean + Normalize; grad-ckpt yolu `auto_model.encoder.layer` geçerli.
