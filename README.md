# SetFit k-means example selection — reproduction package

Code, pre-registration records and result summaries for the article

> **Text Classification with SetFit and Eight Examples per Class: Are Examples Chosen by Class-Conditional k-Means Better than Random Ones?**
> Hilmi Can POLAT, Ufuk ASIL — OSTİM Teknik Üniversitesi (Ostim Technical University), Ankara, Türkiye.

DOI: _to be added after the Zenodo release_ (see `CITATION.cff`).

The manuscript is under review; its PDF will be added after publication.

## Summary

With eight labelled examples per class, *which* examples are used can matter as much as how many.
SetFit evaluations normally sample them at random. This project compares, with SetFit training left
unchanged (setfit 1.2.0, `sentence-transformers/paraphrase-mpnet-base-v2`, official few-shot protocol):

| selection arm | idea | code |
|---|---|---|
| `baseline` (random) | `setfit.data.create_samples`, 8 per class | `scripts/rakip_kos.py` |
| `kmeans` | per class, k-means with k = 8 on the embeddings; keep the example nearest to each centroid | `varyantlar/kmeans/secim.py` |
| `typiclust` | class-conditional TypiClust | `varyantlar/typiclust/secim.py` |
| `kcenter` | class-conditional k-center (greedy) | `varyantlar/kcenter/secim.py` |

Further arms (ablations / killed hypotheses) live in `varyantlar/*/` with a `README.md` stating each
variant's single difference from its parent. Additional analyses: backbone transfer (H21, e.g.
`all-MiniLM-L6-v2`) and in-context learning with `Qwen/Qwen2.5-7B-Instruct-AWQ` served by vLLM 0.11.0 on Kaggle
(H24, `varyantlar/h24/`, `kaggle/h24_*`).

Datasets (13, all from the Hugging Face Hub at fixed commits; see `data/data_manifest*.md`):
SST-2, CR, TREC, AG News (development set); banking77, clinc150, DBpedia-14, emotion, 20 Newsgroups,
TTC4900 (Turkish) (main pre-registered evaluation, 20 seeds); Enron-Spam, Amazon Counterfactual (en), IMDB
(binary validation, H26).

Headline numbers are in the article and in `sonuclar/test-sonuclari*.md`.

## Pre-registration discipline

The work followed a strict pre-registration loop:

1. **Hypothesis card first.** Every hypothesis is written to `hipotezler/Hxx.md` *before* any of its runs,
   including the kill rule (= decision rule), the Holm family, the analysis code path and the seeds.
2. **Expectations before runs.** Each run queue gets `kuyruk/<queue>.beklenti.json` (sourced expected ranges for
   accuracy, run time, VRAM, …) written before the queue starts; `tools/beklenti_kontrol.py` checks every stage
   (1 = smoke, 2 = first seeds, 3 = full) and stops the queue on violation. Reports: `sonuclar/beklenti-*.md`.
3. **Validation only for decisions.** Runs write validation metrics to `metrics.json`; test predictions are
   written only to `*_kilitli*` (locked) files that no analysis script reads.
4. **Test opened once, by a pre-written script.** Each test opening (`scripts/k5_test_ac.py`,
   `scripts/v2_test_ac.py`, `v2_test_ac_h21.py`, `v2_test_ac_h24.py`, `v2_test_ac_h26.py`) first runs a
   determinism re-check (`hash-teyit`: re-runs must reproduce the locked prediction files byte for byte), then
   opens the lock with an `O_EXCL` lock file so that it can happen only once. Outputs:
   `sonuclar/test-sonuclari*.{md,json}`, `sonuclar/*hash-teyit*`. The lock files themselves are not
   published; which openings happened is recorded in those result files and in `orkestrasyon_durumu.md`.
5. **Replication gate.** The random baseline had to reproduce published SetFit numbers before any variant was run
   (`tools/replikasyon_kapisi.py`, `sonuclar/replikasyon*.md`).

`PREREG_MANIFEST.tsv` lists, for every hypothesis card and every expectation file, the original file
modification time (UTC), size and SHA-256. A handful of files contained absolute local paths of the author's
machine; these were replaced by placeholders before publication (`<WS>`, `~`, …). For them the manifest gives
both the original and the published hash, and

```bash
python tools/restore_local_paths.py        # -> "86/86 files match their pre-registration hash"
```

re-applies the inverse substitution in memory and verifies the original hash. The same tool verifies hashes that
scripts pin internally (e.g. `python tools/restore_local_paths.py data/data_manifest_v3.json <sha256>`).
Git history of this repository starts at publication time, so the manifest (not git) is the timestamp record.
`.gitattributes` (`* -text`) keeps every file byte-identical across platforms so these hashes stay valid.

## Repository layout

```
scripts/          data preparation, SetFit bridge (rakip_kos.py), queue writers, analyses (tahlil_*), test openers
varyantlar/       one folder per selection variant (secim.py + README.md); _ortak/ = shared embedding + audits;
                  h24/ = ICL runner (vLLM), demonstrations (indices only), prompt template, parser
kaggle/           Kaggle T4 runner, package builder, kernel templates and the kernels actually pushed
tools/            orchestration scripts: kuyruk.py (queue), kosum.py (run contract), beklenti_kontrol.py
                  (expectation gate), replikasyon_kapisi.py (replication gate), leaderboard.py,
                  restore_local_paths.py (hash verification)
hipotezler/       pre-registered hypothesis cards (H01–H26) and round plans — unchanged
kuyruk/           pre-registered expectation files per queue (*.beklenti.json)
sonuclar/         result summaries: test results, analyses (tahlil-*), expectation-gate reports, diagnostics,
                  leaderboards (CSV), replication reports; analiz_cache/ = JSON/TXT outputs of analysis scripts
data/             data manifests (sources, commits, hashes, licences) and splits.json index files — NO raw text
environment/      requirements (freeze + lock + Kaggle), local environment report, setup notes
rakip/KURULUM.md  pinned SetFit commit and protocol differences
konu.md/json      original task definition
orkestrasyon_durumu.md  orchestration log (chronological)
```

Most internal documentation, file names and comments are in Turkish (e.g. *secim* = selection,
*tahlil* = analysis, *kuyruk* = queue, *beklenti* = expectation, *hipotez* = hypothesis, *kilit* = lock,
*açılış* = (test) opening, *teyit* = confirmation).

## Installation

Local hardware used: Windows 10, NVIDIA GeForce GTX 1650 (4 GB), CUDA 12.4, Python 3.11.9.
Kaggle runs: NVIDIA Tesla T4 (2× available, one used per process), Python 3.13 image.

```bash
uv venv env/.venv -p 3.11
# exact environment (torch from the CUDA 12.4 index):
uv pip install --python env/.venv/Scripts/python.exe -r environment/requirements.lock \
    --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple
# environment/requirements-freeze.txt is the full `uv pip freeze` of the same venv
```

Key pins: torch 2.6.0+cu124, setfit 1.2.0, sentence-transformers 6.1.0, transformers 5.18.0, datasets 5.0.1,
scikit-learn 1.9.1, numpy 2.4.6, pandas 3.0.6. ICL (H24) on Kaggle: separate venv with `vllm==0.11.0`
(`varyantlar/h24/motor_adaylari.json`, pinned choice in `varyantlar/h24/motor_secimi.json`).

Environment variables used by every run:

```bash
export HF_HOME=~/hf17          # short path; Windows MAX_PATH issue, see environment/KURULUM.md
export HF_HUB_OFFLINE=1        # after the one-off download
export PYTHONIOENCODING=utf-8 NO_COLOR=1
```

Optional: clone the pinned SetFit sources for reference (the library itself comes from pip):
`git clone https://github.com/huggingface/setfit rakip/setfit && git -C rakip/setfit checkout 6cb5556359ca558c6321e34986cf0b37320042af`.

## Reproduction

All commands are run from the repository root with the venv Python. `<RUN_DIR>` is a fresh folder under `runs/`.

1. **Data** (downloads from the HF Hub at fixed commits, rebuilds `data/<name>/{pool,val,test}.parquet` and checks
   them against `splits.json` / manifest hashes):
   ```bash
   HF_HUB_OFFLINE=0 python scripts/veri_hazirla.py      # sst2, cr, trec, agnews
   HF_HUB_OFFLINE=0 python scripts/veri_hazirla_v2.py   # banking77, clinc150, dbpedia14, emotion, ng20, ttc4900
   HF_HUB_OFFLINE=0 python scripts/veri_hazirla_v3.py   # enron, amzcf, imdb (commits in data/h26_indirme.json)
   ```
   Embedding caches used by the selection variants are rebuilt with `python scripts/gomme_kur_v2.py --veri <names>
   --out <RUN_DIR>/metrics.json` (`varyantlar/_ortak/gomme.py`).
2. **Single run** (one dataset × selection × seed):
   ```bash
   python scripts/rakip_kos.py --veri emotion --seed 0 --n 8 --secim kmeans --out <RUN_DIR>/metrics.json
   ```
   Writes `metrics.json` (validation), `secim.json` (selected pool indices), `preds_val.csv`, and locked test files.
3. **Queues** — the `scripts/kuyruk_*_yaz.py` writers create `kuyruk/<queue>.jsonl` from the hypothesis cards;
   run them with the queue runner, which applies the expectation gate after each stage:
   ```bash
   python tools/kuyruk.py --kok . kos <queue> --kademeli
   python tools/beklenti_kontrol.py --kok . --kuyruk <queue> --asama 3 --beklenti kuyruk/<queue>.beklenti.json
   ```
   Kaggle queues (banking77, clinc150, H24 ICL): see `kaggle/README.md` (`paket_hazirla.py` → `yukle.py` →
   `kaggle kernels push` → `cek.py`). You need your own Kaggle account; dataset/kernel slugs must be adapted.
4. **Gates and validation analyses** — `tools/replikasyon_kapisi.py` (baseline vs. literature),
   `scripts/kapi_birlesik.py` (multi-queue expectation gate), `scripts/tahlil_*.py`, `scripts/icl_analiz.py`.
5. **Test openings** (only after the corresponding cards are frozen): `python scripts/v2_test_ac.py hash-teyit`,
   then a dry run `python scripts/v2_test_ac.py ac --kuru`, then `python scripts/v2_test_ac.py ac --onay "<approval note>"
   [card-specific open parameters]` (likewise `k5_test_ac.py`, `v2_test_ac_h21.py`,
   `v2_test_ac_h24.py`, `v2_test_ac_h26.py`). Each opener refuses to run twice and pins the hashes of the cards
   and analysis code it depends on.

Run directories (`runs/`), raw data, embedding caches, model weights and locked test files are **not** included
(size, data licences, and the one-shot test discipline). Everything needed to regenerate them is.

Runtime reference: a SetFit run takes ~1–6 min on the GTX 1650 depending on dataset and class count; the full
study comprised about 2,070 run directories across the local GPU and Kaggle T4 sessions.

## Data licences

No dataset text is redistributed here; only row indices (`splits.json`) and selected indices
(`varyantlar/h24/demolar/*.json`). Licences differ per dataset (several Hub cards state none or "unknown";
DBpedia-14 is CC BY-SA 3.0 / GFDL, clinc150 CC BY 3.0, Amazon Counterfactual CC BY-SA 4.0, IMDB "other").
See the "Lisans ve etik" sections of `data/data_manifest*.md` and cite the original dataset papers.

## Licence

Code: MIT (`LICENSE`). This default was chosen at packaging time and may be changed by the authors before the
public release. Result summaries and documentation may additionally be released under CC BY 4.0 on Zenodo.

## Citation

See `CITATION.cff` (GitHub "Cite this repository").
