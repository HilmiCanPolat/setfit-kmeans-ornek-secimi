#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
rakip_kos.py — K3 metrik köprüsü: SetFit (setfit==1.2.0, pinli repo rakip/setfit @6cb5556) resmî
az-örnek protokolünü (Tunstall ve ark. 2022; scripts/setfit/run_fewshot.py) çağırır ve
deney-sozlesmesi "Standart koşum sözleşmesi"ne göre {RUN_DIR}/metrics.json yazar.
Rakip koduna DOKUNMAZ: setfit yalnız import edilir.

Kullanım (deney Python'u ile):
  python scripts/rakip_kos.py --veri cr --seed 0 --n 8 --out {RUN_DIR}/metrics.json [--secim rastgele] [--hizli]

Çıktılar ({RUN_DIR} = --out'un klasörü):
  metrics.json          val_accuracy, val_macro_f1, egitim_sure_sn, cihaz, veri, n_shot, seed, max_vram_mb, alt_grup...
  secim.json            seçilen N×C örneğin havuz (pool.parquet satır) indeksleri + HF train indeksleri
  preds_val.csv         idx,label,pred,proba_0..proba_{C-1}  (idx = val.parquet satırı)
  progress.json         {"adim","loss","asama"} eğitim sırasında; sonda val_accuracy (kosum.py --kural okur)
  test_kilitli.json     test_accuracy — K5'e kadar KİLİTLİ; metrics.json'a ALINMAZ
  preds_test_kilitli.csv  test tahminleri (kilitli)

H21 (v2 Basamak 2, 2026-10-12): --govde {mpnet, minilm6, bge_small, e5_small, mminilm12} (pinli revizyon), gövdeye
özgü max_length (MAX_SEQ_GOVDE; mMiniLM 128), e5 için zorunlu "query: " öneki (--onek; metrics.json 'onek'),
--secim-kaynak (havuz_idx'i H19 secim.json'dan al; banking77 kmeans platform eşitlik bozması). Varsayılanlarla eski
davranış bit-bit aynı (regresyon: runs/*_regr_h21_mpnet_emotion_s0).

H26 (ikili veri doğrulayıcısı, 2026-10-16; hipotezler/H26.md "Uygulama notu"): VERILER_V3 = enron, amzcf, imdb
(data/<ad>/{pool,val,test}.parquet, alanlar text/label; data_manifest_v3; max_seq_length 256 = MAX_SEQ_GOVDE["mpnet"]).
metrics.json'a val_mcc (sklearn matthews_corrcoef, val tahminlerinden; amzcf birincil metriği) EKLENDİ. test_kilitli.json
DEĞİŞMEDİ (test MCC yalnız açılış-5 betiğinde preds_test_kilitli.csv'den). Seçim ve eğitim yolu değişmedi
(regresyon: sonuclar/h26-uygulama.md).

Seçim stratejisi tek bir kayıt defterinin arkasında (SECIMLER): varyantlar yeni fonksiyon ekler,
imza: f(havuz: DataFrame[text,label], n: int, seed: int) -> list[int] (havuz satır indeksleri).
Bu dosyada yalnız 'rastgele' (= rakip) uygulanır.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# HF önbelleği (KURULUM.md sapma notu: MAX_PATH) — kuyruk ortamı ayarlamasa da doğru önbellek
os.environ.setdefault("HF_HOME", os.path.join(os.path.expanduser("~"), "hf17"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_DISABLED", "true")

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

WS = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/paraphrase-mpnet-base-v2"
MODEL_REV = "6cc9279c672dc57f94445ef259b28a1b736fec8f"  # HF_HOME önbelleğindeki snapshot (refs/main)
# K4b tur 4 — H13: eğitilen gövde seçilebilir (varsayılan mpnet = eski davranış birebir). Seçim gömmesi DEĞİŞMEZ
# (varyantlar/_ortak/gomme.py MPNet önbelleği). all-MiniLM-L6-v2 2026-10-04 bir kez indirildi (HF_HOME, sabit rev).
MODELLER = {"mpnet": (MODEL, MODEL_REV),
            "minilm6": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")}
# v2 Basamak 2 — H21 (hipotezler/H21.md "Uygulama notu"; 2026-10-12): küçük/çok dilli gövdeler, pinli revizyon
# (HF_HOME önbelleğine bir kez indirildi; koşumda HF_HUB_OFFLINE=1). Seçim gömmesi yine MPNet önbelleği (değişmez).
MODELLER.update({
    "bge_small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),   # CLS havuzlama + Normalize (modelin ST yapılandırması); talimat öneki yok
    "e5_small": ("intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52"),      # mean havuzlama + Normalize; "query: " öneki ZORUNLU (model kartı)
    "mminilm12": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"),  # max_seq 128
})
# Gövdeye özgü kesme (H21): mpnet/minilm6 = 256 (eski davranış birebir); bge/e5 256 (v1 ile tutarlı); mMiniLM 128 (modelin max_seq_length sınırı)
MAX_SEQ_GOVDE = {"mpnet": 256, "minilm6": 256, "bge_small": 256, "e5_small": 256, "mminilm12": 128}
# Gövdeye özgü metin öneki (H21): yalnız e5 ("query: "); kontrastif çiftler, LogReg başı ve val/test çıkarımında aynı biçimde
ONEK_GOVDE = {"e5_small": "query: "}
VERILER_V1 = ("sst2", "cr", "trec", "agnews")
# v2 genişleme (2026-10-07; data_manifest_v2.md): veri DW/data/<ad>/{pool,val,test}.parquet; protokol v1 ile birebir.
VERILER_V2 = ("banking77", "clinc150", "dbpedia14", "emotion", "ng20", "ttc4900")
# v3 / H26 (2026-10-16; data_manifest_v3.md): ikili veriler; protokol v1/v2 ile birebir (kesme 256, metin `text`, etiket `label`).
VERILER_V3 = ("enron", "amzcf", "imdb")
VERILER = VERILER_V1 + VERILER_V2 + VERILER_V3
MAX_SEQ = 256  # v1 ile aynı kesme (run_fewshot.py max_seq_length=256); metrics.json'a yazılır


# ───────────────────────── seçim stratejileri ─────────────────────────
def sec_rastgele(havuz, n, seed):
    """RAKİP: SetFit resmî bölme üretimi — setfit.data.create_samples (create_fewshot_splits'in
    çağırdığı fonksiyon): her etiketten pandas .sample(n, random_state=seed). Sınıf-dengeli."""
    from setfit.data import create_samples
    sec = create_samples(havuz[["text", "label"]], n, seed)
    return [int(i) for i in sec.index]


SECIMLER = {"rastgele": sec_rastgele}


# K4b tur 1 — varyant seçimleri (kod: varyantlar/<ad>/secim.py; yalnız kayıt, protokol değişmez).
# İsteğe bağlı TANI (fonksiyon özniteliği) secim.json["tani"]'ye yazılır (H01 kartı uygulama notu).
def _varyant_secim(ad, dosya, fn):
    def f(havuz, n, seed):
        import importlib.util
        sp = importlib.util.spec_from_file_location(f"varyant_secim_{dosya}", WS / "varyantlar" / dosya / "secim.py")
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        g = getattr(m, fn)
        sonuc = g(havuz, n, seed)
        f.TANI = getattr(g, "TANI", None)
        return sonuc
    return f


SECIMLER.update({"temiz10": _varyant_secim("temiz10", "temiz10", "sec_temiz10"),
                 "temizrast10": _varyant_secim("temizrast10", "temiz10", "sec_temizrast10"),
                 "vekil8": _varyant_secim("vekil8", "vekil8", "sec_vekil8"),
                 "kmeans": _varyant_secim("kmeans", "kmeans", "sec_kmeans")})
# K4b tur 2 — H04 kmeansrast (varyantlar/kmeansrast), H06 vekil8min (varyantlar/vekil8); H05 temizrast10 yukarıda.
SECIMLER.update({"kmeansrast": _varyant_secim("kmeansrast", "kmeansrast", "sec_kmeansrast"),
                 "vekil8min": _varyant_secim("vekil8min", "vekil8", "sec_vekil8min")})
# K4b tur 3 — H09 belirsiz4, H08 kmeanstemiz, H10 tipik8 (H07 = temiz10 s10–19, yeni kod yok).
SECIMLER.update({"belirsiz4": _varyant_secim("belirsiz4", "belirsiz4", "sec_belirsiz4"),
                 "kmeanstemiz": _varyant_secim("kmeanstemiz", "kmeanstemiz", "sec_kmeanstemiz"),
                 "tipik8": _varyant_secim("tipik8", "tipik8", "sec_tipik8")})
# K4b tur 4–5 — H12 kmeansvret, H11 kmeanstam (H13 gövde: --govde; H15: --secim-seed; H14: --n mevcut).
SECIMLER.update({"kmeansvret": _varyant_secim("kmeansvret", "kmeansvret", "sec_kmeansvret"),
                 "kmeanstam": _varyant_secim("kmeanstam", "kmeanstam", "sec_kmeanstam")})
# K4b tur 6 (dış baseline, hakem M7; yalnız val) — H17 typiclust, H18 kcenter (yalnız kayıt; diğer kollar değişmez).
SECIMLER.update({"typiclust": _varyant_secim("typiclust", "typiclust", "sec_typiclust"),
                 "kcenter": _varyant_secim("kcenter", "kcenter", "sec_kcenter")})
# v2 H25 (2026-10-14; hipotezler/H25.md): sınıf-koşulsuz havuz düzeyi seçim, k = C·N, etiket seçimden SONRA okunur
# (yalnız kayıt; diğer kollar değişmez). "8/sınıf" denetimi bu iki varyantta "toplam C·N, tekrarsız"tır.
SECIMLER.update({"havuzkm": _varyant_secim("havuzkm", "havuzkm", "sec_havuzkm"),
                 "havuztc": _varyant_secim("havuztc", "havuztc", "sec_havuztc")})


# ───────────────────────── yardımcılar ─────────────────────────
def atomik_json(yol: Path, veri):
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, yol)


def ilerleme(rd: Path, **kw):
    try:
        atomik_json(rd / "progress.json", {**kw, "zaman": time.strftime("%Y-%m-%dT%H:%M:%S")})
    except OSError:
        pass


def tahmin(model, metinler, bs=16):
    import numpy as np
    proba = model.predict_proba(list(metinler), batch_size=bs, as_numpy=True, show_progress_bar=False)
    proba = np.asarray(proba, dtype=float)
    siniflar = np.asarray(model.model_head.classes_)
    pred = siniflar[proba.argmax(1)]
    return pred, proba, siniflar


def mcc(y, pred):
    """H26: Matthews korelasyon katsayısı (kartın tanımı: sklearn.metrics.matthews_corrcoef; ikili veride
    literatür metriği, Tunstall 2022 T2 Amazon CF). Tek sınıf tahmininde sklearn 0.0 döndürür (tanımsız payda)."""
    from sklearn.metrics import matthews_corrcoef
    return float(matthews_corrcoef(y, pred))


def _havuzlama(model):
    for m in model.model_body:
        if type(m).__name__ == "Pooling":
            pm = getattr(m, "pooling_mode", None)  # sentence-transformers 6.x
            if pm is None and hasattr(m, "get_pooling_mode_str"):
                pm = m.get_pooling_mode_str()
            return str(pm)
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri", required=True, choices=VERILER)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=8, help="sınıf başına örnek (N-shot)")
    p.add_argument("--out", required=True, help="{RUN_DIR}/metrics.json")
    p.add_argument("--secim", default="rastgele", choices=sorted(SECIMLER))
    p.add_argument("--hizli", action="store_true",
                   help="DUMAN: num_iterations=2, val/test ilk 200 satır. Tam koşum DEĞİLDİR.")
    p.add_argument("--yalniz-secim", action="store_true", help="yalnız secim.json yaz ve çık (eğitim yok)")
    p.add_argument("--cpu-izin", action="store_true", help="CUDA yoksa CPU'ya düşmeye izin ver (varsayılan: hata)")
    p.add_argument("--govde", default="mpnet", choices=sorted(MODELLER),
                   help="H13/H21: eğitilen SetFit gövdesi (varsayılan mpnet = eski davranış); seçim gömmesi değişmez")
    p.add_argument("--onek", action="store_true",
                   help="H21: gövdeye özgü metin öneki (yalnız e5_small: 'query: '); varsayılan kapalı, e5_small seçilince zorunlu açılır")
    p.add_argument("--secim-seed", type=int, default=None,
                   help="H15: seçim seed'i (varsayılan = --seed, eski davranış); eğitim --seed ile")
    p.add_argument("--secim-kaynak", default=None,
                   help="H21 (kural 0c): havuz_idx bu secim.json'dan alınır (H19 aynı seed'li koşum); seçim yine hesaplanıp kayda geçer")
    p.add_argument("--grad-ckpt", action="store_true",
                   help="gövdede gradyan checkpointing (yalnız bellek; matematik aynı) — GTX 1650 VRAM taşması için")
    p.add_argument("--body-lr", type=float, default=2e-5,
                   help="H13b: SetFit gövde öğrenme oranı (varsayılan 2e-5 = fiilî makale ayarı, eski davranış birebir)")
    a = p.parse_args()
    if a.secim_seed is None:
        a.secim_seed = a.seed
    if a.govde in ONEK_GOVDE:
        a.onek = True  # H21: e5 için zorunlu (model kartı)
    elif a.onek:
        p.error(f"--onek yalnız önek tanımlı gövdelerde geçerli: {sorted(ONEK_GOVDE)}")
    ONEK = ONEK_GOVDE[a.govde] if a.onek else None
    MAX_SEQ = MAX_SEQ_GOVDE[a.govde]

    out = Path(a.out).resolve()
    rd = out.parent
    rd.mkdir(parents=True, exist_ok=True)
    t_bas = time.time()
    ilerleme(rd, adim=0, asama="yukleme")

    import numpy as np
    import pandas as pd
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    import setfit
    from setfit import SetFitModel, Trainer, TrainingArguments

    # ── veri: eğitim örnekleri YALNIZ pool.parquet'ten
    dk = WS / "data" / a.veri
    havuz = pd.read_parquet(dk / "pool.parquet").reset_index(drop=True)
    havuz.attrs["veri"] = a.veri  # v2: seçim varyantları veri adını açık parametreden alır (gomme.veri_adi)
    val = pd.read_parquet(dk / "val.parquet").reset_index(drop=True)
    test = pd.read_parquet(dk / "test.parquet").reset_index(drop=True)
    if a.hizli:
        val, test = val.head(200), test.head(200)
    siniflar_havuz = sorted(int(x) for x in havuz["label"].unique())
    C = len(siniflar_havuz)

    # ── seçim (rakip = rastgele); seed'e bağlı
    t_sec = time.time()
    secilen = SECIMLER[a.secim](havuz, a.n, a.secim_seed)
    secim_sure = time.time() - t_sec
    kaynak_bilgi = None
    if a.secim_kaynak:
        # H21 (kural 0c): havuz_idx H19'un aynı seed'li koşumuyla BİREBİR olmalı. banking77 kmeans seçimi platforma bağlı
        # eşitlik bozma nedeniyle (kaggle/README.md: 2 üyeli kümelerde |ΔS| ≤ 5e-7) yerelde H19 (Kaggle) ile birebir
        # üretilemiyor → seçim yine yerelde hesaplanır (yol değişmez, kayda geçer), eğitimde H19 secim.json havuz_idx'i kullanılır.
        ky = Path(a.secim_kaynak)
        ky = ky if ky.is_absolute() else (WS / ky)
        ref = json.loads(ky.read_text(encoding="utf-8"))
        uyum = (ref.get("veri") == a.veri and int(ref.get("secim_seed", ref.get("seed"))) == a.secim_seed
                and int(ref.get("n_shot")) == a.n and ref.get("secim") == a.secim)
        if not uyum:
            print(f"[rakip_kos] HATA: --secim-kaynak uyumsuz (veri/secim_seed/n/secim): {ky}")
            return 96
        ref_idx = [int(i) for i in ref["havuz_idx"]]
        kaynak_bilgi = {"secim_kaynak": ky.resolve().relative_to(WS).as_posix() if ky.resolve().is_relative_to(WS) else ky.as_posix(),
                        "secim_yerel_birebir": ref_idx == [int(i) for i in secilen],
                        "secim_yerel_kesisim": len(set(ref_idx) & set(int(i) for i in secilen)),
                        "havuz_idx_yerel": [int(i) for i in secilen]}
        secilen = ref_idx
    tr = havuz.loc[secilen, ["text", "label"]]
    hf_idx = None
    try:
        sp = json.loads((dk / "splits.json").read_text(encoding="utf-8"))
        pti = sp.get("pool_train_idx")
        if pti and len(pti) == len(havuz):
            hf_idx = [int(pti[i]) for i in secilen]
    except Exception:
        pass
    atomik_json(rd / "secim.json", {
        "secim": a.secim, "veri": a.veri, "seed": a.seed, "secim_seed": a.secim_seed, "n_shot": a.n, "sinif_sayisi": C,
        "havuz_idx": secilen, "hf_train_idx": hf_idx,
        "etiketler": [int(x) for x in tr["label"]],
        "sinif_basina": {str(k): int(v) for k, v in tr["label"].value_counts().sort_index().items()},
        "not": "havuz_idx = data/<veri>/pool.parquet satır sırası; hf_train_idx = HF train satırı (splits.json pool_train_idx)",
        "secim_sure_sn": round(secim_sure, 3), "tani": getattr(SECIMLER[a.secim], "TANI", None),
        **(kaynak_bilgi or {})})
    print(f"[rakip_kos] veri={a.veri} seed={a.seed} secim_seed={a.secim_seed} secim={a.secim} n={a.n} govde={a.govde} C={C} → {len(secilen)} örnek; "
          f"ilk 5 havuz idx {secilen[:5]}")
    if a.yalniz_secim:
        return 0

    # ── cihaz (sessiz CPU düşüşü yok)
    if torch.cuda.is_available():
        cihaz = f"cuda:0 / {torch.cuda.get_device_name(0)}"
        torch.cuda.reset_peak_memory_stats()
    elif a.cpu_izin:
        cihaz = "cpu"
    else:
        print("[rakip_kos] HATA: CUDA yok (--cpu-izin verilmedi)")
        return 97

    # ── model + protokol (Tunstall 2022 §4.4; run_fewshot.py @v1.2.0)
    set_seed(a.seed)
    govde_ad, govde_rev = MODELLER[a.govde]
    model = SetFitModel.from_pretrained(govde_ad, revision=govde_rev)  # varsayılan baş: LogisticRegression
    model.model_body.max_seq_length = MAX_SEQ  # run_fewshot.py: model.model_body.max_seq_length = args.max_seq_length (256)
    if cihaz != "cpu":
        model.to("cuda")
    if a.grad_ckpt:
        # (H13: MiniLM = BertModel; aynı encoder.layer yolu.) MPNetModel HF gradient_checkpointing_enable()'ı desteklemiyor → her encoder katmanı elle sarılır.
        # Aktivasyonlar geri yayılımda yeniden hesaplanır; RNG korunur (dropout aynı) → yalnız bellek/süre değişir.
        # Yalnız gradyan açık + eğitim kipinde devrede; değerlendirme yolu değişmez. Rakip/kütüphane koduna dokunulmaz.
        from torch.utils.checkpoint import checkpoint

        def _sar(katman):
            asil = katman.forward

            def ileri(*args, **kw):
                if torch.is_grad_enabled() and katman.training:
                    return checkpoint(asil, *args, use_reentrant=False, preserve_rng_state=True, **kw)
                return asil(*args, **kw)
            katman.forward = ileri

        for katman in model.model_body[0].auto_model.encoder.layer:
            _sar(katman)
    targs = TrainingArguments(
        num_iterations=2 if a.hizli else 20,  # R=20 çift üretimi (CosineSimilarityLoss)
        num_epochs=1,
        batch_size=16,
        body_learning_rate=a.body_lr,         # varsayılan 2e-5 = fiilî makale ayarı (issue #208), bkz. KURULUM.md; H13b --body-lr
        max_length=MAX_SEQ,
        seed=a.seed,
        # performansı etkilemeyen ayarlar:
        report_to="none", save_strategy="no", logging_steps=10, show_progress_bar=False,
        output_dir=str(rd / "ckpt"),
    )

    son_loss = [None]

    class Ilerleme(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            loss = None
            for k, v in logs.items():  # transformers 5.x loglarda değerler string olabilir
                if "loss" in k and k != "train_loss":
                    try:
                        loss = float(v)
                        break
                    except (TypeError, ValueError):
                        pass
            d = {"adim": int(state.global_step), "max_adim": int(state.max_steps or 0), "asama": "govde"}
            if loss is not None:
                d["loss"] = loss
                son_loss[0] = loss  # H13b: yalnız kayıt (yakınsama göstergesi), eğitimi etkilemez
            ilerleme(rd, **d)

    if ONEK:  # H21 e5: önek SEÇİMDEN SONRA eklenir (seçim MPNet uzayında, öneksiz metinle); kontrastif çiftler + LogReg başı
        tr = tr.assign(text=ONEK + tr["text"].astype(str))
    egitim = Dataset.from_pandas(tr.reset_index(drop=True), preserve_index=False)
    trainer = Trainer(model=model, args=targs, train_dataset=egitim, callbacks=[Ilerleme()])
    t0 = time.time()
    trainer.train()
    if cihaz != "cpu":
        torch.cuda.synchronize()
    egitim_sure = time.time() - t0
    adim = int(trainer.st_trainer.state.global_step)
    vram_egitim = vram_egitim_res = 0.0
    if cihaz != "cpu":
        # GTX 1650 (4 GB, WDDM): ayrılan bellek fiziksel VRAM'i aşarsa sürücü paylaşımlı sistem belleğine
        # taşar ve çok yavaşlar → eğitim tepe değerini ayrı kaydet, önbelleği boşalt, değerlendirmeyi küçük batch'le yap
        vram_egitim = torch.cuda.max_memory_allocated() / 2**20
        vram_egitim_res = torch.cuda.max_memory_reserved() / 2**20
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    ilerleme(rd, adim=adim, asama="degerlendirme")

    # ── validation (seçim/karar metriği)
    t1 = time.time()
    def _girdi(s):  # H21 e5: val/test çıkarımında aynı önek; diğer gövdelerde metin birebir (eski yol)
        return (ONEK + s.astype(str)) if ONEK else s

    pv, prv, cls = tahmin(model, _girdi(val["text"]))
    yv = val["label"].to_numpy()
    val_acc = float((pv == yv).mean())
    from sklearn.metrics import f1_score
    val_f1 = float(f1_score(yv, pv, average="macro"))
    val_mcc = mcc(yv, pv)  # H26: amzcf birincil metriği (kart "Ana metrik"); diğer verilerde yalnız kayıt
    alt_grup = {f"sinif_{int(c)}": float((pv[yv == c] == c).mean()) for c in np.unique(yv)}
    dv = pd.DataFrame({"idx": np.arange(len(val)), "label": yv, "pred": pv})
    for j, c in enumerate(cls):
        dv[f"proba_{int(c)}"] = prv[:, j]
    dv.to_csv(rd / "preds_val.csv", index=False)

    # ── test: KİLİTLİ — ayrı dosya, metrics.json'a girmez
    pt, prt, _ = tahmin(model, _girdi(test["text"]))
    yt = test["label"].to_numpy()
    test_acc = float((pt == yt).mean())
    atomik_json(rd / "test_kilitli.json", {
        "_uyari": "K5'e kadar KİLİTLİ — karar/seçimde kullanılmaz; metrics.json'a alınmaz",
        "test_accuracy": test_acc, "test_macro_f1": float(f1_score(yt, pt, average="macro")),
        "n_test": int(len(test)), "veri": a.veri, "seed": a.seed, "hizli": bool(a.hizli)})
    dt = pd.DataFrame({"idx": np.arange(len(test)), "label": yt, "pred": pt})
    for j, c in enumerate(cls):
        dt[f"proba_{int(c)}"] = prt[:, j]
    dt.to_csv(rd / "preds_test_kilitli.csv", index=False)
    deg_sure = time.time() - t1

    vram_deg = (torch.cuda.max_memory_allocated() / 2**20) if cihaz != "cpu" else 0.0
    vram_deg_res = (torch.cuda.max_memory_reserved() / 2**20) if cihaz != "cpu" else 0.0
    vram, vram_res = max(vram_egitim, vram_deg), max(vram_egitim_res, vram_deg_res)
    metrics = {
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "val_mcc": val_mcc,
        "egitim_sure_sn": round(egitim_sure, 2),
        "degerlendirme_sure_sn": round(deg_sure, 2),
        "toplam_sure_sn": round(time.time() - t_bas, 2),
        "secim_sure_sn": round(secim_sure, 3),
        "cihaz": cihaz,
        "veri": a.veri,
        "secim": a.secim,
        "n_shot": a.n,
        "n_egitim": len(secilen),
        "n_val": int(len(val)),
        "seed": a.seed,
        "secim_seed": a.secim_seed,
        "govde": a.govde,
        "govde_model": govde_ad,
        "govde_rev": govde_rev,
        "govde_adim": adim,
        "body_lr": a.body_lr,
        "govde_son_loss": son_loss[0],
        "max_vram_mb": round(vram, 1),
        "max_vram_ayrilan_mb": round(vram_res, 1),
        "max_vram_egitim_mb": round(vram_egitim, 1),
        "max_vram_degerlendirme_mb": round(vram_deg, 1),
        "param_sayisi": int(sum(p.numel() for p in model.model_body.parameters())),
        # H21: gövde tanımının beyanı (önek / havuzlama / normalize) ve kural 0a çöküş göstergesi (yalnız kayıt)
        "onek": ONEK,
        "secim_kaynak": (kaynak_bilgi or {}).get("secim_kaynak"),
        "havuzlama": _havuzlama(model),
        "normalize": int(any(type(m).__name__ == "Normalize" for m in model.model_body)),
        "val_tek_sinif_orani": float(pd.Series(pv).value_counts(normalize=True).max()),
        "hizli": 1 if a.hizli else 0,
        "grad_ckpt": 1 if a.grad_ckpt else 0,
        "max_seq_length": MAX_SEQ,
        "sinif_sayisi": C,
        "num_iterations": targs.num_iterations,
        "setfit_surum": setfit.__version__,
        "alt_grup": alt_grup,
    }
    atomik_json(out, metrics)
    ilerleme(rd, adim=adim, asama="bitti", val_accuracy=val_acc)
    print(f"[rakip_kos] val_accuracy={val_acc:.4f} egitim={egitim_sure:.1f}s adim={adim} vram={vram:.0f}MB cihaz={cihaz}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
