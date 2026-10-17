"""tur4b (H13) teşhis — yalnız CPU, val; test OKUNMAZ.
(1) Dondurulmuş gövde + LogisticRegression (SetFit varsayılan baş), aynı havuz_idx (runs/*minilm_*_s1x/secim.json), MiniLM vs MPNet.
(2) grad-ckpt eşdeğerliği (MiniLM/BertLayer): tek batch gradyan farkı + 40 adımlık SetFit eğitimi ckpt açık/kapalı (sst2 s10 rastgele) → val acc.
Kullanım: CUDA_VISIBLE_DEVICES=-1 HF_HUB_OFFLINE=1 python scripts/teshis_tur4b.py [donuk|ckpt|hepsi]
"""
import sys, json, glob, os
from pathlib import Path
import numpy as np, pandas as pd, torch
torch.set_num_threads(4)
WS = Path(__file__).resolve().parents[1]
R = WS / "runs"
MOD = {"mpnet": ("sentence-transformers/paraphrase-mpnet-base-v2", "6cc9279c672dc57f94445ef259b28a1b736fec8f"),
       "minilm6": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")}
CIKTI = WS / "sonuclar" / "analiz_cache" / "teshis_tur4b.json"


def secimler(veri, kol, seedler):
    out = {}
    for s in seedler:
        d = [x for x in glob.glob(str(R / f"*_minilm_{kol}_{veri}_s{s}")) if "_onucus_" not in x and "_duman_" not in x]
        out[s] = json.load(open(Path(sorted(d)[-1]) / "secim.json", encoding="utf-8"))["havuz_idx"]
    return out


def donuk():
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    sonuc = {}
    for veri in ["sst2", "cr"]:
        havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
        val = pd.read_parquet(WS / "data" / veri / "val.parquet").reset_index(drop=True)
        yv = val["label"].to_numpy()
        sec = {k: secimler(veri, k, range(10, 20)) for k in ["rastgele", "kmeans"]}
        tum = sorted({i for k in sec for s in sec[k] for i in sec[k][s]})
        for g, (ad, rev) in MOD.items():
            m = SentenceTransformer(ad, revision=rev, device="cpu"); m.max_seq_length = 256
            Ev = m.encode(list(val["text"]), batch_size=32, show_progress_bar=False)
            Ep = dict(zip(tum, m.encode(list(havuz.loc[tum, "text"]), batch_size=32, show_progress_bar=False)))
            del m
            nv = float(np.linalg.norm(Ev, axis=1).mean())
            for k in sec:
                acc, accn, accC = [], [], []
                for s, idx in sec[k].items():
                    X = np.stack([Ep[i] for i in idx]); y = havuz.loc[idx, "label"].to_numpy()
                    acc.append(float((LogisticRegression().fit(X, y).predict(Ev) == yv).mean()))
                    nrm = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
                    accn.append(float((LogisticRegression().fit(nrm(X), y).predict(nrm(Ev)) == yv).mean()))
                    accC.append(float((LogisticRegression(C=100).fit(nrm(X), y).predict(nrm(Ev)) == yv).mean()))
                sonuc[f"{veri}/{g}/{k}"] = {"logreg_varsayilan": acc, "logreg_l2norm": accn, "logreg_l2norm_C100": accC,
                                          "ort": float(np.mean(acc)), "ort_l2norm": float(np.mean(accn)), "ort_C100": float(np.mean(accC)),
                                          "val_norm_ort": nv}
                print(veri, g, k, "donuk LogReg ort %.4f (s10 %.4f s11 %.4f) | l2norm %.4f | l2norm C100 %.4f | ||e|| %.2f" % (
                    np.mean(acc), acc[0], acc[1], np.mean(accn), np.mean(accC), nv), flush=True)
    return sonuc


def ckpt():
    from setfit import SetFitModel, Trainer, TrainingArguments
    from transformers import set_seed
    from datasets import Dataset
    from torch.utils.checkpoint import checkpoint
    veri, s = "sst2", 10
    havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
    val = pd.read_parquet(WS / "data" / veri / "val.parquet").reset_index(drop=True)
    idx = secimler(veri, "rastgele", [s])[s]
    tr = havuz.loc[idx, ["text", "label"]].reset_index(drop=True)

    def sar(model):
        for katman in model.model_body[0].auto_model.encoder.layer:
            asil = katman.forward

            def ileri(*a, _asil=asil, _k=katman, **kw):
                if torch.is_grad_enabled() and _k.training:
                    return checkpoint(_asil, *a, use_reentrant=False, preserve_rng_state=True, **kw)
                return _asil(*a, **kw)
            katman.forward = ileri

    sonuc = {}
    # (a) tek batch gradyan
    grads = {}
    for ck in [0, 1]:
        set_seed(s)
        m = SetFitModel.from_pretrained(*MOD["minilm6"][:1], revision=MOD["minilm6"][1], device="cpu"); m.model_body.max_seq_length = 256
        if ck: sar(m)
        body = m.model_body; body.train()
        f = body.tokenize(list(tr["text"]))
        torch.manual_seed(0)
        e = body(f)["sentence_embedding"]
        loss = (e[:8] * e[8:]).sum(1).mean()
        loss.backward()
        grads[ck] = torch.cat([p.grad.flatten() for p in body.parameters() if p.grad is not None])
        sonuc[f"loss_ckpt{ck}"] = float(loss)
    sonuc["grad_max_mutlak_fark"] = float((grads[0] - grads[1]).abs().max())
    sonuc["grad_norm"] = float(grads[0].norm())
    print("tek batch: loss", sonuc["loss_ckpt0"], sonuc["loss_ckpt1"], "grad max|fark|", sonuc["grad_max_mutlak_fark"], "||g||", sonuc["grad_norm"], flush=True)
    # (b) 40 adım eğitim
    for ck in [0, 1]:
        set_seed(s)
        m = SetFitModel.from_pretrained(MOD["minilm6"][0], revision=MOD["minilm6"][1], device="cpu"); m.model_body.max_seq_length = 256
        if ck: sar(m)
        targs = TrainingArguments(num_iterations=20, num_epochs=1, batch_size=16, body_learning_rate=2e-5, max_length=256,
                                  seed=s, report_to="none", save_strategy="no", logging_steps=10, show_progress_bar=False,
                                  output_dir=str(WS / "sonuclar" / "analiz_cache" / "_teshis_ckpt"))
        t = Trainer(model=m, args=targs, train_dataset=Dataset.from_pandas(tr, preserve_index=False))
        t.train()
        pv = np.asarray(m.predict(list(val["text"]), batch_size=32, as_numpy=True, show_progress_bar=False))
        acc = float((pv == val["label"].to_numpy()).mean())
        sonuc[f"cpu40_val_acc_ckpt{ck}"] = acc
        print("CPU 40 adım ckpt", ck, "val_acc %.4f" % acc, flush=True)
        del m, t
    return sonuc


if __name__ == "__main__":
    mod = sys.argv[1] if len(sys.argv) > 1 else "hepsi"
    eski = json.loads(CIKTI.read_text(encoding="utf-8")) if CIKTI.exists() else {}
    if mod in ("donuk", "hepsi"): eski["donuk"] = donuk()
    if mod in ("ckpt", "hepsi"): eski["ckpt"] = ckpt()
    CIKTI.write_text(json.dumps(eski, indent=1, ensure_ascii=False), encoding="utf-8")
