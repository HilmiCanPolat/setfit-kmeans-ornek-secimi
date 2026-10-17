# -*- coding: utf-8 -*-
"""H22 D0+ (CPU, v1 VAL) — basamak4-plan.md §9 madde 1–2 + H22.md "Geliştirme protokolü"/G1.

Ne yapar: v1 verilerinde (sst2, cr, trec, agnews; v2 adları HARİÇ) var olan (seçim, val_accuracy) çiftlerini
toplar; her seçim için ön-kayıtlı 6 ölçüt ailesini hesaplar; ρ_R / ρ_KM (Spearman, (veri × kol) içinde z'lenip
havuzlanmış + veri başına + veri ortalaması), G1a/G1b/G1c, σ seçimi, §9 seçim kuralı (donan TEK ölçüt) ve M kuralı.

OKUNANLAR (yalnız): runs/<v1 koşum>/secim.json (havuz_idx), runs/<v1 koşum>/metrics.json (yalnız val_accuracy),
data/<v1>/pool.parquet (text, label), varyantlar/_ortak/cache/gomme_havuz_<v1>.npz, bu dizindeki ek gömme önbelleği.
OKUNMAYANLAR: test.parquet, val.parquet, preds_*, test_kilitli.json, preds_test_kilitli.csv, sonuclar/analiz_cache,
`-test` koşumları, v2 verileri. GPU kullanılmaz (CUDA_VISIBLE_DEVICES=""), iş parçacığı ≤ 2.

ÖN-KAYITLI YORUM (D0 sayısı görülmeden, kod yazılırken sabitlendi):
  Ölçütler (yön: büyük = iyi beklenir; sıra = §9 listesi, eşitlikte önce gelen kazanır):
   (i)   cov_σ     : Cov_σ(S_c; P_c) = mean_{x∈P_c} max_{t∈S_c} exp(−‖e_x−e_t‖²/(2σ²)); seçim düzeyi = |P_c| ağırlıklı
                     ortalama (= tüm aday evreni üzerinde sınıf-koşullu kapsama). P_c = ana_idx ∩ {y=c} (gomme.py 20k kuralı).
   (ii)  tipiklik  : seçilen üyelerin cos(e_t, μ_c) ortalaması; μ_c = P_c gömmelerinin L2-normalize ortalaması (tipik8 ölçeği).
   (iii) yayilim   : sınıf içi seçilen 8 üyenin ortalama çift L2 uzaklığı; sınıflar üzerinde ortalama.
   (iv)  marj      : marj(t) = cos(t, μ_y) − max_{c≠y} cos(t, μ_c), μ = R (ref_idx) sınıf merkezleri (H01/H08 tanımı); ortalama.
   (v)   neg_inertia: −(1/|P_c|) Σ_{x∈P_c} min_{t∈S_c} ‖e_x−e_t‖² (seçilen üyeler merkez; |P_c| ağırlıklı). Mevcut seçimlerde
                     koşum içi k-means inertia'sı rastgele kollarda tanımsız olduğundan karar ölçütü bu medoid-inertia'dır;
                     gerçek n_init inertia'sı (kmeans kolu, yeniden üretim) yalnız [KEŞİF].
   (vi)  bil_σ     : z(cov_σ) + z(yayilim); z, ρ için (veri × kol) içinde, G1c için veri içinde (tüm seçimler).
  ρ: Spearman; ölçüt ve val (veri × kol) içinde z'lenir (n ≥ 3 olan gruplar), aile içinde havuzlanır; tek yönlü p (greater).
  G1 (H22, üçü birlikte): G1a ρ_R ≥ 0.15 VE p < 0.05; G1b ρ_KM ≥ 0.10 VE p < 0.10; G1c TREC ve AG'de ort(kmeans) >
     ort(tipik8) VE ≥ 3/4 veride ort(kmeans) > ort(kcenter) (aynı ölçüt, yönlü). BİRİNCİL okuma = havuzlanmış ρ.
  σ (i ve vi için ayrı ayrı): G1'i geçen σ'lar arasında ρ_KM büyük olan; ikisi de geçer ve |Δρ_KM| < 0.03 → σ = 1.0.
  §9 kuralı: G1'i geçen ölçütler arasında ρ_KM (havuzlanmış) en yüksek TEK ölçüt donar; max − ρ_KM < 0.02 olanlar arasında
     listede önce gelen. Hiçbiri → H22 ÖLDÜ. M: donan ölçütün ρ_KM ≥ 0.20 → M = 32, değilse M = 8.
  DUYARLILIK (karar değil): §9 lafzi okuma = veri ortalaması ρ_R ≥ 0.15 VE ρ_KM ≥ 0.10 (p ve G1c yok), sıralama veri ort. ρ_KM.

Kullanım:
  python d0_olcut.py --gom-eksik                # (1) önbellek dışı seçilmiş havuz satırlarını CPU'da göm (yalnız agnews)
  python d0_olcut.py                            # (2) tam analiz → sonuclar/h22-d0.{md,json}
  python d0_olcut.py --veri trec --limit 3 --cikti-dizin <scratch>   # duman
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BU = Path(__file__).resolve().parent
WS = BU.parents[1]
sys.path.insert(0, str(WS / "varyantlar" / "_ortak"))
import gomme  # noqa: E402

VERILER = tuple(gomme.VERILER_V1)  # ("sst2", "cr", "trec", "agnews")
assert not (set(VERILER) & set(gomme.VERILER_V2))
AILE_R = ("baseline", "rastgele_taze", "vekil8", "vekil8min")
AILE_KM = ("kmeans", "kmeansrast", "typiclust", "kmeanstam", "kmeanstemiz")
CEZA = ("tipik8", "kcenter")
KOLLAR = AILE_R + AILE_KM + CEZA
SIGMALAR = (0.5, 1.0)
YASAK = ("test_kilitli.json", "preds_test_kilitli.csv", "test.parquet", "val.parquet", "preds_val.csv")
RE_RUN = re.compile(r"^(\d{8}-\d{6})_(" + "|".join(sorted(KOLLAR, key=len, reverse=True)) + r")_("
                    + "|".join(VERILER) + r")_s(\d+)$")
EK = BU / "cache"
OLCUTLER = [("i", "cov"), ("ii", "tipiklik"), ("iii", "yayilim"), ("iv", "marj"), ("v", "neg_inertia"), ("vi", "bil")]
SIGMALI = {"cov", "bil"}
ESIK = dict(rR=0.15, pR=0.05, rKM=0.10, pKM=0.10, esit_sigma=0.03, esit_olcut=0.02, M32=0.20)


def _oku_json(p):
    assert p.name not in YASAK, p
    return json.loads(p.read_text(encoding="utf-8"))


def _havuz(veri):
    h = pd.read_parquet(WS / "data" / veri / "pool.parquet", columns=["text", "label"]).reset_index(drop=True)
    h.attrs["veri"] = veri
    return h


# ---------------------------------------------------------------- toplama
def topla(veriler, limit=None):
    kayit = {}
    for d in sorted((WS / "runs").iterdir()):
        m = RE_RUN.match(d.name)
        if not m or m.group(3) not in veriler:
            continue
        kayit.setdefault((m.group(3), m.group(2), int(m.group(4))), []).append(d)
    ciftler, dislanan, tekrar = [], [], []
    sayac = {}
    for (veri, kol, seed), dl in sorted(kayit.items()):
        if limit is not None:
            sayac[(veri, kol)] = sayac.get((veri, kol), 0) + 1
            if sayac[(veri, kol)] > limit:
                continue
        gec = []
        for d in dl:
            mp, sp = d / "metrics.json", d / "secim.json"
            if not (mp.exists() and sp.exists()):
                dislanan.append([d.name, "metrics.json/secim.json yok"])
                continue
            met = _oku_json(mp)
            va = met.get("val_accuracy")
            if any(str(k).startswith("test_") for k in met):
                dislanan.append([d.name, "test_ anahtarlı metrics (kullanılmadı)"])
                continue
            if va is None or not np.isfinite(va) or int(met.get("hizli", 0) or 0) == 1 or met.get("n_shot") != 8:
                dislanan.append([d.name, "val yok/sonsuz, hizli=1 ya da n_shot≠8"])
                continue
            sec = _oku_json(sp)
            hi = [int(i) for i in sec["havuz_idx"]]
            C = int(sec["sinif_sayisi"])
            sb = sec.get("sinif_basina") or {}
            if len(hi) != 8 * C or len(set(hi)) != len(hi) or (sb and any(int(v) != 8 for v in sb.values())):
                dislanan.append([d.name, "8/sınıf değil ya da tekrarlı"])
                continue
            gec.append(dict(run=d.name, veri=veri, kol=kol, seed=seed, val=float(va), havuz_idx=hi,
                            etiketler=[int(e) for e in sec.get("etiketler", [])]))
        if not gec:
            continue
        if len(gec) > 1:
            tekrar.append(dict(anahtar=f"{kol}_{veri}_s{seed}", kosumlar=[g["run"] for g in gec],
                               secim_ayni=all(g["havuz_idx"] == gec[0]["havuz_idx"] for g in gec),
                               val=[g["val"] for g in gec], alinan=gec[-1]["run"]))
        ciftler.append(gec[-1])
    return ciftler, dislanan, tekrar


# ---------------------------------------------------------------- ek gömme (önbellek dışı seçilmiş satırlar)
def _ek_yol(veri):
    return EK / f"ek_gomme_{veri}.npz"


def eksik_idx(veri, ciftler):
    z = gomme.yukle(veri)
    return sorted({i for c in ciftler if c["veri"] == veri for i in c["havuz_idx"] if i not in z["konum"]})


def gom_eksik(veriler):
    ciftler, _, _ = topla(veriler)
    for veri in veriler:
        idx = eksik_idx(veri, ciftler)
        yol = _ek_yol(veri)
        if yol.exists():
            e = dict(np.load(yol))
            if str(e["pool_sha"]) == gomme.pool_sha(veri) and set(idx) <= set(int(i) for i in e["idx"]):
                print(f"[gom] {veri}: ek önbellek güncel ({len(e['idx'])})", flush=True)
                continue
        if not idx:
            print(f"[gom] {veri}: önbellek dışı seçilmiş satır yok", flush=True)
            continue
        import torch
        torch.set_num_threads(2)
        t0 = time.time()
        havuz = _havuz(veri)
        parca = []
        for b in range(0, len(idx), 128):
            parca.append(gomme._kodla(havuz.text.values[idx[b:b + 128]]))
            print(f"[gom] {veri}: {min(b + 128, len(idx))}/{len(idx)} ({time.time() - t0:.0f} s)", flush=True)
        EK.mkdir(parents=True, exist_ok=True)
        np.savez(yol, idx=np.array(idx, dtype=np.int64), emb=np.concatenate(parca).astype(np.float32),
                 pool_sha=np.array(gomme.pool_sha(veri)), model_rev=np.array(gomme.MODEL_REV),
                 cihaz=np.array("cpu"))
        print(f"[gom] {veri}: {len(idx)} satır CPU'da gömüldü ({time.time() - t0:.0f} s) → {yol}", flush=True)
        gomme._model_birak()


# ---------------------------------------------------------------- ölçütler
def _marj(E, y, M, siniflar):
    S = E @ M.T
    pos = np.array([siniflar.index(int(c)) for c in y])
    kendi = S[np.arange(len(y)), pos]
    S2 = S.copy()
    S2[np.arange(len(y)), pos] = -np.inf
    return kendi - S2.max(1)


def olcutler(veri, ciftler):
    havuz = _havuz(veri)
    y = havuz.label.values
    z = gomme.yukle(veri)
    ana = z["ana_idx"]
    siniflar = sorted(int(c) for c in np.unique(y))
    PC = {}
    for c in siniflar:
        P = ana[y[ana] == c]
        E = z["emb"][[z["konum"][int(i)] for i in P]].astype(np.float64)
        mu = E.mean(0)
        PC[c] = (E, (E * E).sum(1), mu / np.linalg.norm(mu))
    Mref, sir, _, _ = gomme.sinif_merkezleri(veri, havuz)
    Mref = Mref.astype(np.float64)
    ek = {}
    if _ek_yol(veri).exists():
        e = dict(np.load(_ek_yol(veri)))
        assert str(e["pool_sha"]) == gomme.pool_sha(veri)
        ek = {int(i): e["emb"][k] for k, i in enumerate(e["idx"])}
    satirlar = []
    for cf in ciftler:
        hi = np.array(cf["havuz_idx"])
        yh = y[hi]
        if cf["etiketler"]:
            assert list(yh) == cf["etiketler"], cf["run"]
        Es = np.stack([z["emb"][z["konum"][int(i)]] if int(i) in z["konum"] else ek[int(i)] for i in hi]).astype(np.float64)
        cov = {s: 0.0 for s in SIGMALAR}
        inert, wsum, typ, yay = 0.0, 0, [], []
        for c in siniflar:
            S = Es[yh == c]
            assert len(S) == 8, (cf["run"], c)
            E, sqE, mu = PC[c]
            d2 = np.maximum(sqE[:, None] + (S * S).sum(1)[None, :] - 2.0 * (E @ S.T), 0.0)
            dmin = d2.min(1)  # max_t exp(−d²/2σ²) = exp(−min_t d²/2σ²)
            w = len(E)
            for s in SIGMALAR:
                cov[s] += w * float(np.exp(-dmin / (2 * s * s)).mean())
            inert += w * float(dmin.mean())
            wsum += w
            typ += list(S @ mu)
            sq = (S * S).sum(1)
            D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * (S @ S.T), 0.0))
            yay.append(float(D[np.triu_indices(8, 1)].mean()))
        r = dict(run=cf["run"], veri=veri, kol=cf["kol"], seed=cf["seed"], val=cf["val"],
                 tipiklik=float(np.mean(typ)), yayilim=float(np.mean(yay)),
                 marj=float(_marj(Es, yh, Mref, sir).mean()), neg_inertia=-inert / wsum,
                 uzunluk=float(np.mean([len(str(t).split()) for t in havuz.text.values[hi]])),
                 n_ek_gomme=int(sum(int(i) not in z["konum"] for i in hi)))
        for s in SIGMALAR:
            r[f"cov_{s}"] = cov[s] / wsum
        satirlar.append(r)
    return satirlar


def _z(a):
    a = np.asarray(a, dtype=float)
    s = a.std(ddof=1) if len(a) > 1 else 0.0
    return (a - a.mean()) / s if s > 0 else np.full_like(a, np.nan)


def bilesik_ekle(df):
    for s in SIGMALAR:
        df[f"bil_{s}"] = np.nan
        df[f"bilG_{s}"] = np.nan
        for _, g in df.groupby(["veri", "kol"]):
            df.loc[g.index, f"bil_{s}"] = _z(g[f"cov_{s}"]) + _z(g["yayilim"])
        for _, g in df.groupby("veri"):
            df.loc[g.index, f"bilG_{s}"] = _z(g[f"cov_{s}"]) + _z(g["yayilim"])
    return df


def rho(df, col, aile, veri=None, ycol="val"):
    from scipy.stats import spearmanr
    xs, ys = [], []
    d = df[df.kol.isin(aile)]
    if veri is not None:
        d = d[d.veri == veri]
    for _, g in d.groupby(["veri", "kol"]):
        if len(g) < 3:
            continue
        xs.append(_z(g[col]))
        ys.append(_z(g[ycol]))
    if not xs:
        return dict(rho=None, p=None, n=0)
    x, yv = np.concatenate(xs), np.concatenate(ys)
    ok = np.isfinite(x) & np.isfinite(yv)
    if ok.sum() < 4:
        return dict(rho=None, p=None, n=int(ok.sum()))
    r, p = spearmanr(x[ok], yv[ok], alternative="greater")
    return dict(rho=float(r), p=float(p), n=int(ok.sum()))


def g1c(df, col):
    m = df.groupby(["veri", "kol"])[col].mean()
    tip = {v: (bool(m[(v, "kmeans")] > m[(v, "tipik8")]) if (v, "kmeans") in m and (v, "tipik8") in m else None)
           for v in ("trec", "agnews")}
    kc = {v: bool(m[(v, "kmeans")] > m[(v, "kcenter")]) for v in VERILER if (v, "kmeans") in m and (v, "kcenter") in m}
    tip_ok = all(t is True for t in tip.values())
    kc_ok = len(kc) >= 1 and sum(kc.values()) >= 3
    return dict(tipik8=tip, kcenter=kc, kcenter_sayi=f"{sum(kc.values())}/{len(kc)}", gecti=bool(tip_ok and kc_ok))


def degerlendir(df, veriler):
    """Her ölçüt (σ'lı olanlar her σ için) → ρ'lar, G1, duyarlılık bayrakları."""
    sonuc = {}
    adlar = []
    for kod, ad in OLCUTLER:
        adlar += [(kod, ad, f"{ad}_{s}", s) for s in SIGMALAR] if ad in SIGMALI else [(kod, ad, ad, None)]
    for kod, ad, col, s in adlar:
        gcol = f"bilG_{s}" if ad == "bil" else col
        R, K = rho(df, col, AILE_R), rho(df, col, AILE_KM)
        vb = {v: dict(rho_R=rho(df, col, AILE_R, v)["rho"], rho_KM=rho(df, col, AILE_KM, v)["rho"]) for v in veriler}
        ortR = [x["rho_R"] for x in vb.values() if x["rho_R"] is not None]
        ortK = [x["rho_KM"] for x in vb.values() if x["rho_KM"] is not None]
        c = g1c(df, gcol)
        g1a = R["rho"] is not None and R["rho"] >= ESIK["rR"] and R["p"] < ESIK["pR"]
        g1b = K["rho"] is not None and K["rho"] >= ESIK["rKM"] and K["p"] < ESIK["pKM"]
        oR = float(np.mean(ortR)) if ortR else None
        oK = float(np.mean(ortK)) if ortK else None
        sonuc[col] = dict(kod=kod, ad=ad, sigma=s, rho_R=R, rho_KM=K, veri_basina=vb, ort_rho_R=oR, ort_rho_KM=oK,
                          G1a=bool(g1a), G1b=bool(g1b), G1c=c, G1=bool(g1a and g1b and c["gecti"]),
                          lafzi=bool(oR is not None and oK is not None and oR >= ESIK["rR"] and oK >= ESIK["rKM"]))
    return sonuc


def kural(sonuc, gecti_anahtar="G1", rho_anahtar="KM_havuz"):
    def rkm(col):
        return sonuc[col]["rho_KM"]["rho"] if rho_anahtar == "KM_havuz" else sonuc[col]["ort_rho_KM"]

    adaylar, sigma_karar = [], {}
    for kod, ad in OLCUTLER:
        if ad in SIGMALI:
            g = [f"{ad}_{s}" for s in SIGMALAR if sonuc[f"{ad}_{s}"][gecti_anahtar]]
            if not g:
                sigma_karar[ad] = None
                continue
            if len(g) == 2:
                a, b = rkm(g[0]), rkm(g[1])
                sec = f"{ad}_1.0" if abs(a - b) < ESIK["esit_sigma"] else (g[0] if a > b else g[1])
            else:
                sec = g[0]
            sigma_karar[ad] = sonuc[sec]["sigma"]
            adaylar.append((kod, sec, rkm(sec)))
        elif sonuc[ad][gecti_anahtar]:
            adaylar.append((kod, ad, rkm(ad)))
    if not adaylar:
        return dict(donan=None, sigma=None, M=None, adaylar=[], sigma_karar=sigma_karar, hukum="H22 ÖLDÜ (CPU)")
    en = max(r for _, _, r in adaylar)
    esit = [a for a in adaylar if en - a[2] < ESIK["esit_olcut"]]
    donan = esit[0]  # OLCUTLER sırası korunduğu için listede önce gelen
    M = 32 if donan[2] >= ESIK["M32"] else 8
    return dict(donan=donan[1], kod=donan[0], sigma=sonuc[donan[1]]["sigma"], rho_KM=donan[2], M=M,
                adaylar=[list(a) for a in adaylar], esitlik_grubu=[a[1] for a in esit], sigma_karar=sigma_karar,
                hukum="G1 GEÇTİ — ölçüt dondu")


# ---------------------------------------------------------------- [KEŞİF] gerçek k-means inertia (kmeans kolu)
def kesif_inertia(df, veriler):
    import importlib.util
    sp = importlib.util.spec_from_file_location("km_d0", WS / "varyantlar" / "kmeans" / "secim.py")
    km = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(km)
    out, uyusmaz = [], []
    for veri in veriler:
        havuz = _havuz(veri)
        z = gomme.yukle(veri)
        for _, r in df[(df.veri == veri) & (df.kol == "kmeans")].iterrows():
            sec, _, ara = km._kmeans_sec(havuz, 8, int(r.seed), uye="merkez", don_ara=True)
            hi = _oku_json(WS / "runs" / r.run / "secim.json")["havuz_idx"]
            if [int(i) for i in sec] != [int(i) for i in hi]:
                uyusmaz.append(r.run)
            ins = []
            for c, a in ara.items():
                E = z["emb"][[z["konum"][int(i)] for i in a["alt"]]].astype(np.float64)
                lab = a["labels"]
                mer = np.stack([E[lab == j].mean(0) for j in range(8)])
                ins.append(float(((E - mer[lab]) ** 2).sum(1).mean()))
            out.append(dict(run=r.run, neg_ninit_inertia=-float(np.mean(ins))))
    return out, uyusmaz


# ---------------------------------------------------------------- rapor
def _f(x, d=3):
    return "—" if x is None else (f"{x:+.{d}f}" if isinstance(x, float) else str(x))


def _fp(p):
    return "—" if p is None else f"{p:.4f}"


def rapor(df, sonuc, karar, lafzi, kesif, meta, cikti):
    zaman = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    meta["zaman"] = zaman
    L = [f"# H22 D0+ — etiketsiz ölçüt geliştirme (v1 VAL, CPU) · {zaman}", "",
         "*Üreten: `varyantlar/h22/d0_olcut.py` (deney-yürütücü). Bağlayıcı tanım: `basamak4-plan.md` §9 madde 1–2 + "
         "`H22.md` Geliştirme protokolü/G1. Ön-kayıtlı yorum betiğin başlığında (D0 sayısı görülmeden sabitlendi). "
         "v1 test, v2 val/test, `preds_*`, `test_kilitli.json` okunmadı. Karar yorumu tahlilcinindir; aşağıdaki "
         "\"karar satırları\" kuralın mekanik çıktısıdır.*", "",
         f"- Veriler: {', '.join(meta['veriler'])} (§9 '5 veri' yazıyor; v1'de 4 veri var: `gomme.VERILER_V1`).",
         f"- Çift sayısı: {len(df)} · aile R n={meta['n_R']} · aile KM n={meta['n_KM']} · ceza kolları n={meta['n_ceza']}",
         f"- Dışlanan koşum: {len(meta['dislanan'])} · tekrarlı (kol,veri,seed): {len(meta['tekrar'])} "
         f"(en son koşum alındı; seçim aynı: {sum(t['secim_ayni'] for t in meta['tekrar'])}/{len(meta['tekrar'])})",
         f"- Önbellek dışı seçilmiş satır (CPU'da gömüldü): {int(df.n_ek_gomme.sum())}", "",
         "## A. KARAR SATIRLARI (ön-kayıtlı; mekanik)", "",
         "| ölçüt | σ | ρ_R havuz (p₁) | ρ_KM havuz (p₁) | G1a | G1b | G1c tipik8 TREC/AG | G1c kcenter | **G1** |",
         "|---|---|---|---|---|---|---|---|---|"]
    for col, s in sonuc.items():
        c = s["G1c"]
        tip = "/".join({True: "✓", False: "✗", None: "—"}[c["tipik8"].get(v)] for v in ("trec", "agnews"))
        L.append(f"| ({s['kod']}) {s['ad']} | {s['sigma'] if s['sigma'] else '—'} | {_f(s['rho_R']['rho'])} "
                 f"({_fp(s['rho_R']['p'])}) | {_f(s['rho_KM']['rho'])} ({_fp(s['rho_KM']['p'])}) | "
                 f"{'✓' if s['G1a'] else '✗'} | {'✓' if s['G1b'] else '✗'} | {tip} | {c['kcenter_sayi']} | "
                 f"**{'GEÇTİ' if s['G1'] else 'geçmedi'}** |")
    L += ["", f"Eşikler: G1a ρ_R ≥ {ESIK['rR']} VE p₁ < {ESIK['pR']}; G1b ρ_KM ≥ {ESIK['rKM']} VE p₁ < {ESIK['pKM']}; "
          "G1c TREC ve AG'de ort(kmeans) > ort(tipik8) VE ≥ 3/4 veride ort(kmeans) > ort(kcenter).", "",
          "**Mekanik sonuç (birincil okuma: havuzlanmış ρ + p + G1c):**",
          f"- σ kararı (i/vi): {karar['sigma_karar']}",
          f"- G1'i geçen adaylar (kod, ölçüt, ρ_KM): {karar['adaylar']}",
          f"- Eşitlik grubu (< {ESIK['esit_olcut']}): {karar.get('esitlik_grubu', [])}",
          f"- **HÜKÜM: {karar['hukum']}** · donan ölçüt = **{karar['donan']}** · σ = **{karar['sigma']}** · "
          f"M = **{karar['M']}** (ρ_KM ≥ {ESIK['M32']} → 32, değilse 8)", "",
          "**Duyarlılık — §9 lafzi okuma (karar değil):** veri ortalaması ρ_R ≥ 0.15 VE ρ_KM ≥ 0.10, p ve G1c yok.",
          f"- adaylar: {lafzi['adaylar']} · donan: {lafzi['donan']} · σ: {lafzi['sigma']} · M: {lafzi['M']} · "
          f"{lafzi['hukum']}",
          f"- Birincil ile aynı mı: **{'EVET' if (lafzi['donan'], lafzi['M']) == (karar['donan'], karar['M']) else 'HAYIR — tahlilci/şef yorumu gerekir'}**",
          "", "### Veri başına ρ (aile içi; (veri × kol) içinde z) ve veri ortalaması", "",
          "| ölçüt | " + " | ".join(f"{v} ρ_R / ρ_KM" for v in meta["veriler"]) + " | ort ρ_R | ort ρ_KM |",
          "|---|" + "---|" * (len(meta["veriler"]) + 2)]
    for col, s in sonuc.items():
        L.append(f"| ({s['kod']}) {col} | " + " | ".join(
            f"{_f(s['veri_basina'][v]['rho_R'], 2)} / {_f(s['veri_basina'][v]['rho_KM'], 2)}" for v in meta["veriler"])
            + f" | {_f(s['ort_rho_R'])} | {_f(s['ort_rho_KM'])} |")
    L += ["", "### Kol ortalamaları (G1c girdisi; yönlü ölçüt, büyük = iyi)", "",
          "| veri | kol | n | val | " + " | ".join(c for c in sonuc if not c.startswith("bil")) + " |",
          "|---|---|---|---|" + "---|" * len([c for c in sonuc if not c.startswith("bil")])]
    cols = [c for c in sonuc if not c.startswith("bil")]
    for (v, k), g in df.groupby(["veri", "kol"]):
        L.append(f"| {v} | {k} | {len(g)} | {g.val.mean():.4f} | " + " | ".join(f"{g[c].mean():.4f}" for c in cols) + " |")
    L += ["", "## B. [KEŞİF] SATIRLARI (betimsel; karar değil, ayar değil)", ""]
    for satir in kesif:
        L.append(f"- {satir}")
    L += ["", "## Dışlanan / tekrarlı koşumlar", ""]
    L += [f"- dışlandı: `{a}` — {b}" for a, b in meta["dislanan"]] or ["- yok"]
    L += [f"- tekrar: {t['anahtar']} {t['kosumlar']} seçim_aynı={t['secim_ayni']} val={t['val']} → {t['alinan']}"
          for t in meta["tekrar"]]
    cikti.mkdir(parents=True, exist_ok=True)
    (cikti / "h22-d0.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (cikti / "h22-d0.json").write_text(json.dumps(dict(meta=meta, esikler=ESIK, olcutler=sonuc, karar=karar,
                                                       duyarlilik_lafzi=lafzi, kesif=kesif,
                                                       secimler=df.to_dict(orient="records")),
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[d0] yazıldı: {cikti / 'h22-d0.md'} · {cikti / 'h22-d0.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", nargs="*", default=list(VERILER))
    ap.add_argument("--limit", type=int, default=None, help="duman: (veri, kol) başına en çok N seed")
    ap.add_argument("--gom-eksik", action="store_true")
    ap.add_argument("--kesif-inertia", type=int, default=1)
    ap.add_argument("--cikti-dizin", default=str(WS / "sonuclar"))
    a = ap.parse_args()
    veriler = [v for v in a.veri if v in VERILER]
    assert veriler and len(veriler) == len(a.veri), f"yalnız v1 verileri: {VERILER}"
    if a.gom_eksik:
        gom_eksik(veriler)
        return
    t0 = time.time()
    ciftler, dislanan, tekrar = topla(veriler, a.limit)
    print(f"[d0] {len(ciftler)} çift · dışlanan {len(dislanan)} · tekrar {len(tekrar)}", flush=True)
    for v in veriler:
        eks = eksik_idx(v, ciftler)
        if eks:
            ek = set(int(i) for i in np.load(_ek_yol(v))["idx"]) if _ek_yol(v).exists() else set()
            assert set(eks) <= ek, f"{v}: {len(set(eks) - ek)} seçilmiş satır gömülmemiş → önce --gom-eksik"
    satir = []
    for v in veriler:
        t1 = time.time()
        satir += olcutler(v, [c for c in ciftler if c["veri"] == v])
        print(f"[d0] {v}: ölçütler {time.time() - t1:.1f} s", flush=True)
    df = bilesik_ekle(pd.DataFrame(satir))
    sonuc = degerlendir(df, veriler)
    karar = kural(sonuc, "G1", "KM_havuz")
    lafzi = kural(sonuc, "lafzi", "KM_ort")
    kesif = []
    for s in SIGMALAR:
        for ad, aile in (("R", AILE_R), ("KM", AILE_KM)):
            r1 = rho(df, f"cov_{s}", aile, ycol="uzunluk")
            r2 = rho(df, "uzunluk", aile)
            kesif.append(f"[KEŞİF] Cov_{s} ↔ seçilen metin uzunluğu (kelime), aile {ad}: ρ = {_f(r1['rho'])} (n={r1['n']});"
                         f" uzunluk ↔ val ρ = {_f(r2['rho'])}")
    for ad, aile in (("R", AILE_R), ("KM", AILE_KM)):
        r = rho(df, "marj", aile)
        kesif.append(f"[KEŞİF] (B için) sınıflar arası marj ↔ val, aile {ad}: ρ = {_f(r['rho'])} (p₁ {_fp(r['p'])}, n={r['n']})"
                     " — H23 kartı açılış kararı kullanıcının (§7-6)")
    meta = dict(veriler=veriler, limit=a.limit, n_R=int(df.kol.isin(AILE_R).sum()), n_KM=int(df.kol.isin(AILE_KM).sum()),
                n_ceza=int(df.kol.isin(CEZA).sum()), dislanan=dislanan, tekrar=tekrar,
                betik_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                kollar={k: int((df.kol == k).sum()) for k in KOLLAR})
    if a.kesif_inertia:
        t1 = time.time()
        ki, uyusmaz = kesif_inertia(df, veriler)
        df = df.merge(pd.DataFrame(ki), on="run", how="left") if ki else df
        if ki:
            r = rho(df.dropna(subset=["neg_ninit_inertia"]), "neg_ninit_inertia", ("kmeans",))
            vb = {v: rho(df.dropna(subset=["neg_ninit_inertia"]), "neg_ninit_inertia", ("kmeans",), v)["rho"] for v in veriler}
            kesif.append(f"[KEŞİF] gerçek k-means (n_init=1) inertia, yeniden üretim, yalnız kmeans kolu: −inertia ↔ val "
                         f"ρ = {_f(r['rho'])} (p₁ {_fp(r['p'])}, n={r['n']}); veri başına {({k: _f(x, 2) for k, x in vb.items()})}; "
                         f"`sec_kmeans` yeniden üretimi uyuşmayan koşum {len(uyusmaz)}/{len(ki)} {uyusmaz[:5]} "
                         f"({time.time() - t1:.0f} s)")
    meta["sure_sn"] = round(time.time() - t0, 1)
    rapor(df, sonuc, karar, lafzi, kesif, meta, Path(a.cikti_dizin))
    print(f"[d0] HÜKÜM: {karar['hukum']} · donan {karar['donan']} σ={karar['sigma']} M={karar['M']} · "
          f"lafzi: {lafzi['donan']} M={lafzi['M']} · {meta['sure_sn']} s", flush=True)


if __name__ == "__main__":
    main()
