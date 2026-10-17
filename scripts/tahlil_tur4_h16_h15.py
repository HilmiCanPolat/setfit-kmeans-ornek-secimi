"""Tur 4 kapanış tahlili: H16 (vekil8 taze-seed, tur4d) + H15 (varyans ayrıştırması, tur4e).
Ön-kayıtlı karar kuralları kartlardaki gibi birebir. Yalnız val; test dosyaları (preds_test_kilitli.csv,
test_kilitli.json, test.parquet) OKUNMAZ. GPU kullanılmaz.
Çıktı: sonuclar/analiz_cache/tahlil_tur4_h16_h15.json + stdout."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json, glob, itertools, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]; R = WS / "runs"
S1 = list(range(10, 20)); S0 = list(range(10))
VERI = ["sst2", "cr", "trec", "agnews"]
R20_DONUK = {"sst2": 0.8858, "cr": 0.8901, "trec": 0.7838, "agnews": 0.8290}
OUT = {}


def jl(p): return json.load(open(p, encoding="utf-8"))


def run(var, s):
    d = [Path(x) for x in glob.glob(str(R / f"*_{var}_s{s}")) if os.path.basename(x).split("_", 1)[1] == f"{var}_s{s}"]
    ok = []
    for x in d:
        if not (x / "metrics.json").exists(): continue
        dn = x / ".done"
        if dn.exists() and jl(dn).get("rc") not in (0, None): continue
        ok.append(x)
    assert ok, (var, s)
    return sorted(ok)[-1]


def met(p): return jl(p / "metrics.json")
def acc(var, seeds): return np.array([met(run(var, s))["val_accuracy"] for s in seeds])


def wil(d):
    nz = d[np.abs(d) > 1e-12]
    return float(stats.wilcoxon(nz).pvalue) if len(nz) else 1.0


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); cur = 0
    for k, i in enumerate(o): cur = max(cur, min(1, (m - k) * ps[i])); adj[i] = cur
    return adj


def ece(p, bins=15):
    df = pd.read_csv(p / "preds_val.csv")
    pc = df[[c for c in df.columns if c.startswith("proba_")]].to_numpy()
    conf = pc.max(1); a = (df.pred.to_numpy() == df.label.to_numpy()).astype(float)
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(a[m].mean() - conf[m].mean())
    return e


def j(o):
    if isinstance(o, dict): return {str(k): j(x) for k, x in o.items()}
    if isinstance(o, (list, tuple)): return [j(x) for x in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    return o


# ================================ H16 ================================
print("══ H16 vekil8 s10–19 ↔ K0 rastgele_taze s10–19")
esik = jl(WS / "varyantlar/kmeansvret/esik.json")["esik"]
combs = np.array(list(itertools.combinations(range(20), 10)), dtype=np.int8)
H16 = {}; z_all = []; pt = []; pw = []; runs16 = {}
for v in VERI:
    rv = {s: run(f"vekil8_{v}", s) for s in S1}; runs16[v] = [p.name for p in rv.values()]
    rk = {s: run(f"rastgele_taze_{v}", s) for s in S1}
    x = np.array([met(rv[s])["val_accuracy"] for s in S1]); k0 = np.array([met(rk[s])["val_accuracy"] for s in S1])
    base = acc(f"baseline_{v}", S0); r20 = np.concatenate([base, k0])
    X = r20[combs]; a_std = X.std(1, ddof=1); a_min = X.min(1)
    d = x - k0; t = stats.ttest_rel(x, k0); z_all += list(d / k0.std(ddof=1))
    pt.append(t.pvalue); pw.append(wil(d))
    # ebeveyn eşleşmesi
    eb_ok = all(jl(rv[s] / "config.json").get("ebeveyn") == rk[s].name for s in S1)
    # tanı: aday skorları, τ altı oran, seçilen skor ↔ val ρ
    tani = [jl(rv[s] / "secim.json")["tani"] for s in S1]
    sk = np.array([t_["skorlar"] for t_ in tani]); sel = np.array([t_["secilen_skor"] for t_ in tani])
    tau = esik[v]["tau"]; alti = float((sk < tau).mean()); sel_alti = int((sel < tau).sum())
    rho = stats.spearmanr(sel, x)
    kes = int(sum(sum(t_.get("ebeveyn_kesisim", [])) for t_ in tani))
    # sınıf + ikincil
    sinif_v = np.array([[met(rv[s])["alt_grup"][k] for k in sorted(met(rv[s])["alt_grup"])] for s in S1])
    sinif_k = np.array([[met(rk[s])["alt_grup"][k] for k in sorted(met(rk[s])["alt_grup"])] for s in S1])
    f1v = np.mean([met(rv[s])["val_macro_f1"] for s in S1]); f1k = np.mean([met(rk[s])["val_macro_f1"] for s in S1])
    ecv = np.mean([ece(rv[s]) for s in S1]); eck = np.mean([ece(rk[s]) for s in S1])
    ssn = np.mean([met(rv[s]).get("secim_sure_sn", np.nan) for s in S1])
    H16[v] = dict(ort=x.mean(), std=x.std(ddof=1), min=x.min(), k0=k0.mean(), k0_std=k0.std(ddof=1), k0_min=k0.min(),
                  D=d.mean() * 100, D_ci=np.percentile([d[np.random.default_rng(i).integers(0, 10, 10)].mean() * 100 for i in range(10000)], [2.5, 97.5]).tolist(),
                  DR=(x.mean() - R20_DONUK[v]) * 100, t_p=t.pvalue, w_p=pw[-1], kazanan=int((d > 1e-12).sum()),
                  r20_std=r20.std(ddof=1), std_R20=x.std(ddof=1) / r20.std(ddof=1), std_K0=x.std(ddof=1) / k0.std(ddof=1),
                  p_std=float(np.mean(a_std <= x.std(ddof=1))), p_min=float(np.mean(a_min >= x.min())),
                  tau=tau, aday_tau_alti=alti, secilen_tau_alti=sel_alti, rho_sec_val=rho.correlation, rho_p=rho.pvalue,
                  skor_aralik=[float(sk.min()), float(sel.mean()), float(sk.max())], ebeveyn_kesisim_toplam=kes, ebeveyn_ok=eb_ok,
                  sinif_fark=((sinif_v - sinif_k).mean(0) * 100).round(2).tolist(), f1=[f1v, f1k], ece=[ecv, eck], secim_sn=ssn,
                  vals=x.tolist(), k0s=k0.tolist())
ht = holm(pt); hw = holm(pw)
for i, v in enumerate(VERI): H16[v]["t_holm"] = ht[i]; H16[v]["w_holm"] = hw[i]
z_all = np.array(z_all); zp = wil(z_all)
Dbar = np.mean([H16[v]["D"] for v in VERI]); DRbar = np.mean([H16[v]["DR"] for v in VERI])
# n=20 rapor (s0–19) ↔ R20
n20 = {}
for v in VERI:
    a20 = np.concatenate([acc(f"vekil8_{v}", S0), np.array(H16[v]["vals"])])
    r20 = np.concatenate([acc(f"baseline_{v}", S0), np.array(H16[v]["k0s"])])
    dd = a20 - r20
    n20[v] = dict(ort=a20.mean(), d=dd.mean() * 100, se=dd.std(ddof=1) / np.sqrt(20) * 100, t_p=stats.ttest_rel(a20, r20).pvalue,
                  ga=[(dd.mean() - 2.093 * dd.std(ddof=1) / np.sqrt(20)) * 100, (dd.mean() + 2.093 * dd.std(ddof=1) / np.sqrt(20)) * 100])
n20bar = np.mean([n20[v]["d"] for v in VERI])
# karar
tav = {"cr": 0.909, "agnews": 0.880}
k1 = [v for v in VERI if H16[v]["D"] > 3.0] + [v for v in tav if H16[v]["ort"] >= tav[v]] + [v for v in VERI if H16[v]["std_R20"] < 0.30]
kesin = [v for v, c in {"cr": 0.924, "agnews": 0.938}.items() if H16[v]["ort"] >= c]
tut = Dbar >= 0.5 and all(H16[v]["D"] > -1.0 for v in VERI) and zp < 0.05
oldur = Dbar < 0.25
karar = "İNCELE" if k1 else ("TUT" if tut else ("ÖLDÜR" if oldur else "ZAYIF"))
for v in VERI:
    h = H16[v]
    print(f"{v}: v8 {h['ort']:.4f}±{h['std']:.4f} (min {h['min']:.4f}) K0 {h['k0']:.4f} Δ {h['D']:+.2f} GA{[round(c,2) for c in h['D_ci']]} "
          f"t {h['t_p']:.3f}(H {h['t_holm']:.3f}) W {h['w_p']:.3f}(H {h['w_holm']:.3f}) kaz {h['kazanan']}/10 ΔR {h['DR']:+.2f} "
          f"std/R20 {h['std_R20']:.2f} std/K0 {h['std_K0']:.2f} p_std {h['p_std']:.3f} p_min {h['p_min']:.3f} | τ altı aday {h['aday_tau_alti']:.3f} "
          f"seçilen τ altı {h['secilen_tau_alti']} ρ(sel,val) {h['rho_sec_val']:+.2f} (p {h['rho_p']:.2f}) | sınıf Δ {h['sinif_fark']} "
          f"F1 {h['f1'][0]:.3f}/{h['f1'][1]:.3f} ECE {h['ece'][0]:.3f}/{h['ece'][1]:.3f} kesişim {h['ebeveyn_kesisim_toplam']} eb_ok {h['ebeveyn_ok']} sn {h['secim_sn']:.2f}")
print(f"Δ̄_taze {Dbar:+.3f} Δ̄^R {DRbar:+.3f} toplu z-W p {zp:.4f} kazanılan {sum(H16[v]['kazanan'] for v in VERI)}/40")
for v in VERI: print(f"  n20 {v}: {n20[v]['ort']:.4f} Δ vs R20 {n20[v]['d']:+.2f} ± {n20[v]['se']:.2f} GA{[round(c,2) for c in n20[v]['ga']]} t p {n20[v]['t_p']:.3f}")
print(f"  n20 Δ̄ {n20bar:+.3f}")
# havuzlanmış ρ (z-skor)
zs = []; zv = []
for v in VERI:
    tani = [jl(run(f"vekil8_{v}", s) / "secim.json")["tani"]["secilen_skor"] for s in S1]
    zs += list(stats.zscore(tani)); zv += list(stats.zscore(H16[v]["vals"]))
rp = stats.spearmanr(zs, zv); print(f"  havuzlanmış ρ(sel skor, val) veri-içi z {rp.correlation:+.3f} p {rp.pvalue:.3f}")
print(f"(1) tetikler {k1} kesin {kesin} → KARAR {karar}")
OUT["H16"] = dict(veri=H16, Dbar=Dbar, DRbar=DRbar, zp=zp, n20=n20, n20bar=n20bar, rho_havuz=[rp.correlation, rp.pvalue],
                  tetik1=k1, kesin=kesin, karar=karar, runs=runs16)

# ================================ H15 ================================
print("\n══ H15 varyans ayrıştırması")
V3 = ["cr", "trec", "agnews"]; KS = [10, 11, 12]
R20V = {"cr": 0.0312 ** 2, "trec": 0.0322 ** 2, "agnews": 0.0246 ** 2}
PAR = {"rastgele": "rastgele_taze", "kmeans": "kmeans"}
H15 = {}; bayrak = []; runs15 = []
rng = np.random.default_rng(15)
B = 10000
boot = {}
for kol, pv in PAR.items():
    for v in V3:
        tot_runs = {s: run(f"{pv}_{v}", s) for s in S1}
        tot = np.array([met(tot_runs[s])["val_accuracy"] for s in S1])
        M = np.zeros((3, 3)); F1 = np.zeros((3, 3)); EC = np.zeros((3, 3)); SIN = []
        for i, s in enumerate(KS):
            rr = [tot_runs[s], run(f"varayr_{kol}_{v}", 100 + s), run(f"varayr_{kol}_{v}", 200 + s)]
            runs15 += [p.name for p in rr[1:]]
            hv = [jl(p / "secim.json")["havuz_idx"] for p in rr]
            if not (hv[0] == hv[1] == hv[2]): bayrak.append(f"(d) {kol} {v} s{s} havuz_idx farklı")
            for p in rr[1:]:
                m_ = met(p)
                if m_.get("secim_seed") != s or m_.get("seed") not in (100 + s, 200 + s): bayrak.append(f"seed alanı {p.name}")
            M[i] = [met(p)["val_accuracy"] for p in rr]; F1[i] = [met(p)["val_macro_f1"] for p in rr]
            EC[i] = [ece(p) for p in rr]
            SIN.append(np.array([[met(p)["alt_grup"][k] for k in sorted(met(p)["alt_grup"])] for p in rr]))
            hs = [hashlib.md5((p / "preds_val.csv").read_bytes()).hexdigest() for p in rr]
            if M[i].std() == 0 or len(set(hs)) < 3: bayrak.append(f"(a) {kol} {v} s{s} aynı sonuç/preds")
        s2e = M.var(1, ddof=1).mean(); s2t = tot.var(ddof=1); s2s = max(0.0, s2t - s2e)
        # bootstrap: küme (3) ve küme-içi koşum (3) yeniden örnekleme; toplam için 10 koşum
        bs_e = np.empty(B); bs_t = np.empty(B)
        for b in range(B):
            ci = rng.integers(0, 3, 3)
            sub = np.array([M[c][rng.integers(0, 3, 3)] for c in ci])
            bs_e[b] = sub.var(1, ddof=1).mean(); bs_t[b] = tot[rng.integers(0, 10, 10)].var(ddof=1)
        bs_s = np.maximum(0, bs_t - bs_e); bs_pi = np.where(bs_t > 0, bs_s / np.where(bs_t > 0, bs_t, 1), 0)
        boot[(kol, v)] = dict(s=bs_s, e=bs_e)
        sapma = (M.mean(1) - M[:, 0]) * 100
        sin_sd = np.mean([x.std(0, ddof=1) for x in SIN], 0) * 100
        H15[(kol, v)] = dict(s_e=np.sqrt(s2e), s_t=np.sqrt(s2t), s_s=np.sqrt(s2s), pi=s2s / s2t,
                             pi_ga=np.percentile(bs_pi, [5, 95]).tolist(), se_ga=np.sqrt(np.percentile(bs_e, [5, 95])).tolist(),
                             ss_ga=np.sqrt(np.percentile(bs_s, [5, 95])).tolist(), kume_ort=M.mean(1).tolist(), M=M.tolist(),
                             sapma=sapma.tolist(), f1_sd=np.sqrt(F1.var(1, ddof=1).mean()), ece_sd=np.sqrt(EC.var(1, ddof=1).mean()),
                             sinif_sd=sin_sd.round(2).tolist(), s2e_2tot=s2e > 2 * s2t)
for v in V3:
    if H15[("rastgele", v)]["s2e_2tot"] and H15[("kmeans", v)]["s2e_2tot"]: bayrak.append(f"(c) {v}")
# (b) regresyon
for v in V3:
    a = run(f"onucus_varayr_kmeans_{v}", 10); b = run(f"kmeans_{v}", 10)
    ma, mb = met(a), met(b)
    same = ma["val_accuracy"] == mb["val_accuracy"] and ma["val_macro_f1"] == mb["val_macro_f1"] and \
        (a / "preds_val.csv").read_bytes() == (b / "preds_val.csv").read_bytes()
    print(f"  (b) regresyon {v}: {a.name} ↔ {b.name} birebir={same}")
    if not same: bayrak.append(f"(b) {v}")
num = sum((H15[("kmeans", v)]["s_s"] ** 2) / R20V[v] for v in V3)
den = sum((H15[("rastgele", v)]["s_s"] ** 2) / R20V[v] for v in V3)
Rsec = num / den if den > 0 else np.inf
bn = sum(boot[("kmeans", v)]["s"] / R20V[v] for v in V3); bd = sum(boot[("rastgele", v)]["s"] / R20V[v] for v in V3)
bR = np.where(bd > 0, bn / np.where(bd > 0, bd, 1), np.inf)
R_ga = np.percentile(bR, [5, 95]).tolist(); R_inf = float(np.mean(~np.isfinite(bR)))
# eğitim oranı
for kol in PAR:
    for v in V3:
        h = H15[(kol, v)]
        print(f"{kol:8s} {v:6s} σ_eğ {h['s_e']:.4f} GA{[round(c,4) for c in h['se_ga']]} σ_top {h['s_t']:.4f} σ_seç {h['s_s']:.4f} "
              f"GA{[round(c,4) for c in h['ss_ga']]} π_seç {h['pi']:.2f} GA{[round(c,2) for c in h['pi_ga']]} | küme ort {np.round(h['kume_ort'],4)} "
              f"sapma(ort−ebeveyn) {np.round(h['sapma'],2)} | F1 sd {h['f1_sd']:.4f} ECE sd {h['ece_sd']:.4f} sınıf sd {h['sinif_sd']}")
oran = {v: H15[("kmeans", v)]["s_e"] / H15[("rastgele", v)]["s_e"] for v in V3}
print(f"R_seç {Rsec:.3f} %90 GA {R_ga} (sonsuz payı {R_inf:.3f}); σ_eğ oranı k/r {oran}")
# havuzlanmış eğitim oranı
pe = {kol: np.sqrt(np.mean([H15[(kol, v)]['s_e'] ** 2 / R20V[v] for v in V3])) for kol in PAR}
print(f"normalize havuzlanmış σ_eğ/σ_R20: {pe}")
print(f"bayraklar: {bayrak}")
if bayrak: k15 = "İNCELE"
elif Rsec <= 0.5 and R_ga[1] < 1.0: k15 = "TUT"
elif Rsec >= 0.8 and R_ga[0] > 0.4: k15 = "ÖLDÜR"
else: k15 = "BELİRSİZ"
print(f"KARAR H15: {k15}")
OUT["H15"] = dict(hucre={f"{k}_{v}": h for (k, v), h in H15.items()}, Rsec=Rsec, R_ga=R_ga, R_inf=R_inf, oran=oran,
                  pe=pe, bayrak=bayrak, karar=k15, runs=runs15)
(WS / "sonuclar/analiz_cache").mkdir(exist_ok=True)
json.dump(j(OUT), open(WS / "sonuclar/analiz_cache/tahlil_tur4_h16_h15.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("yazıldı")
