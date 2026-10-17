"""K5 ablasyon tablosu (yalniz VALIDATION) — kazanan kmeans zinciri, tek-degisken geri almalar.

Kazanan: kmeans = sinif ici k-means (k = N = 8) bolumleri + her kumede merkeze-en-yakin ornek
         (kapsama: kumeleme; merkezlik: merkeze en yakin secim), havuz alt orneklemi 2000 (varsayilan).
Geri almalar (kmeans ile ayni seed'ler, esli):
  merkezlik   : kmeans -> kmeansrast   (kumeden rastgele ornek; kapsama korunur)       H04
  kapsama     : kmeans -> tipik8       (kumelemesiz, sinif merkezine en yakin 8)      H10
  secim       : kmeans -> rastgele_taze (K0, SetFit create_samples; s10-19)          H03b
                kmeans -> R20 (baseline s0-9 + rastgele_taze s10-19; n=20)            H03/H03b
  alt orneklem: kmeans -> kmeanstam    (alt orneklemsiz; tur5c bitti)                 H11
  filtre ekle : kmeans -> kmeanstemiz  (kmeans + marj alt %10 eleme; ekleme yonu)      H08
  dis baseline: kmeans -> typiclust    (ayni kumeler, kume ici en yuksek kNN tipikligi)  H17 (tur 6)
                kmeans -> kcenter      (ayni alt orneklem, sinif ici k-center greedy)   H18 (tur 6)
Delta = kmeans - kol (puan). Pozitif = bilesen kazanc getiriyor (geri almak zarar).
Istatistik: esli t (ttest_rel), Wilcoxon (sifir farklar atilir), %95 bootstrap GA (seed yeniden
ornekleme, B=10000, default_rng(0)) — tahlil_tur2.py ile ayni tanimlar. Holm: her bilesen icinde veri ailesi.
Kosum secimi: runs/<ts>_<kol>_<veri>_s<k> tam ad eslesmesi (onek/duman/minilm karismaz), metrics.json var,
.done rc=0; ayni seed'de birden cok gecerli kosum varsa en yeni (uyari basilir).
TEST'E DOKUNMAZ: yalniz metrics.json:val_accuracy okunur.
Cikti: sonuclar/ablasyon.csv, sonuclar/analiz_cache/ablasyon_val.json, stdout.
"""
import json, re
from pathlib import Path
import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[1]
VERI = ["sst2", "cr", "trec", "agnews"]
S0, S1 = list(range(10)), list(range(10, 20))
RX = re.compile(r"^\d{8}-\d{6}_(?P<kol>.+)_(?P<veri>sst2|cr|trec|agnews)_s(?P<s>\d+)$")

kayit = {}
for d in sorted((WS / "runs").iterdir()):
    m = RX.match(d.name)
    if not m or not (d / "metrics.json").exists() or not (d / ".done").exists():
        continue
    dn = json.loads((d / ".done").read_text(encoding="utf-8"))
    if dn.get("rc") != 0:
        continue
    k = (m["kol"], m["veri"], int(m["s"]))
    if k in kayit:
        print(f"UYARI coklu gecerli kosum {k}: {kayit[k]['run']} -> {d.name} (en yeni alinir)")
    met = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    kayit[k] = dict(run=d.name, acc=float(met["val_accuracy"]), f1=float(met.get("val_macro_f1", np.nan)))


def kol(ad, veri, seeds):
    return {s: kayit[(ad, veri, s)] for s in seeds if (ad, veri, s) in kayit}


def wil(d):
    nz = d[np.abs(d) > 1e-12]
    return float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0


def boot(d, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)], [2.5, 97.5]).tolist()


def holm(pd_):
    ks = sorted(pd_, key=lambda k: pd_[k]); m = len(ks); out = {}; run = 0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * pd_[k])); out[k] = run
    return out


ABL = [  # (bilesen, geri-alma kolu, seed kumesi, kart, yon-notu)
    ("merkezlik", "kmeansrast", S1, "H04", "geri alma"),
    ("kapsama", "tipik8", S1, "H10", "geri alma"),
    ("secim (K0)", "rastgele_taze", S1, "H03b", "geri alma"),
    ("secim (R20)", "R20", S0 + S1, "H03/H03b", "geri alma"),
    ("alt orneklem", "kmeanstam", S1, "H11", "geri alma"),
    ("marj filtresi", "kmeanstemiz", S1, "H08", "ekleme"),
    # tur 6 dis baseline'lar (hakem M7; YALNIZ VAL, s10-19): tek-degisken "degistirme" satirlari
    ("kume ici temsilci (merkez -> yogunluk tepesi)", "typiclust", S1, "H17", "dis baseline (degistirme)"),
    ("kapsama uc noktasi (k-center greedy)", "kcenter", S1, "H18", "dis baseline (degistirme)"),
]
BEKLEMEDE = set()  # tur5c bitti 2026-10-05 (39/39, kapilar GECTI); H11 karari tahlil-tur5 §2

satir, js = [], {}
for bil, ad, seeds, kart, yon in ABL:
    pp = {}
    for v in VERI:
        km = kol("kmeans", v, seeds)
        if ad == "R20":
            ref = {**kol("baseline", v, S0), **kol("rastgele_taze", v, S1)}
        else:
            ref = kol(ad, v, seeds)
        ortak = sorted(set(km) & set(ref))
        if not ref:
            continue
        r = dict(bilesen=bil, geri_alma_kolu=ad, kart=kart, yon=yon, veri=v, seedler=f"s{seeds[0]}-{seeds[-1]}",
                 n_esli=len(ortak), n_beklenen=len(seeds))
        if ad in BEKLEMEDE:
            r.update(durum=f"BEKLEMEDE (tur5c kosuyor; {len(ortak)}/{len(seeds)} seed bitti, kart karari tur5c sonunda)")
            satir.append(r); continue
        x = np.array([km[s]["acc"] for s in ortak]); y = np.array([ref[s]["acc"] for s in ortak])
        d = x - y
        r.update(kmeans_ort=x.mean(), kmeans_std=x.std(ddof=1), kol_ort=y.mean(), kol_std=y.std(ddof=1),
                 delta_puan=100 * d.mean(), ga_alt=100 * boot(d)[0], ga_ust=100 * boot(d)[1],
                 kmeans_kazanir=int((d > 1e-12).sum()), p_t=float(stats.ttest_rel(x, y).pvalue), p_w=wil(d),
                 f1_delta_puan=100 * np.mean([km[s]["f1"] - ref[s]["f1"] for s in ortak]),
                 durum="OK" if len(ortak) >= 3 else "YETERSIZ (n<3)",
                 kmeans_runlar=";".join(km[s]["run"] for s in ortak), kol_runlar=";".join(ref[s]["run"] for s in ortak))
        pp[v] = r["p_t"]; satir.append(r)
    if pp:
        h = holm(pp)
        for r in satir:
            if r["bilesen"] == bil and r["veri"] in h:
                r["p_t_holm"] = h[r["veri"]]
    # toplu (veri ortalamasi; havuzlanmis esli farklar uzerinde Wilcoxon, ham puan)
    rr = [r for r in satir if r["bilesen"] == bil and "delta_puan" in r]
    if rr and ad not in BEKLEMEDE:
        dall = []
        for r in rr:
            km = kol("kmeans", r["veri"], seeds)
            ref = ({**kol("baseline", r["veri"], S0), **kol("rastgele_taze", r["veri"], S1)} if ad == "R20" else kol(ad, r["veri"], seeds))
            ortak = sorted(set(km) & set(ref)); dall += [km[s]["acc"] - ref[s]["acc"] for s in ortak]
        dall = np.array(dall)
        satir.append(dict(bilesen=bil, geri_alma_kolu=ad, kart=kart, yon=yon, veri="TOPLU(" + "+".join(r["veri"] for r in rr) + ")",
                          seedler=rr[0]["seedler"], n_esli=len(dall), n_beklenen=len(dall),
                          delta_puan=float(np.mean([r["delta_puan"] for r in rr])), p_w=wil(dall),
                          kmeans_kazanir=int((dall > 1e-12).sum()), durum="veri-ort. Δ̄; p = havuzlanmis ham-fark Wilcoxon"))

# 2x2 etkilesim (s10-19): I = (kmeans - tipik8) - (kmeansrast - K0)  [kapsama etkisi merkezlik varken - yokken]
for v in ["cr", "trec", "agnews"]:
    A = {k: kol(k, v, S1) for k in ["kmeans", "tipik8", "kmeansrast", "rastgele_taze"]}
    ortak = sorted(set.intersection(*[set(a) for a in A.values()]))
    a = {k: np.array([A[k][s]["acc"] for s in ortak]) for k in A}
    I = (a["kmeans"] - a["tipik8"]) - (a["kmeansrast"] - a["rastgele_taze"])
    js[f"I_{v}"] = dict(I_puan=100 * I.mean(), ga=[100 * c for c in boot(I)], p_t=float(stats.ttest_rel(a["kmeans"] - a["tipik8"], a["kmeansrast"] - a["rastgele_taze"]).pvalue), n=len(ortak))
    satir.append(dict(bilesen="etkilesim merkezlik x kapsama", geri_alma_kolu="2x2", kart="H10", yon="—", veri=v, seedler="s10-19",
                      n_esli=len(ortak), n_beklenen=10, delta_puan=100 * I.mean(), ga_alt=100 * boot(I)[0], ga_ust=100 * boot(I)[1],
                      p_t=js[f"I_{v}"]["p_t"], durum="I = (kmeans−tipik8) − (kmeansrast−K0)"))

KOL = ["bilesen", "geri_alma_kolu", "kart", "yon", "veri", "seedler", "n_esli", "n_beklenen", "kmeans_ort", "kmeans_std", "kol_ort",
       "kol_std", "delta_puan", "ga_alt", "ga_ust", "kmeans_kazanir", "p_t", "p_t_holm", "p_w", "f1_delta_puan", "durum",
       "kmeans_runlar", "kol_runlar"]
import csv
with open(WS / "sonuclar" / "ablasyon.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=KOL); w.writeheader()
    for r in satir:
        w.writerow({k: (f"{r[k]:.6g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in KOL})
js["satirlar"] = [{k: v for k, v in r.items() if not k.endswith("runlar")} for r in satir]
(WS / "sonuclar" / "analiz_cache" / "ablasyon_val.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
for r in satir:
    if "delta_puan" in r:
        print(f"{r['bilesen']:<30} {r['veri']:<22} n={r['n_esli']:>2} km={r.get('kmeans_ort', float('nan')):.4f} kol={r.get('kol_ort', float('nan')):.4f} "
              f"Δ={r['delta_puan']:+.2f} GA[{r.get('ga_alt', float('nan')):+.2f},{r.get('ga_ust', float('nan')):+.2f}] "
              f"k>{r.get('kmeans_kazanir', '')} p_t={r.get('p_t', float('nan')):.4g} holm={r.get('p_t_holm', float('nan')):.4g} p_w={r.get('p_w', float('nan')):.4g}")
    else:
        print(f"{r['bilesen']:<30} {r['veri']:<22} {r['durum']}")
print("[yazildi] sonuclar/ablasyon.csv, sonuclar/analiz_cache/ablasyon_val.json")
