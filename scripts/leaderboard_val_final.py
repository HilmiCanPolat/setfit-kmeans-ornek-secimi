"""K5 oncesi validation leaderboard ozeti (veri basina; esli kontrol ile).

Girdi : sonuclar/leaderboard.csv (SK leaderboard.py ciktisi; yalniz .done rc=0 + metrics koşumlari).
Cikti : sonuclar/leaderboard.md (+ analiz_cache/leaderboard_val_final.json).
SK leaderboard.py p'yi yalniz baseline_<v> (s0-9) ile ortak seed'lerde hesaplar; s10-19 kollari icin p=—.
Burada her kol seed kumesine uygun ESLI kontrolle kiyaslanir:
  seed'leri yalniz s0-9  -> baseline_<v>;  yalniz s>=10 -> rastgele_taze_<v> (K0);  her ikisi -> R20 (baseline s0-9 + K0 s10-19).
Ayni seed'li N-olcekleme kollari (kmeans_nX) icin kontrol rastgele_nX_<v>.
Duman/on-ucus/regresyon (duman_, onucus_, regr_) kosumlari tam koşum degildir, tabloya girmez.
n<3 -> YETERSIZ (makaleye girmez). TEST'E DOKUNMAZ (yalniz val_accuracy).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

WS = Path(__file__).resolve().parents[1]
VERI = ["sst2", "cr", "trec", "agnews"]
L = pd.read_csv(WS / "sonuclar" / "leaderboard.csv", dtype={"seed": int})
L = L[~L.varyant.str.match(r"^(duman|onucus|regr)_")]
L = L.sort_values("run_id").drop_duplicates(["varyant", "seed"], keep="last")
js = {}
out = ["# Validation leaderboard — K5 öncesi (test kilitli)", "",
           "*Kaynak: `sonuclar/leaderboard.csv` (SK `leaderboard.py --metrik val_accuracy --yon max`, veri başına `--baseline baseline_<v>`; "
           "ham tablolar `leaderboard-val-final-<veri>.md`). Bu özet `scripts/leaderboard_val_final.py` ile üretildi. "
           "Δ ve p **eşli kontrole** göre: s0–9 → baseline, s10–19 → K0 (`rastgele_taze`), s0–19 → R20; `kmeans_nX` → `rastgele_nX`. "
           "Duman/ön-uçuş koşumları hariç. n<3 = YETERSİZ. Yalnız val; test kilidi açılmadı.*", ""]
for v in VERI:
    d = L[L.varyant.str.endswith("_" + v)]
    acc = {k: dict(zip(g.seed, g.val_accuracy)) for k, g in d.groupby("varyant")}
    base = acc.get(f"baseline_{v}", {}); k0 = acc.get(f"rastgele_taze_{v}", {}); r20 = {**base, **k0}
    rows = []
    for k, a in acc.items():
        s = sorted(a); ad = k[: -len(v) - 1]
        if ad.startswith("kmeans_n"):
            ref, rn = acc.get(f"rastgele_{ad[7:]}_{v}", {}), f"rastgele_{ad[7:]}"
        elif ad.startswith("varayr_kmeans"):
            ref, rn = acc.get(f"varayr_rastgele_{v}", {}), "varayr_rastgele"
        elif max(s) < 10:
            ref, rn = base, "baseline"
        elif min(s) >= 10:
            ref, rn = k0, "K0"
        else:
            ref, rn = r20, "R20"
        ortak = [x for x in s if x in ref]
        x = np.array([a[i] for i in s])
        r = dict(kol=ad, n=len(s), seedler=f"s{min(s)}–{max(s)}", ort=x.mean(), std=x.std(ddof=1) if len(s) > 1 else 0.0, mn=x.min(),
                 kontrol=rn, n_esli=len(ortak))
        if k in (f"baseline_{v}", f"rastgele_taze_{v}") or ad.startswith("rastgele_n") or ad == "varayr_rastgele" or len(ortak) < 2:
            r.update(delta=np.nan, p=np.nan)
        else:
            xa = np.array([a[i] for i in ortak]); ya = np.array([ref[i] for i in ortak])
            r.update(delta=100 * (xa - ya).mean(), p=float(stats.ttest_rel(xa, ya).pvalue))
        rows.append(r)
    rows.sort(key=lambda r: -r["ort"])
    js[v] = rows
    out += [f"## {v}", "", "| # | kol | n | seed | ort ± std (min) | eşli kontrol | Δ puan | p (eşli t) | durum |", "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        dl = "—" if np.isnan(r["delta"]) else f"{r['delta']:+.2f}"
        p = "—" if np.isnan(r["p"]) else f"{r['p']:.3g} (n={r['n_esli']})"
        du = "YETERSİZ (n<3)" if r["n"] < 3 else ("kontrol" if dl == "—" else "OK")
        if r["kol"] == "kmeanstam":
            du += " · tur5c koşuyor (ara)"
        out.append(f"| {i} | {r['kol']} | {r['n']} | {r['seedler']} | {r['ort']:.4f} ± {r['std']:.4f} ({r['mn']:.4f}) | {r['kontrol'] if dl != '—' else '—'} | {dl} | {p} | {du} |")
    out.append("")
out += ["*Not: p'ler çoklu karşılaştırma için düzeltilmemiştir (betimsel). Holm'lu ön-kayıtlı testler kartlarda ve `ablasyon.csv`'de. "
        "kmeans s0–9 yarısı seçim turunun verisidir (kazananın laneti); yansız kıyas s10–19 ↔ K0.*"]
(WS / "sonuclar" / "leaderboard.md").write_text("\n".join(out) + "\n", encoding="utf-8")
(WS / "sonuclar" / "analiz_cache" / "leaderboard_val_final.json").write_text(json.dumps(js, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("\n".join(out))
