# -*- coding: utf-8 -*-
"""H25 CPU denetimi (hipotezler/H25.md kural 0b + "Uygulama notu" + "Boş / az örnekli sınıf kuralı" 2 ve 6) — EĞİTİMSİZ.
Model yüklenmez (yalnız varyantlar/_ortak/cache MPNet havuz önbelleği). metrics.json, preds_*.csv, test dosyaları ve
kilitli test çıktıları OKUNMAZ; val.parquet yalnız `text` sütunuyla seçilen∩val kesişimi için okunur. Doğruluk hesaplanmaz.

(R)   Regresyon: rastgele / kmeans / typiclust, v ∈ {emotion, ttc4900, ng20, dbpedia14}, s0–10 → v2 yerel koşumlarının
      secim.json'u (havuz_idx, etiketler, sinif_basina, tani − secim_sure_sn) ile BİREBİR.
(0b-i) etiket permütasyonu değişmezliği: her v × s0–9 × {havuzkm, havuztc}: havuz etiketleri karıştırılarak
      (default_rng(10_000 + s).permutation) seçim yeniden üretilir → havuz_idx BİREBİR.
(0b-iii) n_egitim = |seçim| = C·N, tekrarsız.  (0b-iv) havuztc ile havuzkm aynı seed'de alt_hash ve kume_hash eşit.
(ek)  m = min(1000·C, ⌈0.5·|A|⌉) kartla eşit; seçilen∩val = ∅ (metin); seçilen∩test = ∅ manifest `havuz_kesisim_test` = 0'dan
      (seçilen ⊂ havuz; test dosyası açılmaz); s_i ≠ s_j (seed bağlılığı); C manifestten = havuz etiket sayısı (yalnız teyit).
(T1)  tek örnekli sınıf sentetik sınaması (setfit ContrastiveDataset; 1 örnekli sınıf + 47 örnek).
(K)   kapsam önizlemesi (Kural 6; tasarımı DEĞİŞTİREMEZ): boş sınıf, sınıf başına min/max, normalize entropi,
      havuz önseline göre JS ıraksaması, |küme| < 5 sayısı → sonuclar/h25-kapsam.md.
Kullanım: CUDA_VISIBLE_DEVICES= python denetim_h25.py → sonuclar/h25-cpu-denetim.md, sonuclar/h25-kapsam.md,
          varyantlar/_ortak/denetim/secim_denetimi_h25.json. Çıkış 0 GEÇTİ / 2 İHLAL.
"""
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rakip_kos as R  # noqa: E402

VERILER = ("emotion", "ttc4900", "ng20", "dbpedia14")
SEED_H25 = list(range(10))
SEED_REGR = list(range(11))  # s0–9 (ebeveyn seed'leri) + s10 (kart: s0 ve s10)
REGR_KOL = {"rastgele": ("baseline", "v2-rakip-yerel"), "kmeans": ("kmeans", "v2-k-yerel"),
            "typiclust": ("typiclust", "v2-t1-yerel")}
M_KART = {"emotion": 6000, "ttc4900": 1634, "ng20": 4979}  # kart "Değişen tek şey" [HESAP]; dbpedia14 kartta yok


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _kosum_secimi(varyant, seed, kuyruk):
    for d in sorted((WS / "runs").glob(f"*_{varyant}_s{seed}"), reverse=True):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists() and (d / "secim.json").exists()):
            continue
        cfg = _j(c)
        if cfg.get("varyant") == varyant and cfg.get("kuyruk") == kuyruk and _j(dn).get("rc") == 0 \
                and int(cfg.get("asama", 3)) == 3:
            return _j(d / "secim.json"), d.name
    return None, None


def _havuz(veri):
    h = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
    h.attrs["veri"] = veri  # rakip_kos.py ile aynı
    return h


def _tani_temiz(t):
    t = dict(t or {})
    t.pop("secim_sure_sn", None)
    return t


def _yakin(a, b, tol=2e-5):
    """tani karşılaştırması: tamsayı/str/hash BİREBİR; float yalnız 5. ondalık yuvarlama oynaması (|Δ| ≤ 2e-5) kadar.
    Gerekçe (teşhis 2026-10-14): aynı süreçte aynı çağrı tekrarlandığında bile float32 BLAS toplama sırası
    merkez_cos'un 5. ondalığını ±1e-5 oynatıyor; havuz_idx etkilenmiyor (koddan bağımsız, önceden var)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_yakin(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_yakin(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(float(a) - float(b)) <= tol
    return a == b


def kapsam(sb, C, onsel):
    """sb: {sinif: sayı} (yalnız seçilen sınıflar) → istatistikler."""
    say = np.array([sb.get(c, 0) for c in range(C)], dtype=float)
    p = say / say.sum()
    nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum() / math.log(C))
    q = onsel
    mm = 0.5 * (p + q)

    def kl(a, b):
        msk = a > 0
        return float((a[msk] * np.log(a[msk] / b[msk])).sum())
    js = 0.5 * kl(p, mm) + 0.5 * kl(q, mm)  # doğal log (≤ ln 2)
    dolu = say[say > 0]
    return {"bos": int((say == 0).sum()), "min": int(say.min()), "max": int(say.max()),
            "min_dolu": int(dolu.min()), "H_norm": round(H, 4), "JS": round(js, 4)}


def main():
    t_bas = time.time()
    man = _j(WS / "data" / "data_manifest_v2.json")["veri"]
    bul, rap = [], {"regresyon": {}, "h25": {}, "tek_ornek": None}

    def kaydet(ok, kim, msg):
        bul.append(("OK" if ok else "İHLAL", kim, msg))

    kap_satir, tani_float = [], []
    for veri in VERILER:
        t_v = time.time()
        havuz = _havuz(veri)
        y = havuz.label.values
        C_man = int(man[veri]["havuz_sinif_sayisi"])
        kaydet(C_man == len(np.unique(y)), f"{veri}", f"C manifest {C_man} = havuz etiket sayısı {len(np.unique(y))} (yalnız teyit)")
        kaydet(int(man[veri]["sizinti_son"]["havuz_kesisim_test"]) == 0 and int(man[veri]["sizinti_son"]["havuz_kesisim_test_tam"]) == 0,
               f"{veri}", "manifest havuz∩test = 0 → seçilen∩test = ∅ (test dosyası açılmadı)")
        val_txt = set(pd.read_parquet(WS / "data" / veri / "val.parquet", columns=["text"]).text)
        txt = havuz.text.values
        onsel = np.bincount(y, minlength=C_man).astype(float)
        onsel /= onsel.sum()
        # (R) regresyon
        rr = {}
        for secim, (kok, kq) in REGR_KOL.items():
            n_ok, n_yok, fark = 0, 0, []
            for s in SEED_REGR:
                ref, rid = _kosum_secimi(f"{kok}_{veri}", s, kq)
                if ref is None:
                    n_yok += 1
                    continue
                f = R.SECIMLER[secim]
                yeni = [int(i) for i in f(havuz, 8, s)]
                tr = havuz.loc[yeni, ["label"]]
                ok = (yeni == [int(i) for i in ref["havuz_idx"]]
                      and [int(x) for x in tr["label"]] == ref["etiketler"]
                      and {str(k): int(v) for k, v in tr["label"].value_counts().sort_index().items()} == ref["sinif_basina"])
                tn, tr_ = json.loads(json.dumps(_tani_temiz(getattr(f, "TANI", None)))), _tani_temiz(ref.get("tani"))
                ok = ok and _yakin(tn, tr_)
                n_ok += ok
                if not ok:
                    fark.append(f"s{s}≠{rid}")
                elif tn != tr_:
                    tani_float.append(f"{secim}_{veri}/s{s}")
            rr[secim] = {"birebir": n_ok, "kosum_yok": n_yok, "fark": fark}
            kaydet(not fark and n_ok > 0, f"R {secim}_{veri}",
                   f"{n_ok}/{len(SEED_REGR) - n_yok} secim.json birebir (havuz_idx+etiketler+sinif_basina+tani; koşum yok {n_yok})")
        rap["regresyon"][veri] = rr
        # H25 kolları
        hv = {}
        for kol in ("havuzkm", "havuztc"):
            f = R.SECIMLER[kol]
            for s in SEED_H25:
                sec = [int(i) for i in f(havuz, 8, s)]
                tani = json.loads(json.dumps(f.TANI))
                # (0b-i) etiket permütasyonu
                hp = havuz.copy()
                hp.attrs = dict(havuz.attrs)
                hp["label"] = np.random.default_rng(10_000 + s).permutation(hp["label"].values)
                assert not (hp["label"].values == y).all()
                sec_p = [int(i) for i in f(hp, 8, s)]
                perm_ok = sec_p == sec
                # (0b-iii)
                n_ok = len(sec) == C_man * 8 and len(set(sec)) == len(sec)
                kv = len(set(txt[sec]) & val_txt)
                sb = {int(k): int(v) for k, v in pd.Series(y[sec]).value_counts().sort_index().items()}
                hv[(kol, s)] = {"sec": sec, "tani": tani, "perm": perm_ok, "n_ok": n_ok, "kv": kv, "sb": sb}
                kap = kapsam(sb, C_man, onsel)
                kap_satir.append({"veri": veri, "kol": kol, "seed": s, **kap,
                                  "kucuk_kume_lt5": tani["kucuk_kume_lt5"], "tek_uyeli_kume": tani["tek_uyeli_kume"]})
        # denetimler
        mk = M_KART.get(veri)
        for s in SEED_H25:
            a, b = hv[("havuzkm", s)], hv[("havuztc", s)]
            for kol, x in (("havuzkm", a), ("havuztc", b)):
                kaydet(x["perm"], f"0b-i {kol}_{veri}/s{s}", "etiket permütasyonunda havuz_idx birebir")
                kaydet(x["n_ok"], f"0b-iii {kol}_{veri}/s{s}", f"n_egitim {len(x['sec'])} = C·N {C_man * 8}, tekrarsız")
                kaydet(x["kv"] == 0, f"sızıntı {kol}_{veri}/s{s}", f"seçilen∩val = {x['kv']}")
                m_ = x["tani"]["m"]
                beklenen_m = min(1000 * C_man, math.ceil(0.5 * x["tani"]["aday_evreni"]))
                kaydet(m_ == beklenen_m and (mk is None or m_ == mk), f"m {kol}_{veri}/s{s}",
                       f"m = {m_} (formül {beklenen_m}; kart {mk if mk else 'yok'})")
            kaydet(a["tani"]["alt_hash"] == b["tani"]["alt_hash"] and a["tani"]["kume_hash"] == b["tani"]["kume_hash"],
                   f"0b-iv {veri}/s{s}", "havuztc alt_hash ve kume_hash = havuzkm")
        for kol in ("havuzkm", "havuztc"):
            ayni = [(s1, s2) for s1, s2 in combinations(SEED_H25, 2) if set(hv[(kol, s1)]["sec"]) == set(hv[(kol, s2)]["sec"])]
            kaydet(not ayni, f"seed {kol}_{veri}", f"s0–9 seçim kümeleri ikişer farklı (aynı çiftler: {ayni})")
        rap["h25"][veri] = {f"{k}/s{s}": {"havuz_idx": x["sec"], "sinif_basina": x["sb"], "alt_hash": x["tani"]["alt_hash"],
                                          "kume_hash": x["tani"]["kume_hash"], "m": x["tani"]["m"], "perm": x["perm"],
                                          "secim_sure_sn": x["tani"]["secim_sure_sn"]} for (k, s), x in hv.items()}
        print(f"[denetim_h25] {veri}: {time.time() - t_v:.1f} s", flush=True)
    # (T1) tek örnekli sınıf
    try:
        from setfit.sampler import ContrastiveDataset
        etik = [0] + [1 + (i % 5) for i in range(47)]
        cd = ContrastiveDataset([f"cumle {i}" for i in range(48)], etik, multilabel=False, num_iterations=20)
        poz = [p for p in cd.pos_pairs if p["label"] == 1.0] if hasattr(cd, "pos_pairs") else None
        tekil = [p for p in (cd.pos_pairs if hasattr(cd, "pos_pairs") else []) if p["sentence_1"] == "cumle 0"]
        n_it = sum(1 for _ in cd)  # iterasyon hata vermemeli
        ok = len(cd) == 2 * 20 * 48 and n_it == len(cd) and len(tekil) == 1 and tekil[0]["sentence_2"] == "cumle 0"
        rap["tek_ornek"] = {"len": len(cd), "iter": n_it, "pos_pairs": len(poz) if poz is not None else None,
                            "tekil_sinif_oz_cift": len(tekil)}
        kaydet(ok, "T1 tek örnekli sınıf", f"ContrastiveDataset oluştu: len {len(cd)}, pozitif çift {rap['tek_ornek']['pos_pairs']}, "
                                           f"tekil sınıfın öz-çifti {len(tekil)}")
    except Exception as e:  # noqa: BLE001
        kaydet(False, "T1 tek örnekli sınıf", f"hata: {type(e).__name__}: {e}")
    # (D) süreçler arası determinizm: önceki bir denetim sürecinin JSON'u verilirse havuz_idx / alt_hash / kume_hash birebir
    if len(sys.argv) > 2 and sys.argv[1] == "--tekrar-karsilastir":
        onceki = _j(sys.argv[2])["h25"]
        n_ayni, fark = 0, []
        for veri in VERILER:
            for key, x in rap["h25"][veri].items():
                y_ = onceki[veri][key]
                ok = all(x[f] == y_[f] for f in ("havuz_idx", "alt_hash", "kume_hash"))
                n_ayni += ok
                if not ok:
                    fark.append(f"{veri}/{key}")
        kaydet(not fark, "D süreçler-arası", f"{n_ayni}/{n_ayni + len(fark)} seçim (havuz_idx+alt_hash+kume_hash) ayrı süreçteki "
                                              f"önceki denetimle birebir; fark: {fark or 'yok'}")
    ihlal = [b for b in bul if b[0] == "İHLAL"]
    karar = "İHLAL" if ihlal else "GEÇTİ"
    (WS / "varyantlar" / "_ortak" / "denetim").mkdir(exist_ok=True)
    rap["bulgular"] = bul
    rap["kapsam"] = kap_satir
    (WS / "varyantlar" / "_ortak" / "denetim" / "secim_denetimi_h25.json").write_text(json.dumps(rap, ensure_ascii=False), encoding="utf-8")
    ok_say = {}
    for s_, k, _ in bul:
        g = k.split(" ")[0]
        ok_say.setdefault(g, [0, 0])
        ok_say[g][0 if s_ == "OK" else 1] += 1
    L = [f"# H25 CPU denetimi (eğitimsiz) → **{karar}**", "",
         f"*{time.strftime('%Y-%m-%d %H:%M')} · `varyantlar/_ortak/denetim_h25.py` · süre {time.time() - t_bas:.0f} s · "
         "metrics.json / preds / test dosyası OKUNMADI; doğruluk hesaplanmadı.*", "",
         "| denetim grubu | OK | İHLAL |", "|---|---|---|"] + [f"| {g} | {v[0]} | {v[1]} |" for g, v in ok_say.items()]
    L += ["", "Regresyon ölçütü: havuz_idx + etiketler + sinif_basina BİREBİR; tani tamsayı/hash alanları birebir, float alanları "
          "|Δ| ≤ 2e-5 (float32 BLAS toplama sırası 5. ondalığı oynatıyor; aynı süreçte aynı çağrı tekrarında da görülüyor). "
          f"Yalnız tani float oynaması olan seçimler (havuz_idx birebir): {tani_float or 'yok'}"]
    L += ["", "## İHLAL satırları", ""] + ([f"- {k}: {m}" for _, k, m in ihlal] or ["(yok)"])
    L += ["", "## Regresyon / teyit satırları (OK, özet)", ""] + \
         [f"- {k}: {m}" for s_, k, m in bul if s_ == "OK" and (k.startswith("R ") or k.startswith("seed") or k.startswith("T1") or k.startswith("D ")
                                                                or k in VERILER)]
    (WS / "sonuclar" / "h25-cpu-denetim.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # kapsam raporu
    df = pd.DataFrame(kap_satir)
    K = ["# H25 kapsam önizlemesi (CPU, eğitimsiz; Kural 6 — tasarımı DEĞİŞTİREMEZ: seed dışlanmaz, onarım yok, seçenek değişmez)", "",
         f"*{time.strftime('%Y-%m-%d %H:%M')} · etiketler yalnız seçimden SONRA okundu · val/test doğruluğu yok · "
         "JS = havuz önseline göre Jensen–Shannon (doğal log, ≤ ln2 ≈ 0.693) · H_norm = entropi/ln C*", "",
         "## Özet (veri × kol, s0–9)", "",
         "| veri | kol | boş sınıflı seed | boş sınıf toplam | min (ort) | max (ort) | max/min_dolu (ort) | H_norm (ort) | JS (ort) | \\|küme\\|<5 (ort) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (v, k), g in df.groupby(["veri", "kol"], sort=False):
        K.append(f"| {v} | {k} | {int((g.bos > 0).sum())}/10 | {int(g.bos.sum())} | {g['min'].mean():.1f} | {g['max'].mean():.1f} | "
                 f"{(g['max'] / g['min_dolu']).mean():.2f} | {g.H_norm.mean():.3f} | {g.JS.mean():.4f} | {g.kucuk_kume_lt5.mean():.1f} |")
    K += ["", "## Seed düzeyi", "", "| veri | kol | seed | boş | min | max | min_dolu | H_norm | JS | \\|küme\\|<5 | tek üyeli küme |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in kap_satir:
        K.append(f"| {r['veri']} | {r['kol']} | {r['seed']} | {r['bos']} | {r['min']} | {r['max']} | {r['min_dolu']} | "
                 f"{r['H_norm']} | {r['JS']} | {r['kucuk_kume_lt5']} | {r['tek_uyeli_kume']} |")
    (WS / "sonuclar" / "h25-kapsam.md").write_text("\n".join(K) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 2 if ihlal else 0


if __name__ == "__main__":
    sys.exit(main())
