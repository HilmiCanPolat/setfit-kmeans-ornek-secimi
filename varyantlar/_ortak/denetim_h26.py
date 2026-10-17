# -*- coding: utf-8 -*-
"""H26 CPU denetimi (hipotezler/H26.md "Uygulama notu" + kural 0b) — EĞİTİMSİZ, model yüklenmez.
metrics.json, preds_*.csv, test_kilitli.json ve test.parquet OKUNMAZ; val.parquet yalnız `text` sütunuyla (seçilen∩val).

(R)  Regresyon (rakip_kos.py VERILER_V3 + val_mcc değişikliği sonrası): rastgele / kmeans / typiclust,
     v1+v2 verileri (gömme önbelleği yerelde olanlar), s0 ve s10 → runs/ altındaki YEREL koşumların secim.json'u
     (havuz_idx + etiketler + sinif_basina; secim, veri, seed = secim_seed, n_shot 8, secim_kaynak yok) ile BİREBİR.
     YEREL = config.json makine == platform.node(); runs/ altındaki Kaggle koşumları referans alınmaz (banking77 kmeans
     Kaggle↔yerel eşitlik bozması önceden biliniyor: H21 şef kararı 2026-10-13; kaggle/README.md).
     Ölçüt: eşleşen her yerel koşumla birebir (H25 denetim_h25.py yöntemi; tani karşılaştırılmaz — bu değişiklik seçim
     kodunu değiştirmedi, tani float'ları BLAS sırasıyla 5. ondalıkta oynayabiliyor).
(V3) H26 verileri (enron, amzcf, imdb), s0–19: rastgele (her zaman) ve kmeans (yalnız gömme önbelleği varsa, h26-g0 sonrası):
     8/sınıf, tekrarsız, C = 2, seçilen∩val = ∅ (normalize metin), seçilen∩test = ∅ manifest v3 havuz∩test = 0'dan
     (test açılmaz), s_i ≠ s_j (seed bağlılığı); kmeans için CPU'da iki kez üretim birebir (0b-i yeniden üretilebilirlik).
Kullanım: python varyantlar/_ortak/denetim_h26.py → sonuclar/h26-cpu-denetim.md, varyantlar/_ortak/denetim/secim_denetimi_h26.json.
Çıkış 0 GEÇTİ / 2 İHLAL.
"""
import json
import platform
import re
import sys
import time
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rakip_kos as R  # noqa: E402
import gomme  # noqa: E402

REGR_VERI = R.VERILER_V1 + R.VERILER_V2
REGR_SECIM = ("rastgele", "kmeans", "typiclust")
REGR_SEED = (0, 10)
V3 = R.VERILER_V3
SEED_H26 = list(range(20))
YEREL = platform.node()
kaggle = []  # yerel olmayan (makine ≠ bu makine) koşumlar: regresyon referansı DEĞİL


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()


def _havuz(veri):
    h = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
    h.attrs["veri"] = veri  # rakip_kos.py ile aynı
    return h


def yerel_secimler():
    """runs/ altındaki rc=0 koşumların secim.json'ları → {(secim, veri, seed): [(run_id, secim_json)]}."""
    out = {}
    for d in (WS / "runs").iterdir():  # noqa: C901
        sj, dn, cf = d / "secim.json", d / ".done", d / "config.json"
        if not (sj.exists() and dn.exists() and cf.exists()):
            continue
        try:
            if _j(dn).get("rc") != 0:
                continue
            if _j(cf).get("makine") != YEREL:  # Kaggle'dan çekilen koşumlar hariç (banking77 kmeans platform eşitlik bozması, H21)
                kaggle.append(d.name)
                continue
            s = _j(sj)
        except Exception:  # noqa: BLE001
            continue
        if s.get("secim") not in REGR_SECIM or s.get("veri") not in REGR_VERI or s.get("n_shot") != 8:
            continue
        if s.get("secim_kaynak") or int(s.get("secim_seed", s.get("seed"))) != int(s.get("seed")):
            continue
        if int(s["seed"]) not in REGR_SEED:
            continue
        out.setdefault((s["secim"], s["veri"], int(s["seed"])), []).append((d.name, s))
    return out


def main():
    t0 = time.time()
    bul, rap = [], {"regresyon": {}, "v3": {}}

    def kaydet(ok, kim, msg):
        bul.append(("OK" if ok else "İHLAL", kim, msg))

    # (R)
    Y = yerel_secimler()
    for veri in REGR_VERI:
        km_var = (gomme.CACHE / f"gomme_havuz_{veri}.npz").exists()
        havuz = None
        for secim in REGR_SECIM:
            for s in REGR_SEED:
                refs = Y.get((secim, veri, s), [])
                kim = f"R {secim}_{veri}/s{s}"
                if secim != "rastgele" and not km_var:
                    rap["regresyon"][kim] = "atlandı: yerel gömme önbelleği yok"
                    continue
                if not refs:
                    rap["regresyon"][kim] = "atlandı: yerel koşum yok"
                    continue
                havuz = havuz if havuz is not None else _havuz(veri)
                f = R.SECIMLER[secim]
                yeni = [int(i) for i in f(havuz, 8, s)]
                lab = havuz.loc[yeni, "label"]
                sb = {str(k): int(v) for k, v in lab.value_counts().sort_index().items()}
                esit = [rid for rid, r in refs if [int(i) for i in r["havuz_idx"]] == yeni
                        and r["etiketler"] == [int(x) for x in lab] and r["sinif_basina"] == sb]
                farkli = [rid for rid, _ in refs if rid not in esit]
                rap["regresyon"][kim] = {"esit": len(esit), "toplam": len(refs), "farkli": farkli}
                kaydet(not farkli, kim, f"{len(esit)}/{len(refs)} yerel secim.json birebir" + (f"; FARKLI: {farkli}" if farkli else ""))
    # (V3)
    man = _j(WS / "data" / "data_manifest_v3.json")["veri"]
    for veri in V3:
        havuz = _havuz(veri)
        txt = havuz.text.map(_norm).values
        val_txt = set(pd.read_parquet(WS / "data" / veri / "val.parquet", columns=["text"]).text.map(_norm))
        sz = man[veri].get("sizinti_son", {})
        kaydet(int(sz.get("havuz_kesisim_test", -1)) == 0 and int(sz.get("havuz_kesisim_test_tam", 0)) == 0,
               f"V3 {veri}", f"manifest v3 havuz∩test = {sz.get('havuz_kesisim_test')} → seçilen∩test = ∅ (test açılmadı)")
        C = havuz.label.nunique()
        kaydet(C == 2, f"V3 {veri}", f"C = {C} (ikili)")
        kollar = ["rastgele"] + (["kmeans"] if (gomme.CACHE / f"gomme_havuz_{veri}.npz").exists() else [])
        rap["v3"][veri] = {"kollar": kollar}
        for kol in kollar:
            f = R.SECIMLER[kol]
            secs = {}
            for s in SEED_H26:
                sec = [int(i) for i in f(havuz, 8, s)]
                secs[s] = sec
                sb = havuz.loc[sec, "label"].value_counts().to_dict()
                ok = len(sec) == 16 and len(set(sec)) == 16 and sorted(sb.values()) == [8, 8]
                kv = len(set(txt[sec]) & val_txt)
                kaydet(ok, f"V3 n {kol}_{veri}/s{s}", f"|seçim| {len(sec)}, tekrarsız, sınıf başına {sb}")
                kaydet(kv == 0, f"V3 ∩val {kol}_{veri}/s{s}", f"seçilen∩val (normalize) = {kv}")
                if kol == "kmeans":
                    tekrar = [int(i) for i in f(havuz, 8, s)]
                    kaydet(tekrar == sec, f"V3 0b {kol}_{veri}/s{s}", "CPU'da ikinci üretim birebir")
            ayni = [(a, b) for a, b in combinations(SEED_H26, 2) if set(secs[a]) == set(secs[b])]
            kaydet(not ayni, f"V3 seed {kol}_{veri}", f"s0–19 seçim kümeleri ikişer farklı (aynı: {ayni})")
            rap["v3"][veri][kol] = {f"s{s}": v for s, v in secs.items()}
    ihlal = [b for b in bul if b[0] == "İHLAL"]
    karar = "İHLAL" if ihlal else "GEÇTİ"
    rap["bulgular"] = bul
    (WS / "varyantlar" / "_ortak" / "denetim").mkdir(exist_ok=True)
    (WS / "varyantlar" / "_ortak" / "denetim" / "secim_denetimi_h26.json").write_text(json.dumps(rap, ensure_ascii=False), encoding="utf-8")
    grup = {}
    for s_, k, _ in bul:
        g = " ".join(k.split(" ")[:2]) if k.startswith("V3") else "R"
        grup.setdefault(g, [0, 0])[0 if s_ == "OK" else 1] += 1
    L = [f"# H26 CPU denetimi (eğitimsiz) → **{karar}**", "",
         f"*{time.strftime('%Y-%m-%d %H:%M')} · `varyantlar/_ortak/denetim_h26.py` · süre {time.time() - t0:.0f} s · "
         "metrics.json / preds / test dosyası OKUNMADI.*", "",
         "| grup | OK | İHLAL |", "|---|---|---|"] + [f"| {g} | {v[0]} | {v[1]} |" for g, v in grup.items()]
    L += ["", "## Regresyon (R)", ""] + [f"- {k}: {v}" for k, v in rap["regresyon"].items()]
    L += ["", f"Referans dışı bırakılan Kaggle koşumu (runs/ altında, makine ≠ {YEREL}): {len(kaggle)}"]
    L += ["", "## İHLAL", ""] + ([f"- {k}: {m}" for _, k, m in ihlal] or ["(yok)"])
    L += ["", "## V3 özet", ""] + [f"- {k}: {m}" for s_, k, m in bul if k.startswith("V3 ") and (" seed " in k or k.split(" ")[1] in V3)]
    (WS / "sonuclar" / "h26-cpu-denetim.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 2 if ihlal else 0


if __name__ == "__main__":
    sys.exit(main())
