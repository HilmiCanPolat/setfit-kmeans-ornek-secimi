# -*- coding: utf-8 -*-
"""H21 TEK-KOŞUM kapısı (eğitimsiz, CPU, saniyeler). Şef her aşama kapısında beklenti_kontrol.py'nin YANINDA koşar:
    python varyantlar/h21/denetim_h21.py --kuyruk v2-gd --asama 2
    python varyantlar/h21/denetim_h21.py --kuyruk v2-g  --asama 2|3
Kurallar (hipotezler/H21.md; beklenti dosyasının '_' alanları):
  (a) rc = 0 ve metrics.json var; metrics.json'da 'test_' anahtarı YOK (test kilitli dosyalarda; içerik OKUNMAZ);
  (b) '_tek_kosum' [alt, ust]: alt = val çoğunluk oranı + 0.05 (kart kural 0a), ust = v2-plan §3 KIRMIZI sızıntı tavanı → DUR;
  (c) seçilen ∩ val = ∩ test = ∅ (metin eşleşmesi; test etiketi/tahmini OKUNMAZ);
  (d) kural 0c: havuz_idx = H19'un aynı kol + aynı seed'li MPNet koşumu (runs/ ya da runs_kaggle/*/runs);
  (e) '_alan' {varyant: {anahtar: değer | [alt, üst]}}: govde, govde_rev, onek, havuzlama, normalize, max_seq_length,
      govde_adim, n_egitim, hizli, grad_ckpt, num_iterations, param_sayisi, egitim_sure_sn, secim_kaynak ...;
  (f) kural 0a çöküş: val_tek_sinif_orani ≤ 0.90; govde_son_loss sonlu;
  (g) '_teyit' {"<varyant>-test/sS": "<varyant>/sS"}: val_accuracy, val_macro_f1 bit-bit; preds_val.csv ve
      preds_test_kilitli.csv SHA-256 eşit (içerik okunmaz); havuz_idx eşit.
Çıkış: 0 GEÇTİ · 2 İHLAL · 3 veri yok. Rapor: sonuclar/tek-kosum-<kuyruk>-asama<k>.md"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from secim_denetimi_h21 import h19_kosum  # noqa: E402


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def _kol_ad(varyant):
    """'<b>_<kol>_<v>[-test]' / 'onucus_<b>_baseline_<v>' → ('baseline'|'kmeans', veri)."""
    t = varyant.replace("-test", "").split("_")
    kol = "baseline" if "baseline" in t else "kmeans"
    return kol, t[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kuyruk", required=True)
    p.add_argument("--asama", type=int, required=True)
    a = p.parse_args()
    B = _j(WS / "kuyruk" / f"{a.kuyruk}.beklenti.json")
    TK, ALAN, TEYIT = B.get("_tek_kosum", {}), B.get("_alan", {}), B.get("_teyit", {})
    K = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cfg = _j(c)
        if cfg.get("kuyruk") != a.kuyruk or int(cfg.get("asama", 3)) != a.asama:
            continue
        K.append((d, cfg, _j(dn)))
    if not K:
        print("VERİ YOK"); return 3
    bul, metin, idx_tab = [], {}, {}
    for d, cfg, dn in sorted(K, key=lambda x: (x[1]["varyant"], int(x[1]["seed"]))):
        v, s = cfg["varyant"], int(cfg["seed"])
        key = f"{v}/s{s}"
        if dn.get("rc") != 0 or not (d / "metrics.json").exists():
            bul.append(("İHLAL", key, f"rc={dn.get('rc')} (metrik yok)")); continue
        m, sj = _j(d / "metrics.json"), _j(d / "secim.json")
        tk = [k for k in m if k.startswith("test_")]
        if tk:
            bul.append(("İHLAL", key, f"metrics.json'da test anahtarı: {tk}"))
        veri = sj["veri"]
        if veri not in metin:
            havuz = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
            metin[veri] = (havuz.text.values, set(pd.read_parquet(WS / "data" / veri / "val.parquet").text),
                           set(pd.read_parquet(WS / "data" / veri / "test.parquet").text))
        txt, vt, tt = metin[veri]
        hidx = [int(i) for i in sj["havuz_idx"]]
        idx_tab[key] = hidx
        t = set(txt[hidx])
        kv, kt = len(t & vt), len(t & tt)
        bul.append(("İHLAL" if kv or kt else "OK", key, f"seçilen∩val={kv}, ∩test={kt}"))
        # (b) tek koşum sınırları
        acc = float(m["val_accuracy"])
        sinir = TK.get(v)
        if sinir is None:
            bul.append(("İHLAL", key, "beklentide _tek_kosum sınırı yok"))
        elif acc > sinir["ust"]:
            bul.append(("İHLAL", key, f"val_accuracy {acc:.4f} > KIRMIZI sızıntı tavanı {sinir['ust']} → DUR, sızıntı soruşturması"))
        elif acc < sinir["alt"]:
            bul.append(("İHLAL", key, f"val_accuracy {acc:.4f} < çoğunluk + 0.05 = {sinir['alt']} → kural 0a (gövde-veri uyumsuz adayı)"))
        else:
            bul.append(("OK", key, f"val_accuracy {acc:.4f} ∈ [{sinir['alt']}, {sinir['ust']}]"))
        # (f) çöküş / yakınsama
        ts = m.get("val_tek_sinif_orani")
        if ts is None or ts > 0.90:
            bul.append(("İHLAL", key, f"val_tek_sinif_orani={ts} > 0.90 → kural 0a tek sınıfa çöküş"))
        loss = m.get("govde_son_loss")
        if loss is None or not math.isfinite(float(loss)):
            bul.append(("İHLAL", key, f"govde_son_loss={loss} (NaN/ıraksama → kural 0a)"))
        # (e) alanlar
        for k, beklenen in ALAN.get(v, {}).items():
            x = m.get(k, sj.get(k))
            if isinstance(beklenen, list):
                ok = x is not None and beklenen[0] <= float(x) <= beklenen[1]
            else:
                ok = x == beklenen
            bul.append(("OK" if ok else "İHLAL", key, f"{k}={x!r} (beklenen {beklenen!r})"))
        # (d) kural 0c: H19 aynı seed'li seçim
        kol, vv = _kol_ad(v)
        ref = h19_kosum(f"{kol}_{vv}", s, vv)
        if len(ref) != 1:
            bul.append(("İHLAL", key, f"H19 {kol}_{vv} s{s} koşumu tek değil: {len(ref)}"))
        else:
            ok = [int(i) for i in _j(ref[0] / "secim.json")["havuz_idx"]] == hidx
            bul.append(("OK" if ok else "İHLAL", key, f"havuz_idx {'=' if ok else '≠'} H19 {ref[0].relative_to(WS).as_posix()} (kural 0c)"))
        d_key = key
        idx_tab[d_key + "#dir"] = d
    # (g) teyit
    for tkey, akey in TEYIT.items():
        if tkey not in idx_tab:
            continue
        # asıl koşum aynı kuyrukta, aşama 3 (ya da tahlilde) — runs/ içinde ara
        av, as_ = akey.split("/s")
        asil = None
        for d in sorted((WS / "runs").glob(f"*_{av}_s{as_}")):
            c, dn = d / "config.json", d / ".done"
            if c.exists() and dn.exists() and _j(c).get("varyant") == av and _j(c).get("kuyruk") == a.kuyruk and _j(dn).get("rc") == 0:
                asil = d
        if asil is None:
            bul.append(("İHLAL", tkey, f"asıl {akey} (kuyruk {a.kuyruk}) bulunamadı")); continue
        dt = idx_tab[tkey + "#dir"]
        m1, m2 = _j(dt / "metrics.json"), _j(asil / "metrics.json")
        ok = (m1["val_accuracy"] == m2["val_accuracy"] and m1["val_macro_f1"] == m2["val_macro_f1"]
              and _sha(dt / "preds_val.csv") == _sha(asil / "preds_val.csv")
              and _sha(dt / "preds_test_kilitli.csv") == _sha(asil / "preds_test_kilitli.csv")
              and _j(dt / "secim.json")["havuz_idx"] == _j(asil / "secim.json")["havuz_idx"])
        bul.append(("OK" if ok else "İHLAL", tkey, f"teyit vs {asil.name}: val {m1['val_accuracy']} / {m2['val_accuracy']}; "
                                                   f"preds_val + preds_test_kilitli SHA + havuz_idx → {'BİREBİR' if ok else 'FARKLI'}"))
    ihlal = [b for b in bul if b[0] == "İHLAL"]
    karar = "İHLAL" if ihlal else "GEÇTİ"
    L = [f"# H21 tek-koşum kapısı — kuyruk `{a.kuyruk}` aşama {a.asama} → **{karar}**", "",
         "| seviye | koşum | bulgu |", "|---|---|---|"] + [f"| {x} | {y} | {z} |" for x, y, z in bul if x != "OK"] + \
        ["", f"OK satırı: {sum(1 for b in bul if b[0] == 'OK')} · koşum: {len(K)}"]
    out = WS / "sonuclar" / f"tek-kosum-{a.kuyruk}-asama{a.asama}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print("rapor:", out)
    return 2 if ihlal else 0


if __name__ == "__main__":
    sys.exit(main())
