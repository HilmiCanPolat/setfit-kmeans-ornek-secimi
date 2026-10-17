# -*- coding: utf-8 -*-
"""H26 koşum-sonrası TEK-KOŞUM kapısı (eğitimsiz, CPU, saniyeler). beklenti_kontrol.py beklenti dosyasının '_tek_kosum',
'_alan' ve '_teyit' bölümlerini OKUMAZ; bu betik okur (emsal: varyantlar/h21/denetim_h21.py; birden çok kuyruk ve yetim
düşme: scripts/kapi_birlesik.py). Şef her aşama-3 kapısında beklenti_kontrol.py'nin YANINDA koşar:
    python scripts/denetim_h26_kosum.py --kuyruk h26-r --asama 3
    python scripts/denetim_h26_kosum.py --kuyruk h26-k --asama 3
    python scripts/denetim_h26_kosum.py --kuyruk h26-teyit --asama 3
    python scripts/denetim_h26_kosum.py --kuyruk h26-k --ek-kuyruk h26-k-v2 --asama 3 --yetim-disla   (yeniden koşum varsa)
Kurallar (hipotezler/H26.md + kuyruk/<kuyruk>.beklenti.json; sınırlar beklentiden okunur, burada sayı YOK):
  (a) rc = 0, metrics.json var; metrics.json'da 'test_' anahtarı YOK (test dosyaları AÇILMAZ);
  (b) '_tek_kosum' {varyant: {alt, ust[, val_macro_f1_alt, val_macro_f1_ust]}}: val_accuracy ∈ [alt, ust] (üst = KIRMIZI
      tavan → DUR + sızıntı soruşturması; alt = çoğunluk − 0.05 → teşhis); amzcf val_macro_f1 bekçisi (sabit tahmin → teşhis;
      kart: "ölçüm geçerli kalır" → SARI, engelleyici değil);
  (c) seçim: 16 örnek, tekrarsız, sınıf başına 8; seçilen ∩ val = ∅ (normalize metin; val.parquet yalnız `text`);
      seçilen ∩ test = ∅ data_manifest_v3 havuz∩test = 0'dan (test.parquet AÇILMAZ);
  (d) kart (0b): havuz_idx = CPU yeniden üretimi (varyantlar/_ortak/denetim/secim_denetimi_h26.json v3; rastgele/kmeans);
  (e) '_alan' {varyant: {anahtar: değer | [alt, üst]}} (metrics.json, yoksa secim.json; 'tani.strateji' = secim.json tani);
  (f) govde_son_loss sonlu;
  (g) '_teyit' {"<v>-test/sS": "<v>/sS"} + '_teyit_kuyruk': val_accuracy / val_macro_f1 / val_mcc bit-bit, preds_val.csv
      SHA-256, havuz_idx, komut (--out hariç). preds_test_kilitli.csv SHA'sı BURADA alınmaz (v2_test_ac_h26.py hash-teyit).
Çıkış: 0 GEÇTİ · 1 GEÇTİ (SARI teşhis notlu) · 2 İHLAL · 3 veri yok. Rapor: sonuclar/tek-kosum-<kuyruk>-asama<k>.md"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
DEN = WS / "varyantlar" / "_ortak" / "denetim" / "secim_denetimi_h26.json"


def _j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None


def _norm(s):
    return re.sub(r"\s+", " ", str(s).lower()).strip()   # denetim_h26.py / veri_hazirla_v3 normalizasyonu


def _out_haric(k):
    k = list(k or [])
    if "--out" in k:
        i = k.index("--out"); del k[i:i + 2]
    return k


def kosumlar(kuyruklar, asama):
    K = []
    for d in (WS / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not c.exists():
            continue
        cfg = _j(c)
        if cfg.get("kuyruk") not in kuyruklar or int(cfg.get("asama", 3)) != asama:
            continue
        K.append((d, cfg, _j(dn) if dn.exists() else {"rc": None}))
    return K


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kuyruk", required=True)
    p.add_argument("--ek-kuyruk", nargs="*", default=[], help="aynı beklentiyle sınanacak ek kuyruklar (örn. h26-k-v2)")
    p.add_argument("--asama", type=int, required=True)
    p.add_argument("--beklenti", default=None, help="varsayılan kuyruk/<kuyruk>.beklenti.json")
    p.add_argument("--yetim-disla", action="store_true", help="aynı varyant+seed'de rc=0 koşum varsa rc≠0 olanı düş")
    a = p.parse_args()
    B = _j(a.beklenti or WS / "kuyruk" / f"{a.kuyruk}.beklenti.json")
    TK, ALAN, TEYIT, TKQ = B.get("_tek_kosum", {}), B.get("_alan", {}), B.get("_teyit", {}), B.get("_teyit_kuyruk", {})
    K = kosumlar({a.kuyruk, *a.ek_kuyruk}, a.asama)
    if not K:
        print("VERİ YOK"); return 3
    bul = []
    if a.yetim_disla:
        ok_ks = {(c["varyant"], int(c["seed"])) for _, c, dn in K if dn.get("rc") == 0}
        dus = [(d, c, dn) for d, c, dn in K if dn.get("rc") != 0 and (c["varyant"], int(c["seed"])) in ok_ks]
        for d, c, dn in dus:
            bul.append(("BİLGİ", c["run_id"], f"yeniden koşulmuş yetim düşüldü (rc={dn.get('rc')})"))
        K = [x for x in K if x not in dus]
    say = {}
    for _, c, dn in K:
        say.setdefault((c["varyant"], int(c["seed"])), []).append(c["run_id"])
    for (v, s), L in say.items():
        if len(L) > 1:
            bul.append(("İHLAL", f"{v}/s{s}", f"{len(L)} koşum (tam 1 beklenir): {L}"))
    man = _j(WS / "data" / "data_manifest_v3.json")["veri"]
    den = _j(DEN).get("v3", {}) if DEN.exists() else {}
    valtxt, havuz = {}, {}
    idx_dir = {}
    for d, cfg, dn in sorted(K, key=lambda x: (x[1]["varyant"], int(x[1]["seed"]))):
        v, s = cfg["varyant"], int(cfg["seed"])
        key = f"{v}/s{s}"
        if dn.get("rc") != 0 or not (d / "metrics.json").exists():
            bul.append(("İHLAL", key, f"rc={dn.get('rc')} (metrik yok ya da .done yok)")); continue
        m, sj = _j(d / "metrics.json"), _j(d / "secim.json")
        tk = [k for k in m if k.startswith("test_")]
        if tk:
            bul.append(("İHLAL", key, f"metrics.json'da test anahtarı: {tk}"))
        veri = sj["veri"]
        if veri not in havuz:
            havuz[veri] = pd.read_parquet(WS / "data" / veri / "pool.parquet").reset_index(drop=True)
            valtxt[veri] = set(pd.read_parquet(WS / "data" / veri / "val.parquet", columns=["text"]).text.map(_norm))
        hidx = [int(i) for i in sj["havuz_idx"]]
        idx_dir[key] = (d, hidx, m, cfg)
        # (c) seçim
        sb = sorted(int(x) for x in sj["sinif_basina"].values())
        ok = len(hidx) == 16 and len(set(hidx)) == 16 and sb == [8, 8]
        bul.append(("OK" if ok else "İHLAL", key, f"seçim |{len(hidx)}|, tekrarsız {len(set(hidx)) == len(hidx)}, sınıf başına {sb}"))
        kv = len({_norm(t) for t in havuz[veri].text.values[hidx]} & valtxt[veri])
        sz = man[veri].get("sizinti_son", {})
        kt0 = int(sz.get("havuz_kesisim_test", -1)) == 0 and int(sz.get("havuz_kesisim_test_tam", 0)) == 0
        bul.append(("OK" if kv == 0 and kt0 else "İHLAL", key, f"seçilen∩val = {kv}; ∩test = ∅ (manifest havuz∩test = {sz.get('havuz_kesisim_test')})"))
        # (d) CPU yeniden üretim
        kol = "kmeans" if sj.get("secim") == "kmeans" else ("rastgele" if sj.get("secim") == "rastgele" else None)
        cpu = (den.get(veri, {}).get(kol) or {}).get(f"s{s}") if kol else None
        if cpu is None:
            bul.append(("İHLAL" if kol == "kmeans" else "BİLGİ", key, f"CPU yeniden üretim kaydı yok ({DEN.name}, {kol} s{s})"))
        else:
            ok = [int(i) for i in cpu] == hidx
            bul.append(("OK" if ok else "İHLAL", key, f"havuz_idx {'=' if ok else '≠'} CPU yeniden üretimi (kart 0b)"))
        # (b) tek koşum
        acc = float(m["val_accuracy"])
        sn = TK.get(v)
        if sn is None:
            bul.append(("İHLAL", key, "beklentide _tek_kosum sınırı yok"))
        else:
            if acc > sn["ust"]:
                bul.append(("İHLAL", key, f"val_accuracy {acc:.4f} > üst {sn['ust']} → DUR, sızıntı soruşturması (kart sırası)"))
            elif acc < sn["alt"]:
                bul.append(("İHLAL", key, f"val_accuracy {acc:.4f} < alt {sn['alt']} → teşhis (etiket eşlemesi/metin alanı)"))
            else:
                bul.append(("OK", key, f"val_accuracy {acc:.4f} ∈ [{sn['alt']}, {sn['ust']}]"))
            if "val_macro_f1_alt" in sn:
                f1 = float(m["val_macro_f1"])
                ok = sn["val_macro_f1_alt"] <= f1 <= sn.get("val_macro_f1_ust", 1.0)
                bul.append(("OK" if ok else "SARI", key, f"val_macro_f1 {f1:.4f} {'∈' if ok else '∉'} [{sn['val_macro_f1_alt']}, "
                                                         f"{sn.get('val_macro_f1_ust', 1.0)}]" + ("" if ok else " → sabit tahmin teşhisi; ölçüm geçerli (kart)")))
        # (f)
        loss = m.get("govde_son_loss")
        if loss is None or not math.isfinite(float(loss)):
            bul.append(("İHLAL", key, f"govde_son_loss={loss} (NaN/ıraksama)"))
        # (e) alanlar
        for k, bek in ALAN.get(v, {}).items():
            if "." in k:
                a1, a2 = k.split(".", 1)
                x = (sj.get(a1) or {}).get(a2) if isinstance(sj.get(a1), dict) else None
            else:
                x = m.get(k, sj.get(k))
            ok = (x is not None and bek[0] <= float(x) <= bek[1]) if isinstance(bek, list) else x == bek
            bul.append(("OK" if ok else "İHLAL", key, f"{k}={x!r} (beklenen {bek!r})"))
    # (g) teyit
    for tkey, akey in TEYIT.items():
        if tkey not in idx_dir:
            bul.append(("İHLAL", tkey, "teyit koşumu yok/başarısız")); continue
        av, as_ = akey.split("/s")
        aq = TKQ.get(akey)
        asl = [d for d, c, dn in ((d, _j(d / "config.json"), d / ".done") for d in (WS / "runs").glob(f"*_{av}_s{as_}"))
               if c.get("varyant") == av and int(c.get("seed")) == int(as_) and (aq is None or c.get("kuyruk") == aq)
               and dn.exists() and _j(dn).get("rc") == 0 and int(c.get("asama", 3)) == 3]
        if len(asl) != 1:
            bul.append(("İHLAL", tkey, f"asıl {akey} (kuyruk {aq}) rc=0 koşum {len(asl)} adet")); continue
        asil = asl[0]
        dt, hidx, m1, c1 = idx_dir[tkey]
        m2, c2 = _j(asil / "metrics.json"), _j(asil / "config.json")
        K_ = {b: m1.get(b) is not None and m1.get(b) == m2.get(b) for b in ("val_accuracy", "val_macro_f1", "val_mcc")}
        K_["preds_val_sha"] = _sha(dt / "preds_val.csv") == _sha(asil / "preds_val.csv") is not None
        K_["havuz_idx"] = hidx == [int(i) for i in _j(asil / "secim.json")["havuz_idx"]]
        K_["komut_out_haric"] = _out_haric(c1.get("komut")) == _out_haric(c2.get("komut"))
        ok = all(K_.values())
        bul.append(("OK" if ok else "İHLAL", tkey, f"teyit vs {asil.name}: " + ", ".join(f"{k}={x}" for k, x in K_.items())
                    + f" → {'BİREBİR' if ok else 'FARKLI'} (preds_test SHA: v2_test_ac_h26.py hash-teyit)"))
    ihlal = [b for b in bul if b[0] == "İHLAL"]; sari = [b for b in bul if b[0] == "SARI"]
    karar = "İHLAL" if ihlal else ("GEÇTİ (SARI teşhis notlu)" if sari else "GEÇTİ")
    ad = "+".join([a.kuyruk, *a.ek_kuyruk])
    L = [f"# H26 tek-koşum kapısı — kuyruk `{ad}` aşama {a.asama} → **{karar}**", "",
         f"*scripts/denetim_h26_kosum.py · beklenti {Path(a.beklenti or WS / 'kuyruk' / f'{a.kuyruk}.beklenti.json').name} · "
         "test dosyası açılmadı (∩test manifestten).*", "", "| seviye | koşum | bulgu |", "|---|---|---|"]
    L += [f"| {x} | {y} | {z} |" for x, y, z in bul if x != "OK"]
    L += ["", f"OK satırı: {sum(1 for b in bul if b[0] == 'OK')} · koşum: {len(K)}"]
    out = WS / "sonuclar" / f"tek-kosum-{ad}-asama{a.asama}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print("rapor:", out)
    return 2 if ihlal else (1 if sari else 0)


if __name__ == "__main__":
    sys.exit(main())
