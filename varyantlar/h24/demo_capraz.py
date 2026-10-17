# -*- coding: utf-8 -*-
"""H24 demo çapraz denetimi (YALNIZ RAPOR; dosya değiştirmez).

1) kaynak=yerel-cpu girdileri: SetFit koşumu (runs/*_<kol>_<veri>_s<k>, rc=0, aşama 3) artık varsa secim.json ile
   havuz_idx (sıra dahil) + etiketler + secim/veri/seed/n_shot birebir mi? (dosya sha'sı secim_sure_sn yüzünden
   farklı olabilir — beklenen; karşılaştırma anahtarı havuz_idx_sha256.)
2) kaynak=setfit girdileri: demolar/<..>.json sha256 = manifest = kaynak koşumun secim.json sha256 mi?
3) Kaggle ICL koşumları varsa (runs/*_icl_<kol>_<veri>_s<k>/metrics.json): demo_havuz_idx_sha256 = manifest mi?
Eşleşen yerel girdileri SetFit kopyasına çevirmek için: python varyantlar/h24/demo_hazirla.py --guncelle
Çıkış: 0 hepsi tutarlı (bekleyen olabilir) · 2 UYUŞMAZ var
Kullanım: python varyantlar/h24/demo_capraz.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_hazirla as dh  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main():
    man = json.loads(dh.MANIFEST.read_text(encoding="utf-8"))
    G = man["girdiler"]
    rc, say = 0, {"yerel_eslesti": 0, "yerel_bekliyor": 0, "yerel_UYUSMAZ": 0, "setfit_tutarli": 0, "setfit_TUTARSIZ": 0,
                  "icl_tutarli": 0, "icl_UYUSMAZ": 0}
    for k, e in sorted(G.items()):
        kol = k.split("_")[0]
        v = k[len(kol) + 1:k.rindex("_s")]
        s = int(k.rsplit("_s", 1)[1])
        hedef = dh.DEMO / e["dosya"]
        ad = dh.setfit_kosumlari(kol, v, s)
        if e["kaynak"] == "yerel-cpu":
            if not ad:
                say["yerel_bekliyor"] += 1; continue
            c = dh.capraz(hedef, ad[0] / "secim.json")
            if c["eslesme"]:
                say["yerel_eslesti"] += 1
                print(f"EŞLEŞTİ  {k} ↔ {ad[0].name} (dosya sha eşit: {c['dosya_sha_esit']})")
            else:
                say["yerel_UYUSMAZ"] += 1; rc = 2
                print(f"UYUŞMAZ  {k} ↔ {ad[0].name}: {c['farkli_alanlar']} ∩={c['kesisim']}/{c['n']}")
        else:
            ok = hedef.exists() and dh.sha_dosya(hedef) == e["sha256"] and ad and ad[0].name == e["kaynak_run_id"] \
                and dh.sha_dosya(ad[0] / "secim.json") == e["sha256"]
            say["setfit_tutarli" if ok else "setfit_TUTARSIZ"] += 1
            if not ok:
                rc = 2; print(f"TUTARSIZ {k} (setfit kopyası; kaynak {e['kaynak_run_id']})")
        for d in sorted((dh.DW / "runs").glob(f"*_icl_{kol}_{v}_s{s}")):
            m = d / "metrics.json"
            if not m.exists():
                continue
            x = json.loads(m.read_text(encoding="utf-8")).get("demo_havuz_idx_sha256")
            if x == e["havuz_idx_sha256"]:
                say["icl_tutarli"] += 1
            else:
                say["icl_UYUSMAZ"] += 1; rc = 2
                print(f"ICL UYUŞMAZ {d.name}: koşum demo sha {x} ≠ manifest {e['havuz_idx_sha256']} (kaynak {e['kaynak']})")
    print("[demo_capraz]", json.dumps(say, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
