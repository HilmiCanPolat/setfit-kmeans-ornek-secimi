# -*- coding: utf-8 -*-
"""H26 ön-kayıtlı karar kuralının VAL üzerinde mekanik hesabı (Aile 7). Kart: hipotezler/H26.md (DEĞİŞTİRİLMEZ).
Kart: "Val: aynı hesap val ile yapılır, 'val ↔ test tutarlılığı' tablosuna girer; kararı test belirler." Bu betik o val
hesabıdır; H26 KARARI DEĞİLDİR (karar açılış-5'te scripts/v2_test_ac_h26.py ile test üzerinde).

Analiz yolu açılış betiğiyle BİREBİR aynıdır: scripts/v2_test_ac_h26.py modül olarak içe aktarılır (eşleme kuralı,
(0)/(0b)/(0c), eşli t + Holm-k, Glass-Δ toplu Wilcoxon (method="auto"), HL, d̄, TOST ±0.5, (2)–(6) karar dalları,
görülmemiş eşikler (1), Aile 7b Brown–Forsythe, duyarlılık S1–S5). İçe aktarılan betiğin sha256'sı çıktıya yazılır.
  - Birincil metrik: enron accuracy; amzcf MCC (preds_val.csv'den sklearn.matthews_corrcoef; metrics.json val_mcc ile
    çapraz denetlenir); imdb accuracy. Puan = 100 × metrik.
  - imdb kipi iki biçimde raporlanır (açılış kipi şef/kullanıcı kararı): "betimsel" (Aile 7 = enron + amzcf, k = 2;
    imdb Holm'suz betimsel) ve "aile" (kart S-D satırı: k = 3, Holm3, sayım 2/2).

YALNIZ VAL: test_kilitli.json / preds_test_kilitli.csv / test.parquet hiçbir hesapta OKUNMAZ (yalnız varlıkları eşlemede
denetlenir). GPU kullanılmaz. Ön koşul: h26-r ve h26-k aşama 3 BİTTİ (kmeans kolu yoksa betik düzgün hata verir, rc 3).
Çıktı: sonuclar/h26-tahlil.{json,md}.
Kuru sınama: --sahte <senaryo> (kmeans val'i baseline val'den sahte üretilir; çıktı yalnız --cikti yoluna, sonuclar/'a yazılmaz).
Kullanım: env/.venv/Scripts/python.exe scripts/tahlil_h26.py [--sahte GENELLENİR --cikti <scratch>/x]
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WS = Path(__file__).resolve().parents[1]
AC = WS / "scripts" / "v2_test_ac_h26.py"
VERILER = ["enron", "amzcf", "imdb"]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ac_yukle():
    spec = importlib.util.spec_from_file_location("v2_test_ac_h26", AC)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_anahtari(o):
    if isinstance(o, dict):
        return sum((str(k).startswith("test_") and k != "test_anahtari_sayisi") + test_anahtari(x) for k, x in o.items())
    if isinstance(o, list):
        return sum(test_anahtari(x) for x in o)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sahte", default=None, help="kuru sınama senaryosu (v2_test_ac_h26.SAHTE_SENARYO anahtarı)")
    p.add_argument("--cikti", default=None, help="(--sahte ile zorunlu) çıktı kökü, uzantısız; sonuclar/ altına yazılamaz")
    a = p.parse_args()
    A = ac_yukle()
    if a.sahte and (not a.cikti or Path(a.cikti).resolve().parent == (WS / "sonuclar").resolve()):
        raise SystemExit("HATA: --sahte yalnız sonuclar/ dışındaki bir --cikti yoluyla.")
    if a.sahte and a.sahte not in A.SAHTE_SENARYO:
        raise SystemExit(f"HATA: senaryo ∈ {list(A.SAHTE_SENARYO)}")

    O_ = A.on_kosullar(VERILER)
    eksik = {}
    for s in O_["sorun"]:
        var = s.split(" ")[0]
        if "EKSİK" in s:
            eksik.setdefault(var, 0)
            eksik[var] += "EKSİK" in s
    diger = [s for s in O_["sorun"] if "EKSİK" not in s and not s.startswith("(0)")]
    if O_["sorun"] and not a.sahte:
        print("TAHLİL YAPILMADI — eşleme tamamlanmadı (h26-k bitmeden çalıştırılmaz):")
        for v, n in sorted(eksik.items()):
            print(f"  {v}: {n}/20 seed eksik")
        for s in diger:
            print("  SORUN:", s)
        return 3
    if diger:
        raise SystemExit("HATA (sahte modda da): " + "; ".join(diger))

    if a.sahte:
        import numpy as np
        Mb = {v: {"baseline": O_["M"][v]["baseline"], "kmeans": {}} for v in VERILER}
        Ov, uy = A.val_olc(Mb, VERILER)
        Ov = {v: {"baseline": x["baseline"]} for v, x in Ov.items()}
        rng = np.random.default_rng(A.SAHTE_RNG)
        jok = {v: True for v in VERILER}
        R = {kip: A.analiz(A.sahte_O(Ov, a.sahte, kip, rng), kip, jok, sahte=True) for kip in ("betimsel", "aile")}
        ozet0, inc0 = {}, ["SAHTE: (0b)/(0c) kmeans kolu olmadan hesaplanmadı"]
    else:
        Ov, uy = A.val_olc(O_["M"], VERILER)
        ozet0, inc0 = O_["ozet0"], O_["inc0"]
        jok = {v: o["jaccard_gecti"] for v, o in ozet0.items()}
        R = {kip: A.analiz(Ov, kip, jok, sahte=False) for kip in ("betimsel", "aile")}
    run_id = {v: {kol: {f"s{s}": k["run_id"] for s, k in sorted(O_["M"][v][kol].items())} for kol in A.KOLLAR} for v in VERILER}
    zaman = datetime.now().isoformat(timespec="seconds")
    C = dict(kart="hipotezler/H26.md", kart_sha256=_sha(WS / "hipotezler" / "H26.md"), zaman=zaman, sahte=a.sahte,
             analiz_betigi="scripts/v2_test_ac_h26.py", analiz_betigi_sha256=_sha(AC), split="val",
             asamaV=O_["asamaV"], yetim_dislanan=O_["notlar"], ob_oc=ozet0, incele_0=inc0, val_capraz_uyari=uy,
             run_id=run_id, imdb_betimsel=R["betimsel"], imdb_aile=R["aile"],
             not_="VAL hesabı; H26 kararı test (açılış-5) ile verilir. test_* dosyaları okunmadı.")
    C["test_anahtari_sayisi"] = test_anahtari(C)
    if C["test_anahtari_sayisi"]:
        raise SystemExit(f"HATA: çıktıda test_ anahtarı ({C['test_anahtari_sayisi']}) — yazılmadı.")
    kok = Path(a.cikti) if a.sahte else WS / "sonuclar" / "h26-tahlil"
    kok.with_suffix(".json").write_text(json.dumps(C, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    ek = f" [SAHTE: {a.sahte}]" if a.sahte else ""
    md = [f"# H26 val tahlili — Aile 7 (hipotezler/H26.md; karar TEST'te){ek}", "",
          f"*{zaman} · scripts/tahlil_h26.py · analiz yolu scripts/v2_test_ac_h26.py sha256 {_sha(AC)[:16]}… · "
          f"yalnız val; test_* okunmadı · Aşama V: {O_['asamaV']}*", "",
          "## (0) mekanik / (0b) tek değişken / (0c) seed bağlılığı", ""]
    md += [f"- {v}: komut {o['komut_ayni']}/{o['n']}, eğitim alanları {o['alan_ayni']}/{o['n']}, havuz_idx = CPU yeniden üretim "
           f"{o['cpu_birebir']}/{o['cpu_n']}, 8/sınıf {o['n8']}/{2 * o['n']}, Jaccard kmeans {o['jaccard'].get('kmeans')}, "
           f"baseline {o['jaccard'].get('baseline')} → (0c) {'GEÇTİ' if o['jaccard_gecti'] else 'GEÇMEDİ'}" for v, o in ozet0.items()]
    md += [f"- İNCELE: {x}" for x in inc0] + [f"- yetim/dışlanan: {x}" for x in O_["notlar"]]
    md += [f"- val çapraz (preds_val ↔ metrics): {len(uy)} uyuşmazlık" + (f" — {uy[:3]}" if uy else "")]
    for kip, bas in (("betimsel", "Kip A — imdb betimsel (Aile 7 = enron + amzcf, k = 2)"),
                     ("aile", "Kip B — imdb ailede (kart S-D: k = 3, Holm3, sayım 2/2)")):
        govde = A.rapor_md(dict(R[kip], kaynak="scripts/tahlil_h26.py (val)", zaman=zaman, betik_sha256=_sha(AC)), ek, test=False)
        md += ["", f"## {bas}", ""] + govde.split("\n")[2:]
    kok.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    for kip in ("betimsel", "aile"):
        B = R[kip]["birincil"]; T = B["toplu"]
        print(f"[val · imdb {kip}] k = {B['k']} → {B['karar']} · P_top {T['p']:.3g} HL {T['HL']:+.3f} d̄ {T['d_ort']:+.3f} · "
              f"TOST {[round(x, 3) for x in B['tost']['ga90']]} · Δ: " + ", ".join(f"{v} {e['D']:+.2f}" for v, e in B["veri"].items())
              + (f" · bayrak {len(R[kip]['esikler'])}" if R[kip]["esikler"] else ""))
    print("yazıldı:", kok.with_suffix(".md"), "(+ .json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
