#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
k5_test_ac.py — K5 test kilidini TEK SEFER açan, önceden yazılmış (ön-kayıtlı) betik.

Tasarım: sonuclar/k5-hazirlik.md §2–3 (kollar, Holm aileleri, A+ determinizm teyidi).
Sözleşme: deney-sozlesmesi.md §K5 D1 "Test bir kez", D2 istatistik.

Alt komutlar (sıra önemli):
  1) hash-teyit --teyit-kosumlari <dizin...>
       A+ determinizm teyidi. `-test` son ekli yeniden koşumların (kuyruk k5-teyit) preds_test_kilitli.csv
       dosyasının SHA-256'sını asıl koşumunkiyle karşılaştırır; ayrıca val_accuracy (bit-bit), preds_val.csv
       SHA-256 ve secim.json havuz_idx eşitliği. Test DEĞERİ HESAPLAMAZ, test dosyasını ayrıştırmaz
       (yalnız bayt hash'i). Çıktı: sonuclar/k5-hash-teyit.json + .md. `ac`tan ÖNCE koşulur.
  2) ac --onay "<kullanıcı onayı: tarih/kanal>" [--oncelik3] [--teyitsiz]
       Test kilidini açar: kolların preds_test_kilitli.csv dosyalarından test accuracy + macro-F1
       (val ile aynı kod), Holm aileleri, literatür çıpası. Çıktı: sonuclar/test-sonuclari.json + .md,
       bayrak sonuclar/.test_kilidi_acildi. Bayrak varsa REDDEDER (ikinci koşum yok).
  --kuru (her iki alt komutla): yalnız eşleme/varlık denetimi; test dosyalarının yalnız VARLIĞI ve sayısı
       denetlenir, içerik okunmaz/hash'lenmez; bayrak yazılmaz.

Koşum eşleme kuralı (runs/*/config.json):
  - config.varyant == "<kol>_<veri>" BİREBİR ve config.seed == s (duman_/onucus_/regr_/minilm_/-test vb.
    varyantlar böylece doğal olarak dışlanır; ayrıca açıkça sayılır).
  - Geçerli = .done var, rc == 0, metrics_var, config.kuyruk dolu (kuyruk koşumu), preds_val.csv ve
    preds_test_kilitli.csv VAR. rc≠0 (yetim/zaman/metrik yok) ve kuyruksuz (foreground) koşumlar dışlanır.
  - Aynı varyant+seed'de >1 geçerli koşum: val_accuracy ve preds_val.csv SHA-256 hepsinde aynıysa EN SON
    (run_id zaman damgası en büyük) kuyruk koşumu alınır ve not düşülür; farklıysa TUTARSIZLIK → DUR
    (ac reddedilir). `ac` aşamasında ayrıca preds_test_kilitli.csv hash'leri de karşılaştırılır.

Çalıştırma (deney Python'u): env/.venv/Scripts/python.exe scripts/k5_test_ac.py ac --kuru
"""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
SONUC = WS / "sonuclar"
BAYRAK = SONUC / ".test_kilidi_acildi"
TEYIT_JSON = SONUC / "k5-hash-teyit.json"

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# ÖN-KAYIT: KOLLAR VE AİLELER (kullanıcı kararıyla YALNIZ BURADA değişir; `ac` koşulduktan sonra değişmez)
# ═════════════════════════════════════════════════════════════════════════════════════════════════
VERILER = ["sst2", "cr", "trec", "agnews"]
V3 = ["cr", "trec", "agnews"]                       # 2×2 ablasyon verileri (H04/H10)
S0 = list(range(0, 10))                             # tur 1 seed'leri (kazananın seçildiği yarı)
S1 = list(range(10, 20))                            # taze seed'ler (yansız yarı)
S20 = S0 + S1

# kol adı → parçalar [(varyant şablonu, seed listesi)], veriler, öncelik
KOLLAR = {
    # Öncelik 1 — zorunlu
    "kmeans":      dict(parcalar=[("kmeans_{v}", S20)], veriler=VERILER, oncelik=1),
    "R20":         dict(parcalar=[("baseline_{v}", S0), ("rastgele_taze_{v}", S1)], veriler=VERILER, oncelik=1),
    # Öncelik 2 — önerilen (K0 = rastgele_taze s10–19, R20'nin alt kümesi; ayrı dosya açılmaz)
    "vekil8":      dict(parcalar=[("vekil8_{v}", S20)], veriler=VERILER, oncelik=2),
    "kmeansrast":  dict(parcalar=[("kmeansrast_{v}", S1)], veriler=V3, oncelik=2),
    "tipik8":      dict(parcalar=[("tipik8_{v}", S1)], veriler=V3, oncelik=2),
    # Öncelik 3 — isteğe bağlı (--oncelik3), Holm DIŞI, yalnız betimsel rapor
    "temiz10":     dict(parcalar=[("temiz10_{v}", S20)], veriler=["agnews"], oncelik=3),
    "kmeanstemiz": dict(parcalar=[("kmeanstemiz_{v}", S1)], veriler=VERILER, oncelik=3),
    "vekil8min":   dict(parcalar=[("vekil8min_{v}", S0)], veriler=VERILER, oncelik=3),
}
# Türetilmiş kollar (dosya açmaz; başka kolun seed alt kümesi): ad → (kaynak kol, seed'ler)
TURETILMIS = {"K0": ("R20", S1), "baseline10": ("R20", S0), "kmeans1019": ("kmeans", S1), "kmeans0009": ("kmeans", S0)}

ALFA = 0.05
PRATIK_MARJ_PUAN = 0.5   # "anlamlı" (D2) = Holm-düzeltilmiş eşli t p < ALFA VE Δ ≥ bu marj (H03b TUT: Δ̄ ≥ +0.5 puan)

AILELER = [
    dict(ad="Aile 1 (birincil)", kol="kmeans", ref="R20", veriler=VERILER, seedler=S20, holm=4, toplu_z=True,
         yarilar=True, aciklama="kmeans ↔ R20, n=20 seed-eşli, eşli t + Wilcoxon, Holm4; toplu 80-çift z-Wilcoxon"),
    dict(ad="Aile 2 (ikincil)", kol="vekil8", ref="R20", veriler=VERILER, seedler=S20, holm=4, toplu_z=False,
         yarilar=True, aciklama="vekil8 ↔ R20, n=20 seed-eşli, Holm4"),
    dict(ad="Aile 3 (ablasyon)", karsilastirmalar=[("kmeansrast", "K0", v) for v in V3] + [("tipik8", "K0", v) for v in V3],
         seedler=S1, holm=6, aciklama="kmeansrast, tipik8 ↔ K0 (s10–19) {CR, TREC, AG}, Holm6"),
]
# Tek ön-kayıtlı etkileşim testi (Holm dışı, tek test): I = (kmeans − tipik8) − (kmeansrast − K0), s10–19
ETKILESIM = dict(veri="trec", seedler=S1, test="eşli t: (kmeans−tipik8) vs (kmeansrast−K0)",
                 kaynak="H10 kartı (val: I_TREC +9.91, p 1.1e−4)")
# Öncelik 3 betimsel karşılaştırmalar (Holm dışı)
ONCELIK3 = [
    dict(kol="temiz10", ref="R20", veriler=["agnews"], seedler=S20, kuyruk=True, not_="H01/H07: yalnız AG min/kuyruk iddiası"),
    dict(kol="kmeanstemiz", ref="kmeans1019", veriler=VERILER, seedler=S1, kuyruk=False, not_="H08 ÖLDÜR (başarısız deneme)"),
    dict(kol="vekil8min", ref="baseline10", veriler=VERILER, seedler=S0, kuyruk=False, not_="H06 anti-vekil (s0–9)"),
]
# Literatür çıpası (notlar/literatur-cipa.md §2; Tunstall ve ark. 2022 arXiv:2209.11055 Tablo 2, N=8, SetFit_MPNet)
LITERATUR = {
    "cr":     dict(ort=88.5, std=1.9, kaynak="Tunstall 2022 T2 (10 bölme); Pauli 2023 T2: 89.6 ± 1.5"),
    "agnews": dict(ort=82.9, std=2.8, kaynak="Tunstall 2022 T2 (10 bölme); Pauli 2023 T2: 82.8 ± 2.4"),
}
CR_N64 = dict(deger=90.4, std=0.6, kaynak="Tunstall 2022 T2 SetFit_MPNet CR N=64 (k5-hazirlik §4; Holm dışı, betimsel)")

# A+ teyit: beklenen yeniden koşumlar (asıl varyant, seed) — varyant adı "<asıl>-test"
TEYIT_BEKLENEN = [(f"{k}_{v}", 10) for v in VERILER for k in ("kmeans", "rastgele_taze")]

DISLA_ONEKLER = ("duman_", "onucus_", "regr_")
# ═════════════════════════════════════════════════════════════════════════════════════════════════

KILITLI_CSV = "preds_test_kilitli.csv"
KILITLI_JSON = "test_kilitli.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jyukle(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def atomik_yaz(p: Path, metin: str):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(metin, encoding="utf-8")
    os.replace(tmp, p)


# ───────────────────────── koşum envanteri (test içeriğine dokunmaz) ─────────────────────────
def envanter():
    """(varyant, seed) → [kayıt]; kayıt: run_id, dir, kuyruk, rc, metrics_var, val, kilitli dosya varlığı."""
    E = {}
    for d in sorted(RUNS.iterdir()):
        cfg = d / "config.json"
        if not d.is_dir() or not cfg.exists():
            continue
        c = jyukle(cfg)
        dn = d / ".done"
        D = jyukle(dn) if dn.exists() else {}
        m = D.get("metrics") or {}
        k = dict(run_id=c.get("run_id", d.name), dir=d, kuyruk=c.get("kuyruk"), asama=c.get("asama"),
                 rc=D.get("rc") if dn.exists() else None, metrics_var=bool(D.get("metrics_var")),
                 val=m.get("val_accuracy"), val_f1=m.get("val_macro_f1"),
                 preds_val=(d / "preds_val.csv").exists(), kilitli_csv=(d / KILITLI_CSV).exists(),
                 kilitli_json=(d / KILITLI_JSON).exists(), komut=c.get("komut"))
        E.setdefault((c["varyant"], int(c["seed"])), []).append(k)
    return E


def gecerli_mi(k):
    return (k["rc"] == 0 and k["metrics_var"] and k["kuyruk"] and k["val"] is not None
            and k["preds_val"] and k["kilitli_csv"])


def sec(E, varyant, seed):
    """Kural: geçerli koşumlar; >1 ise val + preds_val hash aynıysa en son, değilse TUTARSIZ."""
    adaylar = E.get((varyant, seed), [])
    gec = sorted([k for k in adaylar if gecerli_mi(k)], key=lambda k: k["run_id"])
    disl = [k for k in adaylar if not gecerli_mi(k)]
    notlar = [f"dışlandı {k['run_id']} (rc={k['rc']}, kuyruk={k['kuyruk']}, kilitli_csv={k['kilitli_csv']})" for k in disl]
    if not gec:
        return None, "EKSİK", notlar
    if len(gec) > 1:
        vals = {k["val"] for k in gec}
        hs = {sha256(k["dir"] / "preds_val.csv") for k in gec}
        if len(vals) > 1 or len(hs) > 1:
            return None, "TUTARSIZ", notlar + [f"{len(gec)} geçerli koşum val/preds_val farklı: "
                                                + ", ".join(f"{k['run_id']}={k['val']}" for k in gec)]
        notlar.append(f"{len(gec)} geçerli koşum (val + preds_val bit-bit aynı) → en son alındı: {gec[-1]['run_id']}")
        return gec[-1], "TAMAM*", notlar + [f"_ikiz:{k['run_id']}" for k in gec[:-1]]
    return gec[0], "TAMAM", notlar


def acilacak_kollar(oncelik3):
    return [ad for ad, K in KOLLAR.items() if K["oncelik"] <= 2 or oncelik3]


def esleme(E, kollar):
    """kol → veri → {seed: kayıt}; durumlar ve sorun listesi."""
    M, sorunlar, satirlar = {}, [], []
    for ad in kollar:
        K = KOLLAR[ad]
        M[ad] = {}
        for v in K["veriler"]:
            M[ad][v] = {}
            for sablon, seedler in K["parcalar"]:
                var = sablon.format(v=v)
                beklenen = len(seedler)
                eksik, tutarsiz, ikiz, disl_n = [], [], [], 0
                for s in seedler:
                    k, durum, notlar = sec(E, var, s)
                    disl_n += sum(1 for n in notlar if n.startswith("dışlandı"))
                    if durum == "EKSİK":
                        eksik.append(s)
                    elif durum == "TUTARSIZ":
                        tutarsiz.append((s, notlar[-1]))
                    else:
                        M[ad][v][s] = k
                        if durum == "TAMAM*":
                            ikiz.append((s, [n for n in notlar if not n.startswith("_ikiz")][-1]))
                # beklenen seed kümesi dışındaki geçerli koşumlar (fazla)
                fazla = sorted({s for (vv, s), ks in E.items() if vv == var and s not in seedler
                                and any(gecerli_mi(x) for x in ks)})
                onekli = sum(len(ks) for (vv, s), ks in E.items()
                             if vv in tuple(o + var for o in DISLA_ONEKLER) and s in seedler)
                bulunan = beklenen - len(eksik) - len(tutarsiz)
                satirlar.append(dict(kol=ad, veri=v, varyant=var, seed=f"s{seedler[0]}–{seedler[-1]}",
                                     beklenen=beklenen, eslesen=bulunan, eksik=eksik, tutarsiz=tutarsiz,
                                     ikiz=ikiz, fazla_seed=fazla, disl_rc_kuyruksuz=disl_n, onekli_dislanan=onekli))
                if eksik:
                    sorunlar.append(f"{var}: eksik seed {eksik}")
                for s, n in tutarsiz:
                    sorunlar.append(f"{var} s{s}: TUTARSIZ — {n}")
    return M, sorunlar, satirlar


# ───────────────────────── metrik (val ile AYNI kod: rakip_kos.py satır ~272–275) ─────────────────────────
def metrik_csv(p: Path):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    df = pd.read_csv(p)
    if not {"label", "pred"} <= set(df.columns):
        raise SystemExit(f"HATA: {p} başlığı beklenmedik (label/pred yok): {list(df.columns)}")
    y, pr = df["label"].to_numpy(), df["pred"].to_numpy()
    acc = float((pr == y).mean())
    f1 = float(f1_score(y, pr, average="macro"))
    return acc, f1, len(df), hashlib.sha256(df["label"].to_numpy().astype("int64").tobytes()).hexdigest(), list(df.columns)


# ───────────────────────── istatistik (tahlil_tur2.py ile aynı tanımlar) ─────────────────────────
def holm(pd_):
    ks = sorted(pd_, key=lambda k: pd_[k]); m = len(ks); out = {}; run = 0
    for i, k in enumerate(ks):
        run = max(run, min(1.0, (m - i) * pd_[k])); out[k] = run
    return out


def wil(d):
    import numpy as np
    from scipy import stats
    nz = d[np.abs(d) > 1e-12]
    return float(stats.wilcoxon(nz).pvalue) if len(nz) > 0 else 1.0


def boot_ci_ort(d, B=10000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    return np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)], [2.5, 97.5]).tolist()


def esli(x, r):
    import numpy as np
    from scipy import stats
    d = x - r
    tp = float(stats.ttest_rel(x, r).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0
    return dict(n=int(len(d)), ort=float(x.mean()), std=float(x.std(ddof=1)), min=float(x.min()),
                ref_ort=float(r.mean()), ref_std=float(r.std(ddof=1)), ref_min=float(r.min()),
                D_puan=float(d.mean() * 100), ci_puan=[c * 100 for c in boot_ci_ort(d)],
                t_p=tp, w_p=wil(d), kazanc=f"{int((d > 1e-12).sum())}/{len(d)}",
                std_oran=float(x.std(ddof=1) / r.std(ddof=1)) if r.std(ddof=1) > 0 else None)


# ───────────────────────── hash-teyit ─────────────────────────
def cmd_hash_teyit(a):
    E = envanter()
    satirlar, hepsi_ok = [], True
    verilen = [Path(x) if Path(x).is_absolute() else (RUNS / x if (RUNS / x).exists() else WS / x)
               for x in (a.teyit_kosumlari or [])]
    gorulen = set()
    for d in verilen:
        r = dict(teyit_dir=str(d))
        try:
            c = jyukle(d / "config.json")
        except Exception as e:
            r.update(durum="HATA", neden=f"config okunamadı: {e}"); satirlar.append(r); hepsi_ok = False; continue
        var, s = c["varyant"], int(c["seed"])
        r.update(teyit_run=c.get("run_id"), varyant=var, seed=s, kuyruk=c.get("kuyruk"))
        if not var.endswith("-test"):
            r.update(durum="HATA", neden="varyant '-test' son ekli değil"); satirlar.append(r); hepsi_ok = False; continue
        asil_var = var[: -len("-test")]
        gorulen.add((asil_var, s))
        asil, durum, notlar = sec(E, asil_var, s)
        if asil is None:
            r.update(durum="HATA", neden=f"asıl koşum {durum}: {notlar}"); satirlar.append(r); hepsi_ok = False; continue
        D = jyukle(d / ".done") if (d / ".done").exists() else {}
        tm = D.get("metrics") or {}
        r.update(asil_run=asil["run_id"], teyit_rc=D.get("rc"))
        kontroller = {}
        kontroller["rc0"] = D.get("rc") == 0
        kontroller["komut_ayni_out_haric"] = _komut_out_haric(c.get("komut")) == _komut_out_haric(asil["komut"])
        kontroller["val_accuracy_bitbit"] = (tm.get("val_accuracy") is not None and tm.get("val_accuracy") == asil["val"])
        kontroller["val_macro_f1_bitbit"] = (tm.get("val_macro_f1") is not None and tm.get("val_macro_f1") == asil["val_f1"])
        pv_t, pv_a = d / "preds_val.csv", asil["dir"] / "preds_val.csv"
        kontroller["preds_val_sha256"] = pv_t.exists() and sha256(pv_t) == sha256(pv_a)
        try:
            kontroller["secim_havuz_idx"] = jyukle(d / "secim.json")["havuz_idx"] == jyukle(asil["dir"] / "secim.json")["havuz_idx"]
        except Exception:
            kontroller["secim_havuz_idx"] = False
        if a.kuru:
            kontroller["preds_test_sha256"] = "KURU: hash alınmadı (yalnız varlık: teyit=%s, asıl=%s)" % (
                (d / KILITLI_CSV).exists(), (asil["dir"] / KILITLI_CSV).exists())
            ok = all(v is True for k, v in kontroller.items() if k != "preds_test_sha256")
        else:
            pt_t, pt_a = d / KILITLI_CSV, asil["dir"] / KILITLI_CSV
            if pt_t.exists() and pt_a.exists():
                ht, ha = sha256(pt_t), sha256(pt_a)
                kontroller["preds_test_sha256"] = ht == ha
                r.update(sha_teyit=ht, sha_asil=ha)
            else:
                kontroller["preds_test_sha256"] = False
            ok = all(v is True for v in kontroller.values())
        r.update(kontroller=kontroller, durum="AYNI" if ok else "FARKLI")
        hepsi_ok &= ok
        satirlar.append(r)
    eksik = [f"{v}_s{s}" for v, s in TEYIT_BEKLENEN if (v, s) not in gorulen]
    if eksik:
        hepsi_ok = False
    sonuc = dict(zaman=datetime.now().isoformat(timespec="seconds"), kuru=bool(a.kuru), gecti=bool(hepsi_ok),
                 beklenen=[f"{v}-test_s{s}" for v, s in TEYIT_BEKLENEN], eksik_teyit=eksik, satirlar=satirlar,
                 not_="Test DEĞERİ hesaplanmadı; preds_test_kilitli.csv yalnız bayt SHA-256 ile karşılaştırıldı.",
                 betik_sha256=sha256(Path(__file__)))
    print(f"hash-teyit: {'GEÇTİ' if hepsi_ok else 'GEÇMEDİ'} — {len(satirlar)} teyit koşumu, eksik {len(eksik)}"
          + (" [KURU: test hash'i alınmadı, dosya yazılmadı]" if a.kuru else ""))
    for r in satirlar:
        print(f"  {r.get('varyant','?')} s{r.get('seed','?')}: {r['durum']} {r.get('neden','')} "
              + " ".join(f"{k}={v}" for k, v in (r.get('kontroller') or {}).items()))
    if eksik:
        print("  eksik teyit:", ", ".join(eksik))
    if not a.kuru:
        SONUC.mkdir(exist_ok=True)
        atomik_yaz(TEYIT_JSON, json.dumps(sonuc, ensure_ascii=False, indent=2, default=str))
        md = ["# K5 A+ determinizm teyidi (hash)", "", f"*{sonuc['zaman']} · k5_test_ac.py hash-teyit · {sonuc['not_']}*", "",
              f"**Sonuç: {'GEÇTİ' if hepsi_ok else 'GEÇMEDİ'}** ({len(satirlar)} koşum; eksik: {', '.join(eksik) or 'yok'})", "",
              "| Teyit koşumu | Asıl koşum | val bit-bit | preds_val | havuz_idx | komut | preds_test SHA-256 | Durum |",
              "|---|---|---|---|---|---|---|---|"]
        for r in satirlar:
            k = r.get("kontroller") or {}
            md.append(f"| {r.get('teyit_run','?')} | {r.get('asil_run','?')} | {k.get('val_accuracy_bitbit')} | "
                      f"{k.get('preds_val_sha256')} | {k.get('secim_havuz_idx')} | {k.get('komut_ayni_out_haric')} | "
                      f"{k.get('preds_test_sha256')} | {r['durum']} {r.get('neden','')} |")
        atomik_yaz(TEYIT_JSON.with_suffix(".md"), "\n".join(md) + "\n")
        print(f"yazıldı: {TEYIT_JSON} (+ .md)")
    return 0 if hepsi_ok else 2


def _komut_out_haric(komut):
    if not komut:
        return None
    k = list(komut)
    if "--out" in k:
        i = k.index("--out"); del k[i:i + 2]
    return k


# ───────────────────────── ac ─────────────────────────
def kuru_rapor(E, kollar, oncelik3):
    M, sorunlar, satirlar = esleme(E, list(KOLLAR))  # kuru: tüm kolları listele (öncelik 3 dahil)
    print(f"KURU MOD — test içeriğine dokunulmadı. Kilit bayrağı: {'VAR (ac reddedilir)' if BAYRAK.exists() else 'yok'}")
    print(f"Açılacak kollar ({'öncelik 1+2+3' if oncelik3 else 'öncelik 1+2'}): {', '.join(kollar)}")
    print("kol | veri | varyant | seed | eşleşen/beklenen | kilitli_csv var | eksik | ikiz(kural) | fazla seed | dışlanan(rc≠0/kuyruksuz) | önekli dışlanan")
    toplam_dosya = 0
    for r in satirlar:
        kol_acilir = r["kol"] in kollar
        kayitlar = M[r["kol"]][r["veri"]]
        seedler = [int(x) for x in r["seed"][1:].split("–")]
        aralik = range(seedler[0], seedler[1] + 1)
        n_csv = sum(1 for s in aralik if s in kayitlar and kayitlar[s]["kilitli_csv"])
        if kol_acilir:
            toplam_dosya += n_csv
        print(f"{r['kol']}{'' if kol_acilir else ' (açılmaz)'} | {r['veri']} | {r['varyant']} | {r['seed']} | "
              f"{r['eslesen']}/{r['beklenen']} | {n_csv} | {r['eksik'] or '-'} | "
              f"{[f's{s}' for s, _ in r['ikiz']] or '-'} | {r['fazla_seed'] or '-'} | {r['disl_rc_kuyruksuz']} | {r['onekli_dislanan']}")
        for s, n in r["ikiz"]:
            print(f"    ikiz s{s}: {n}")
        for s, n in r["tutarsiz"]:
            print(f"    TUTARSIZ s{s}: {n}")
    print(f"Açılacak kilitli dosya sayısı: {toplam_dosya}")
    _, sorun_acilan, _ = esleme(E, kollar)
    print("Sorun (tüm kollar):", "; ".join(sorunlar) if sorunlar else "yok")
    print("Sorun (açılacak kollar):", "; ".join(sorun_acilan) if sorun_acilan else "yok")
    # teyit durumu
    teyit = [k for ks in E.values() for k in ks if k["kuyruk"] == "k5-teyit"]
    print(f"k5-teyit kuyruğu koşumları: {len(teyit)} (beklenen {len(TEYIT_BEKLENEN)}); hash-teyit sonucu: "
          + (f"VAR, geçti={jyukle(TEYIT_JSON).get('gecti')}" if TEYIT_JSON.exists() else "YOK (ac öncesi gerekli; ya da --teyitsiz)"))
    return 3 if sorun_acilan else 0


def cmd_ac(a):
    if BAYRAK.exists():
        print(f"HATA: test kilidi ZATEN AÇILDI ({BAYRAK}). D1 'test bir kez' — ikinci koşum reddedildi.\n"
              f"Bayrak içeriği:\n{BAYRAK.read_text(encoding='utf-8')}", file=sys.stderr)
        return 4
    E = envanter()
    kollar = acilacak_kollar(a.oncelik3)
    if a.kuru:
        return kuru_rapor(E, kollar, a.oncelik3)

    # ── ön koşullar (hiçbir test dosyası açılmadan)
    if not a.onay:
        raise SystemExit("HATA: --onay \"<kullanıcı onayı: tarih/kanal>\" zorunlu (K5 önkoşul 4).")
    M, sorunlar, satirlar = esleme(E, kollar)
    if sorunlar:
        raise SystemExit("HATA: eşleme eksik/tutarsız, test açılmadı:\n  " + "\n  ".join(sorunlar))
    teyit = jyukle(TEYIT_JSON) if TEYIT_JSON.exists() else None
    if not a.teyitsiz:
        if not teyit or teyit.get("kuru") or not teyit.get("gecti"):
            raise SystemExit("HATA: A+ hash-teyit sonucu yok ya da GEÇMEDİ (sonuclar/k5-hash-teyit.json). "
                             "Önce `hash-teyit` koşun; seçenek A (teyitsiz) için kullanıcı kararıyla --teyitsiz.")

    # ── KİLİT: bayrağı ÖNCE ve münhasır oluştur (yarış/ikinci koşum olmasın); test bundan sonra açılır
    SONUC.mkdir(exist_ok=True)
    bayrak = dict(zaman=datetime.now().isoformat(timespec="seconds"), durum="AÇILIYOR", onay=a.onay,
                  kollar=kollar, oncelik3=bool(a.oncelik3), teyitsiz=bool(a.teyitsiz),
                  aileler=[f["ad"] + ": " + f["aciklama"] for f in AILELER], betik=str(Path(__file__)),
                  betik_sha256=sha256(Path(__file__)),
                  hash_teyit=dict(gecti=teyit.get("gecti"), zaman=teyit.get("zaman")) if teyit else None)
    try:
        fd = os.open(BAYRAK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("HATA: bayrak eşzamanlı oluşturulmuş; reddedildi.", file=sys.stderr); return 4
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(bayrak, ensure_ascii=False, indent=2))

    import numpy as np
    # ── test metrikleri (val ile aynı kod); val ile öz-denetim, başlık doğrulama, test kümesi tutarlılığı
    T, F1, kayit_run, uyari = {}, {}, {}, []
    etiket_hash, ilk_baslik = {}, {}
    for ad in kollar:
        T[ad], F1[ad], kayit_run[ad] = {}, {}, {}
        for v, ss in M[ad].items():
            T[ad][v], F1[ad][v], kayit_run[ad][v] = {}, {}, {}
            for s, k in sorted(ss.items()):
                acc, f1, n, eh, cols = metrik_csv(k["dir"] / KILITLI_CSV)
                if v not in ilk_baslik:
                    ilk_baslik[v] = cols
                    print(f"[başlık doğrulama] {v}: {k['run_id']}/{KILITLI_CSV} sütunlar = {cols}, n = {n}")
                if cols != ilk_baslik[v]:
                    uyari.append(f"{k['run_id']}: başlık farklı {cols}")
                if etiket_hash.setdefault(v, (eh, n)) != (eh, n):
                    raise SystemExit(f"HATA: {k['run_id']} test etiket dizisi/n farklı → test kümesi tutarsız ({v}).")
                vacc, vf1, _, _, _ = metrik_csv(k["dir"] / "preds_val.csv")
                if vacc != k["val"]:
                    uyari.append(f"{k['run_id']}: preds_val'den yeniden hesaplanan val {vacc} ≠ .done {k['val']}")
                tj = k["dir"] / KILITLI_JSON
                if tj.exists():
                    tjv = jyukle(tj).get("test_accuracy")
                    if tjv is None or abs(tjv - acc) > 1e-12:
                        uyari.append(f"{k['run_id']}: test_kilitli.json test_accuracy {tjv} ≠ csv {acc}")
                T[ad][v][s], F1[ad][v][s], kayit_run[ad][v][s] = acc, f1, k["run_id"]
    # ikiz koşumlarda test hash'i de aynı olmalı
    for r in satirlar:
        for s, _ in r["ikiz"]:
            ks = [x for x in E[(r["varyant"], s)] if gecerli_mi(x)]
            if len({sha256(x["dir"] / KILITLI_CSV) for x in ks}) > 1:
                uyari.append(f"TUTARSIZ ikiz {r['varyant']} s{s}: preds_test hash'leri farklı (en son koşum kullanıldı)")

    def dizi(kol, v, seedler, f=T):
        if kol in TURETILMIS:
            kaynak, alt = TURETILMIS[kol]
            seedler = [s for s in seedler if s in alt]
            kol = kaynak
        return np.array([f[kol][v][s] for s in seedler])

    R = dict(zaman=bayrak["zaman"], onay=a.onay, kollar=kollar, metrik="test_accuracy (+ test_macro_f1)",
             pratik_marj_puan=PRATIK_MARJ_PUAN, alfa=ALFA, uyarilar=uyari, aileler=[], kol_ozet={})
    for ad in kollar:
        R["kol_ozet"][ad] = {v: dict(n=len(T[ad][v]), ort=float(np.mean(list(T[ad][v].values()))),
                                     std=float(np.std(list(T[ad][v].values()), ddof=1)) if len(T[ad][v]) > 1 else None,
                                     min=float(min(T[ad][v].values())), f1_ort=float(np.mean(list(F1[ad][v].values()))),
                                     seed_deger={f"s{s}": T[ad][v][s] for s in T[ad][v]},
                                     run_id={f"s{s}": kayit_run[ad][v][s] for s in kayit_run[ad][v]})
                             for v in T[ad]}

    # ── Aile 1–3
    from scipy import stats
    for A in AILELER:
        if "karsilastirmalar" in A:
            kars = A["karsilastirmalar"]
        else:
            kars = [(A["kol"], A["ref"], v) for v in A["veriler"]]
        if any(k not in kollar and k not in TURETILMIS for k, r_, v in kars):
            continue
        S = A["seedler"]
        sonuc = {}
        for kol, ref, v in kars:
            x, r = dizi(kol, v, S), dizi(ref, v, S)
            e = esli(x, r)
            e["f1_D_puan"] = float((dizi(kol, v, S, F1) - dizi(ref, v, S, F1)).mean() * 100)
            if A.get("yarilar"):
                e["yari_s0_9_D_puan"] = float((dizi(kol, v, S0) - dizi(ref, v, S0)).mean() * 100)
                e["yari_s10_19_vs_K0_D_puan"] = float((dizi(kol, v, S1) - dizi("K0", v, S1)).mean() * 100)
            sonuc[f"{kol}↔{ref}|{v}"] = e
        ht = holm({k: e["t_p"] for k, e in sonuc.items()}); hw = holm({k: e["w_p"] for k, e in sonuc.items()})
        for k, e in sonuc.items():
            e["t_p_holm"], e["w_p_holm"] = ht[k], hw[k]
            e["anlamli"] = bool(e["t_p_holm"] < ALFA and e["D_puan"] >= PRATIK_MARJ_PUAN)
        aile = dict(ad=A["ad"], aciklama=A["aciklama"], holm=A["holm"], sonuc=sonuc,
                    D_ort_puan=float(np.mean([e["D_puan"] for e in sonuc.values()])))
        if A.get("toplu_z"):
            z = np.concatenate([(dizi(A["kol"], v, S) - dizi(A["ref"], v, S)) / dizi(A["ref"], v, S).std(ddof=1)
                                for v in A["veriler"]])
            aile["toplu_z_wilcoxon"] = dict(n=int(len(z)), p=wil(z), kazanc=f"{int((z > 1e-12).sum())}/{len(z)}")
        R["aileler"].append(aile)

    # ── etkileşim (tek ön-kayıtlı test)
    if all(k in kollar for k in ("kmeans", "tipik8", "kmeansrast", "R20")):
        v, S = ETKILESIM["veri"], ETKILESIM["seedler"]
        ak, at, ar, a0 = dizi("kmeans", v, S), dizi("tipik8", v, S), dizi("kmeansrast", v, S), dizi("K0", v, S)
        I = (ak - at) - (ar - a0)
        R["etkilesim"] = dict(veri=v, n=int(len(I)), I_puan=float(I.mean() * 100), ci_puan=[c * 100 for c in boot_ci_ort(I)],
                              t_p=float(stats.ttest_rel(ak - at, ar - a0).pvalue), w_p=wil(I),
                              G_puan=float((ak - a0).mean() * 100), R_puan=float((ar - a0).mean() * 100),
                              T_puan=float((at - ak).mean() * 100), test=ETKILESIM["test"], val_kaynak=ETKILESIM["kaynak"])

    # ── öncelik 3 (Holm dışı)
    if a.oncelik3:
        R["oncelik3"] = {}
        for O in ONCELIK3:
            for v in O["veriler"]:
                x, r = dizi(O["kol"], v, O["seedler"]), dizi(O["ref"], v, O["seedler"])
                e = esli(x, r); e["not"] = O["not_"]; e["holm"] = "YOK (betimsel)"
                if O["kuyruk"]:
                    q = max(1, int(round(0.1 * len(x))))
                    e["alt10_ort"], e["ref_alt10_ort"] = float(np.sort(x)[:q].mean()), float(np.sort(r)[:q].mean())
                R["oncelik3"][f"{O['kol']}↔{O['ref']}|{v}"] = e

    # ── literatür çıpası (R20 CR/AG) ve CR N=64 betimsel
    R["literatur"] = {}
    for v, L in LITERATUR.items():
        m = float(dizi("R20", v, S20).mean() * 100)
        R["literatur"][v] = dict(R20_test_ort=m, R20_test_std=float(dizi("R20", v, S20).std(ddof=1) * 100),
                                 lit_ort=L["ort"], lit_std=L["std"], fark=m - L["ort"],
                                 tolerans_ici=bool(abs(m - L["ort"]) <= L["std"]), kaynak=L["kaynak"])
    R["cr_8_vs_64"] = dict(kmeans_cr_test_ort=float(dizi("kmeans", "cr", S20).mean() * 100), N64=CR_N64)

    # ── yaz
    atomik_yaz(SONUC / "test-sonuclari.json", json.dumps(R, ensure_ascii=False, indent=2))
    atomik_yaz(SONUC / "test-sonuclari.md", rapor_md(R))
    bayrak.update(durum="AÇILDI", bitis=datetime.now().isoformat(timespec="seconds"),
                  ciktilar=["sonuclar/test-sonuclari.json", "sonuclar/test-sonuclari.md"], uyari_sayisi=len(uyari))
    atomik_yaz(BAYRAK, json.dumps(bayrak, ensure_ascii=False, indent=2))
    print(f"TEST KİLİDİ AÇILDI. Yazıldı: sonuclar/test-sonuclari.json/.md; bayrak {BAYRAK}. Uyarı: {len(uyari)}")
    for u in uyari:
        print("  UYARI:", u)
    return 0


def rapor_md(R):
    p = lambda x: f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"
    L = ["# Test sonuçları (K5 — test kilidi TEK SEFER açıldı)", "",
         f"*{R['zaman']} · scripts/k5_test_ac.py ac · onay: {R['onay']} · metrik: {R['metrik']} · "
         f"\"anlamlı\" = Holm-düzeltilmiş eşli t p < {R['alfa']} ve Δ ≥ {R['pratik_marj_puan']} puan (D2).*", ""]
    if R["uyarilar"]:
        L += ["**Uyarılar:**", *[f"- {u}" for u in R["uyarilar"]], ""]
    L += ["## Kol özetleri (test accuracy, ort ± std, n)", "", "| Kol | " + " | ".join(VERILER) + " |", "|---|" + "---|" * len(VERILER)]
    for ad, vv in R["kol_ozet"].items():
        L.append(f"| {ad} | " + " | ".join(
            (f"{vv[v]['ort']:.4f} ± {vv[v]['std']:.4f} (n={vv[v]['n']})" if v in vv else "—") for v in VERILER) + " |")
    for A in R["aileler"]:
        L += ["", f"## {A['ad']} — {A['aciklama']}", "",
              "| Karşılaştırma | n | kol ort | ref ort | Δ puan [boot %95] | t p | t p Holm | W p | W p Holm | kazanç | std oranı | Δ F1 | anlamlı |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, e in A["sonuc"].items():
            L.append(f"| {k} | {e['n']} | {e['ort']:.4f} | {e['ref_ort']:.4f} | {e['D_puan']:+.2f} [{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}] | "
                     f"{p(e['t_p'])} | {p(e['t_p_holm'])} | {p(e['w_p'])} | {p(e['w_p_holm'])} | {e['kazanc']} | "
                     f"{(e['std_oran'] or float('nan')):.2f} | {e['f1_D_puan']:+.2f} | {'EVET' if e['anlamli'] else 'hayır'} |")
        L.append(f"\nΔ̄ = {A['D_ort_puan']:+.2f} puan.")
        if "toplu_z_wilcoxon" in A:
            z = A["toplu_z_wilcoxon"]; L.append(f"Toplu {z['n']}-çift z-Wilcoxon p = {p(z['p'])} (kazanç {z['kazanc']}).")
        yr = [(k, e) for k, e in A["sonuc"].items() if "yari_s0_9_D_puan" in e]
        if yr:
            L.append("Yarılar (Δ puan): " + "; ".join(f"{k}: s0–9 vs R20 {e['yari_s0_9_D_puan']:+.2f}, s10–19 vs K0 {e['yari_s10_19_vs_K0_D_puan']:+.2f}" for k, e in yr))
    if "etkilesim" in R:
        e = R["etkilesim"]
        L += ["", "## Ön-kayıtlı tek test — 2×2 etkileşim I_TREC (Holm dışı)", "",
              f"I = (kmeans − tipik8) − (kmeansrast − K0), s10–19, n={e['n']}: **{e['I_puan']:+.2f}** puan "
              f"[{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}], {e['test']} p = {p(e['t_p'])}, Wilcoxon p = {p(e['w_p'])}. "
              f"G (kmeans−K0) {e['G_puan']:+.2f}, R (kmeansrast−K0) {e['R_puan']:+.2f}, T (tipik8−kmeans) {e['T_puan']:+.2f}. Val: {e['val_kaynak']}."]
    if "oncelik3" in R:
        L += ["", "## Öncelik 3 — betimsel (Holm DIŞI)", "", "| Karşılaştırma | n | kol ort | ref ort | min (kol/ref) | alt %10 ort (kol/ref) | Δ puan | t p (düzeltilmemiş) | not |", "|---|---|---|---|---|---|---|---|---|"]
        for k, e in R["oncelik3"].items():
            alt = f"{e['alt10_ort']:.4f} / {e['ref_alt10_ort']:.4f}" if "alt10_ort" in e else "—"
            L.append(f"| {k} | {e['n']} | {e['ort']:.4f} | {e['ref_ort']:.4f} | {e['min']:.4f} / {e['ref_min']:.4f} | {alt} | {e['D_puan']:+.2f} | {p(e['t_p'])} | {e['not']} |")
    L += ["", "## Literatür çıpası — R20 (rakip, rastgele seçim) test değeri", "",
          "| Veri | R20 test (n=20) | Literatür (N=8) | Fark | ±1 std toleransı içinde mi | Kaynak |", "|---|---|---|---|---|---|"]
    for v, e in R["literatur"].items():
        L.append(f"| {v} | {e['R20_test_ort']:.2f} ± {e['R20_test_std']:.2f} | {e['lit_ort']} ± {e['lit_std']} | {e['fark']:+.2f} | "
                 f"{'EVET' if e['tolerans_ici'] else 'HAYIR → çıkış C gündeme gelir (k5-hazirlik §5)'} | {e['kaynak']} |")
    c = R["cr_8_vs_64"]
    L += ["", f"CR \"8 = 64\" (betimsel, Holm dışı): kmeans CR test ort {c['kmeans_cr_test_ort']:.2f} ↔ {c['N64']['deger']} ± {c['N64']['std']} ({c['N64']['kaynak']}).", ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hash-teyit", help="A+ determinizm teyidi (yalnız SHA-256; test değeri hesaplanmaz)")
    h.add_argument("--teyit-kosumlari", nargs="+", required=True, help="runs/ altındaki '-test' yeniden koşum dizinleri")
    h.add_argument("--kuru", action="store_true", help="test hash'i alma, dosya yazma; yalnız eşleme/val denetimi")
    c = sp.add_parser("ac", help="test kilidini TEK SEFER aç")
    c.add_argument("--kuru", action="store_true", help="yalnız kol/eşleme/varlık denetimi; test içeriğine dokunmaz")
    c.add_argument("--onay", default=None, help="kullanıcı onayı kaydı (zorunlu; bayrağa yazılır)")
    c.add_argument("--oncelik3", action="store_true", help="öncelik 3 kollarını da aç (Holm dışı, betimsel)")
    c.add_argument("--teyitsiz", action="store_true", help="A+ hash-teyidi olmadan aç (seçenek A; kullanıcı kararı)")
    a = p.parse_args()
    return cmd_hash_teyit(a) if a.komut == "hash-teyit" else cmd_ac(a)


if __name__ == "__main__":
    sys.exit(main())
