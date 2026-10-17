#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v2_test_ac_h21.py — v2 AÇILIŞ-2 (yalnız H21, gövde aktarımı) test kilidini TEK SEFER açan, önceden yazılmış betik.

Temel: scripts/v2_test_ac.py (açılış-1; yardımcıları yeniden kullanılır, sha256'sı aşağıda sabit ve her
çağrıda teyit edilir). Sabit blok: hipotezler/H21.md "Öldürme kuralı = karar kuralı" (0a)–(5), k-kuralı ve
"Ön-kayıtlı analiz (bağlayıcı) — Holm ailesi 3" BİREBİR; şef kararları (k = 5, kural 0a; v2-g-v2-a3 teşhisi).

Alt komutlar (sıra önemli):
  1) hash-teyit [--kuru]
       A+ determinizm: `mminilm_baseline_ttc4900-test` s5 (kuyruk v2-g-v2) ↔ asıl s5: rc, donanım, komut (--out
       hariç), val_accuracy / val_macro_f1 bit-bit, preds_val.csv SHA-256, havuz_idx; kuru olmayan modda ek
       olarak preds_test_kilitli.csv bayt SHA-256 (DEĞER hesaplanmaz, ayrıştırılmaz). Çıktı:
       sonuclar/v2-a2-hash-teyit.{json,md}. `ac`tan ÖNCE koşulur.
  2) ac --onay "<kullanıcı açılış-2 onayı: tarih/kanal>" [--teyitsiz]
       Ön koşullar: açılış-1 kilidi AÇILDI; açılış-2 kilidi YOK; eşleme 100/100 tam, çift yok; (0b) n = 10;
       (0c) havuz_idx = H19 aynı-seed koşumu ve gövde alanları doğru; (0a) beyanı ön-uçuş val'leriyle tutarlı;
       hash-teyit GEÇTİ (ya da --teyitsiz). Sonra kilit sonuclar/.test_kilidi_acildi_v2_a2 (O_EXCL) yazılır,
       test dosyaları YALNIZ ondan sonra açılır. Çıktı: sonuclar/test-sonuclari-v2-a2.{json,md}.
  --kuru (her iki alt komutla): hiçbir preds_test_kilitli.csv / test_kilitli.json / data/*/test.parquet
       açılmaz ya da hash'lenmez (yalnız os.path.exists). Eşleme, n, (0a)/(0b)/(0c), sha kayıtları denetlenir;
       ardından analiz yolu SAHTE (rastgele, rng sabit) test sayılarıyla uçtan uca koşulur (4 senaryo, karar
       dalları beklenenle sınanır). Kilit ve sonuç dosyası yazılmaz (yalnız --kuru-md verilirse sahte rapor oraya).

Koşum sayma kuralı (kuyruk/v2-g-v2.jsonl esas):
  - Sayılan: varyant == "<govde>_<kol>_<veri>" BİREBİR, seed s0–9; config.kuyruk == "v2-g-v2", config.asama ==
    kuyruk satırındaki aşama (s0 = 2, s1–9 = 3), komut (--out hariç) kuyruk satırıyla aynı; .done rc = 0,
    metrics_var, val_accuracy, preds_val.csv ve preds_test_kilitli.csv VAR.
  - (varyant, seed) başına runs/ altında TAM 1 dizin (geçerli olsun olmasın). >1 → ÇİFT → DUR. 0 → EKSİK → DUR.
  - Sayılmayan: `onucus_*` (kuyruk v2-gd; kart "bu koşumlar sonuçta sayılmaz"), `*-test` (determinizm teyidi).
    v2-gd'nin s0 aşama-2 koşumları yalnız (0a) beyanının girdisidir.

Çalıştırma: env/.venv/Scripts/python.exe scripts/v2_test_ac_h21.py ac --kuru
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
RUNS = WS / "runs"
SONUC = WS / "sonuclar"
KUYRUK_DIR = WS / "kuyruk"
KILIT = SONUC / ".test_kilidi_acildi_v2_a2"
KILIT_A1 = SONUC / ".test_kilidi_acildi_v2_a1"
TEYIT_JSON = SONUC / "v2-a2-hash-teyit.json"
CIKTI_JSON = SONUC / "test-sonuclari-v2-a2.json"
CIKTI_MD = SONUC / "test-sonuclari-v2-a2.md"
A1_BETIK = WS / "scripts" / "v2_test_ac.py"
A1_JSON = SONUC / "test-sonuclari-v2-a1.json"
KART = WS / "hipotezler" / "H21.md"

# ═════════════════════════════════════════════════════════════════════════════════════════════════
# SABİT BLOK — H21.md (ön-kayıt 2026-10-07) + şef kararları (sonuç görülmeden). `ac` sonrası DEĞİŞMEZ
# (v2-plan §6: sha256 açılıştan önce orkestrasyon_durumu.md'ye yazılır; sonra değişirse sonuç [TSB]).
# ═════════════════════════════════════════════════════════════════════════════════════════════════
KART_SHA256 = "20abff79350ec36ee3c111d3a02f8fa5c4ccb13b76e94f7a3d55fb9cf43e52ab"      # orkestrasyon_durumu.md kaydı
A1_BETIK_SHA256 = "7a99818695e032bc4ba6fd90235d2ad4cc95f3a51f424a298c515fbb400411a5"  # açılış-1 kilidindeki sha
A1_JSON_SHA256 = "f67e0dd33bf8428f3e876caed4726c95df65043dac6e9d27c3420c229f31b5e4"   # H19 sonuç dosyası (Δ_v, run_id)

KUYRUK = "v2-g-v2"
KUYRUK_JSONL = KUYRUK_DIR / "v2-g-v2.jsonl"
KUYRUK_0A = "v2-gd"

# Hücreler: kart 7 hücre; kural (0a) ile bge×emotion ve e5×emotion DÜŞTÜ (kmeans görülmeden) → k = 5.
HUCRELER = [("bge", "banking77"), ("bge", "dbpedia14"), ("e5", "banking77"), ("e5", "dbpedia14"),
            ("mminilm", "ttc4900")]
KART_HUCRELER = [("bge", "banking77"), ("bge", "emotion"), ("bge", "dbpedia14"), ("e5", "banking77"),
                 ("e5", "emotion"), ("e5", "dbpedia14"), ("mminilm", "ttc4900")]
DUSEN_0A = {("bge", "emotion"): "gövde-veri uyumsuz (kural 0a: ön-uçuş val < çoğunluk + 0.05; kmeans görülmeden)",
            ("e5", "emotion"): "gövde-veri uyumsuz (kural 0a: ön-uçuş val < çoğunluk + 0.05; kmeans görülmeden)"}
ESIK_0A = {"banking77": 0.069, "emotion": 0.402, "dbpedia14": 0.122, "ttc4900": 0.2015}  # çoğunluk + 0.05 (v2-gd.beklenti)
SEEDLER = list(range(0, 10))                     # s0–9 (kart: n = 10/hücre; ek seed yok, M9)
KOLLAR = ["baseline", "kmeans"]                  # varyant = f"{govde}_{kol}_{veri}"
GOVDE = {   # (0c) metrics.json alanları — kart "Değişen tek şey" satırı
    "bge":     dict(govde="bge_small", rev="5c38ec7c", onek=None, havuzlama="cls", max_seq_length=256),
    "e5":      dict(govde="e5_small", rev="ffb93f3b", onek="query: ", havuzlama=None, max_seq_length=256),
    "mminilm": dict(govde="mminilm12", rev="e8f8c211", onek=None, havuzlama=None, max_seq_length=128),
}
GOVDE_AD = {"bge": "BAAI/bge-small-en-v1.5", "e5": "intfloat/e5-small-v2",
            "mminilm": "paraphrase-multilingual-MiniLM-L12-v2"}

ALFA = 0.05
PRATIK_MARJ = 0.5             # puan; hücre "anlamlı" = Holm-k p < 0.05 VE |G| ≥ 0.5 (yalnız rapor; sayıma girmez)
BOOT_B, BOOT_RNG = 10000, 0
SAYIM_ORAN = 0.7              # k-kuralı: sayım eşiği ⌈0.7·k⌉ (k = 7 → 5/7; k = 5 → 4/5)
K_DOGRULAYICI = 4             # k < 4 → yalnız betimsel

# (1) Görülmemiş eşikler → İNCELE (KIRMIZI → DUR)
G_INCELE = 6.0                # herhangi hücrede G > +6.0
MPNET_ASIM = 3.0              # küçük gövde kolu ort > aynı veride MPNet kmeans ort + 3 puan
TAVAN_INCELE = {"banking77": ("acc", 0.872), "emotion": ("acc", 0.762), "dbpedia14": ("f1", 0.973),
                "ttc4900": ("acc", 0.934)}
TAVAN_KIRMIZI = {"banking77": 0.9057, "emotion": 0.926}

TEYIT_BEKLENEN = [("mminilm_baseline_ttc4900", 5)]      # v2-g-v2 içindeki tek `-test` satırı
ECE_NB = 15                                              # scripts/analiz_hata_kirilim.py ece() ile aynı
SAHTE_RNG = 20261013
# ═════════════════════════════════════════════════════════════════════════════════════════════════

KILITLI_CSV = "preds_test_kilitli.csv"
KILITLI_JSON = "test_kilitli.json"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _a1_yukle():
    """Açılış-1 betiğini (yardımcılar) yükle; sha256 sabitle eşleşmezse DUR."""
    h = _sha(A1_BETIK)
    if h != A1_BETIK_SHA256:
        raise SystemExit(f"HATA: {A1_BETIK.name} sha256 {h} ≠ sabit {A1_BETIK_SHA256} (yardımcılar değişmiş).")
    spec = importlib.util.spec_from_file_location("v2_test_ac_a1", A1_BETIK)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if (m.BOOT_B, m.BOOT_RNG) != (BOOT_B, BOOT_RNG):
        raise SystemExit("HATA: açılış-1 bootstrap sabitleri kartla uyuşmuyor.")
    return m


A1 = _a1_yukle()
sha256, jyukle, atomik_yaz, _aralik = A1.sha256, A1.jyukle, A1.atomik_yaz, A1._aralik
holm, hl, wil_kart, esli, toplu = A1.holm, A1.hl, A1.wil_kart, A1.esli, A1.toplu


def hk(b, v):
    return f"{b}_{v}"


def var_ad(b, kol, v):
    return f"{b}_{kol}_{v}"


def _komut_out_haric(komut):
    if not komut:
        return None
    k = [str(x) for x in komut]
    if "--out" in k:
        i = k.index("--out"); del k[i:i + 2]
    return k


# ───────────────────────── kuyruk + envanter + eşleme (test içeriğine dokunmaz) ─────────────────────────
def kuyruk_oku(p=KUYRUK_JSONL):
    Q = {}
    for i, l in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not l.strip():
            continue
        d = json.loads(l)
        anah = (d["varyant"], int(d["seed"]))
        if anah in Q:
            raise SystemExit(f"HATA: {p.name} satır {i}: {anah} kuyrukta İKİ KEZ.")
        Q[anah] = d
    return Q


def envanter():
    """A1.envanter + asama/komut/metrics.json (yalnız val/yapılandırma alanları)."""
    E = A1.envanter()
    for ks in E.values():
        for k in ks:
            k["asama_cfg"] = jyukle(k["dir"] / "config.json").get("asama")
    return E


def metrics_alan(k):
    p = k["dir"] / "metrics.json"
    try:
        m = jyukle(p)
    except Exception:
        return {}
    if any(a.startswith("test_") for a in m):
        raise SystemExit(f"HATA: {p} test_ anahtarı içeriyor (K4 ihlali) — açılış durdu.")
    return m


def esleme(E, Q):
    """M[hücre][kol][seed] = kayıt. Sorun listesi DUR anlamına gelir."""
    M, sorun, satir = {}, [], []
    for b, v in HUCRELER:
        M[hk(b, v)] = {}
        for kol in KOLLAR:
            var = var_ad(b, kol, v)
            M[hk(b, v)][kol] = {}
            for s in SEEDLER:
                q = Q.get((var, s))
                if q is None:
                    sorun.append(f"{var} s{s}: kuyruk {KUYRUK} satırı YOK"); continue
                ad = E.get((var, s), [])
                if len(ad) == 0:
                    sorun.append(f"{var} s{s}: koşum EKSİK"); continue
                if len(ad) > 1:
                    sorun.append(f"{var} s{s}: ÇİFT koşum ({', '.join(x['run_id'] for x in ad)}) → DUR"); continue
                k = ad[0]
                hata = []
                if not A1.gecerli_mi(k):
                    hata.append(f"geçersiz (rc={k['rc']}, metrics={k['metrics_var']}, val={k['val']}, "
                                f"preds_val={k['preds_val']}, kilitli_csv={k['kilitli_csv']})")
                if k["kuyruk"] != KUYRUK:
                    hata.append(f"kuyruk {k['kuyruk']} ≠ {KUYRUK}")
                if k["asama_cfg"] != q.get("asama"):
                    hata.append(f"aşama {k['asama_cfg']} ≠ kuyruk satırı {q.get('asama')}")
                if _komut_out_haric(k["komut"]) != _komut_out_haric(q.get("komut")):
                    hata.append("komut (--out hariç) kuyruk satırından farklı")
                if hata:
                    sorun.append(f"{var} s{s} {k['run_id']}: " + "; ".join(hata)); continue
                M[hk(b, v)][kol][s] = k
            n = len(M[hk(b, v)][kol])
            satir.append(dict(hucre=hk(b, v), kol=kol, varyant=var, n=n,
                              kilitli_csv=sum(1 for k in M[hk(b, v)][kol].values() if k["kilitli_csv"]),
                              kilitli_json=sum(1 for k in M[hk(b, v)][kol].values() if k["kilitli_json"]),
                              donanim=sorted({k["donanim"] for k in M[hk(b, v)][kol].values()}),
                              asama=sorted({k["asama_cfg"] for k in M[hk(b, v)][kol].values()})))
    # (0b) n = 10/hücre/kol
    for r in satir:
        if r["n"] != len(SEEDLER):
            sorun.append(f"(0b) {r['varyant']}: n = {r['n']} ≠ {len(SEEDLER)}")
    # hücre içi tek donanım (eşli karşılaştırma aynı donanımda)
    for b, v in HUCRELER:
        don = sorted({k["donanim"] for kol in KOLLAR for k in M[hk(b, v)][kol].values()})
        if len(don) > 1:
            sorun.append(f"{hk(b, v)}: hücre içinde birden çok donanım {don}")
    # kuyrukta bu betiğin saymadığı satırlar (yalnız beyan)
    sayilan = {(var_ad(b, kol, v), s) for b, v in HUCRELER for kol in KOLLAR for s in SEEDLER}
    disari = sorted(f"{a}_s{s}" for a, s in Q if (a, s) not in sayilan)
    return M, satir, sorun, disari


# ───────────────────────── (0a) / (0c) denetimleri ─────────────────────────
def denetim_0a(E):
    """Ön-uçuş (v2-gd, onucus_*) val'leri ile düşen/kalan hücre beyanının tutarlılığı."""
    out, sorun = [], []
    for b, v in KART_HUCRELER:
        var = f"onucus_{b}_baseline_{v}"
        ks = [k for k in E.get((var, 0), []) if k["kuyruk"] == KUYRUK_0A]
        if len(ks) != 1:
            sorun.append(f"(0a) {var} s0: v2-gd koşumu {len(ks)} adet (1 beklenir)"); continue
        k = ks[0]
        m = metrics_alan(k)
        dus = k["val"] is None or k["val"] < ESIK_0A[v] or k["rc"] != 0
        beyan = (b, v) in DUSEN_0A
        out.append(dict(hucre=hk(b, v), run_id=k["run_id"], val=k["val"], esik=ESIK_0A[v], rc=k["rc"],
                        tek_sinif=m.get("val_tek_sinif_orani"), duser=dus, beyan_dustu=beyan))
        if dus != beyan:
            sorun.append(f"(0a) {hk(b, v)}: ön-uçuş val {k['val']} / eşik {ESIK_0A[v]} → düşer={dus}, beyan={beyan}")
        if (m.get("val_tek_sinif_orani") or 0) > 0.90 and not beyan:
            sorun.append(f"(0a) {hk(b, v)}: tek sınıfa çöküş (> %90) ama hücre kalıyor")
    kalan = [hk(b, v) for b, v in KART_HUCRELER if (b, v) not in DUSEN_0A]
    if kalan != [hk(b, v) for b, v in sorted(HUCRELER, key=lambda x: KART_HUCRELER.index(x))]:
        sorun.append(f"(0a) HUCRELER sabiti kart − düşen ile uyuşmuyor: {kalan}")
    return out, sorun


def h19_kaynak():
    """H19 (açılış-1) sonuç dosyası: aynı-seed run_id'ler, Δ_v, MPNet kmeans ortalaması. Test DOSYASI değildir."""
    h = sha256(A1_JSON)
    if h != A1_JSON_SHA256:
        raise SystemExit(f"HATA: {A1_JSON.name} sha256 {h} ≠ sabit {A1_JSON_SHA256}.")
    R = jyukle(A1_JSON)
    out = {}
    for v in sorted({v for _, v in HUCRELER}):
        ko = R["kol_ozet"]
        out[v] = dict(
            run_id={kol: {s: ko[kol][v]["run_id"][f"s{s}"] for s in SEEDLER} for kol in KOLLAR},
            delta_v=float(R["H19"]["veri"][v]["D_puan"]),
            kmeans_ort20=float(ko["kmeans"][v]["ort"]),
            kmeans_ort10=float(sum(ko["kmeans"][v]["seed"][f"s{s}"] for s in SEEDLER) / len(SEEDLER)))
    return out


def denetim_0c(M, H19):
    """(0c) havuz_idx = H19 aynı-seed koşumu (iki kolda da); gövde alanları; tek değişken (komut)."""
    sorun, ozet = [], {}
    for b, v in HUCRELER:
        g = GOVDE[b]
        n_esit = n_top = 0
        for kol in KOLLAR:
            for s, k in sorted(M[hk(b, v)][kol].items()):
                n_top += 1
                ref = RUNS / H19[v]["run_id"][kol][s]
                try:
                    h_ref = jyukle(ref / "secim.json")["havuz_idx"]
                    h_bu = jyukle(k["dir"] / "secim.json")["havuz_idx"]
                except Exception as e:
                    sorun.append(f"(0c) {k['run_id']}: secim.json okunamadı ({e})"); continue
                if h_ref == h_bu:
                    n_esit += 1
                else:
                    sorun.append(f"(0c) {k['run_id']}: havuz_idx ≠ H19 {ref.name}")
                m = metrics_alan(k)
                bek = [("govde", g["govde"]), ("onek", g["onek"]), ("max_seq_length", g["max_seq_length"])]
                if g["havuzlama"]:
                    bek.append(("havuzlama", g["havuzlama"]))
                for a, d in bek:
                    if m.get(a) != d:
                        sorun.append(f"(0c) {k['run_id']}: {a} = {m.get(a)!r} ≠ {d!r}")
                if not str(m.get("govde_rev") or "").startswith(g["rev"]):
                    sorun.append(f"(0c) {k['run_id']}: govde_rev {m.get('govde_rev')} ≠ {g['rev']}…")
                if m.get("secim") != ("rastgele" if kol == "baseline" else "kmeans"):
                    sorun.append(f"(0c) {k['run_id']}: secim = {m.get('secim')}")
        # tek değişken: baseline ↔ kmeans komutu yalnız --secim ve --secim-kaynak'ta farklı
        for s in SEEDLER:
            kb, kk = M[hk(b, v)]["baseline"].get(s), M[hk(b, v)]["kmeans"].get(s)
            if kb and kk:
                def norm(k):
                    x = _komut_out_haric(k["komut"])
                    for bay in ("--secim", "--secim-kaynak"):
                        if bay in x:
                            i = x.index(bay); del x[i:i + 2]
                    return x
                if norm(kb) != norm(kk):
                    sorun.append(f"(0c) {hk(b, v)} s{s}: kmeans komutu baseline'dan --secim dışında farklı")
        ozet[hk(b, v)] = f"{n_esit}/{n_top}"
    return ozet, sorun


def ikincil_meta(M):
    """metrics (.done) — test değil: govde_son_loss, egitim_sure_sn, max_vram_mb, val (kol ort)."""
    out = {}
    for b, v in HUCRELER:
        for kol in KOLLAR:
            ms = [metrics_alan(k) for _, k in sorted(M[hk(b, v)][kol].items())]
            def ort(a):
                x = [m[a] for m in ms if isinstance(m.get(a), (int, float))]
                return float(sum(x) / len(x)) if x else None
            out[f"{hk(b, v)}|{kol}"] = dict(govde_son_loss=ort("govde_son_loss"), egitim_sure_sn=ort("egitim_sure_sn"),
                                            max_vram_mb=ort("max_vram_mb"), param_sayisi=ort("param_sayisi"))
    return out


# ───────────────────────── analiz (gerçek ve sahte veride AYNI yol) ─────────────────────────
def ece(proba, y, nb=ECE_NB):
    import numpy as np
    conf = proba.max(axis=1); dogru = (proba.argmax(axis=1) == y).astype(float)
    kenar = np.linspace(0, 1, nb + 1); e = 0.0
    for a, b in zip(kenar[:-1], kenar[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(dogru[m].mean() - conf[m].mean())
    return float(e)


def karar_ver(top, n_pos, esik_say, k):
    if top["p"] < ALFA and top["HL"] > 0:
        kr = "AKTARILIR" if n_pos >= esik_say else "KISMEN"
    elif top["p"] < ALFA and top["HL"] < 0:
        kr = "TERS"
    elif top["p"] >= ALFA:
        kr = "GÖSTERİLEMEDİ"
    else:
        kr = "KARAR YOK (P_top < 0.05, HL = 0)"
    if k < K_DOGRULAYICI:
        kr += " [BETİMSEL: k < 4]"
    return kr


def aile(X, k):
    """X[hücre] = (kmeans, baseline[, f1_km, f1_bs]) dizi (n = 10). Hücre eşli t + Holm-k; toplu Glass-Δ Wilcoxon."""
    import numpy as np
    hc = {h: esli(*X[h]) for h in X}
    hp, imp = holm({h: e["t_p"] for h, e in hc.items()})
    for h, e in hc.items():
        e["G"] = e["D_puan"]
        e["t_p_holm"] = hp[h]
        e["anlamli"] = bool(hp[h] < ALFA and abs(e["G"]) >= PRATIK_MARJ)
        e["sigma"] = float(X[h][1].std(ddof=1))
    P = [(X[h][0], X[h][1], X[h][1].std(ddof=1)) for h in X]
    top = toplu(P)
    esik_say = math.ceil(SAYIM_ORAN * k - 1e-12)
    n_pos = sum(e["G"] > 0 for e in hc.values())
    return dict(hucre=hc, holm=imp, toplu=top, n_pozitif=n_pos, esik_sayim=esik_say,
                n_anlamli_pozitif=sum(e["anlamli"] and e["G"] > 0 for e in hc.values()),
                n_anlamli_negatif=sum(e["anlamli"] and e["G"] < 0 for e in hc.values()),
                Gbar=float(np.mean([e["G"] for e in hc.values()])), karar=karar_ver(top, n_pos, esik_say, k)), P


def analiz(T, F, VAL, ECE, H19, meta, sahte=False):
    """T/F/VAL/ECE[hücre][kol] = np.array (s0–9 sırası). H19 = h19_kaynak(). Döndürür R (rapor sözlüğü)."""
    import numpy as np
    from scipy import stats
    k = len(HUCRELER)
    hs = [hk(b, v) for b, v in HUCRELER]
    R = dict(sahte=sahte, k=k, hucreler=hs, dusen={hk(*x): n for x, n in DUSEN_0A.items()}, alfa=ALFA,
             pratik_marj=PRATIK_MARJ, k_kurali=dict(k=k, holm=k, esik_sayim=math.ceil(SAYIM_ORAN * k - 1e-12),
                                                   dogrulayici=k >= K_DOGRULAYICI), kol_ozet={}, uyarilar=[])
    for h in hs:
        R["kol_ozet"][h] = {kol: dict(ort=float(T[h][kol].mean()), std=float(T[h][kol].std(ddof=1)),
                                      min=float(T[h][kol].min()), f1_ort=float(F[h][kol].mean()),
                                      val_ort=float(VAL[h][kol].mean()), ece_ort=float(ECE[h][kol].mean()),
                                      seed={f"s{s}": float(T[h][kol][i]) for i, s in enumerate(SEEDLER)})
                            for kol in KOLLAR}
    # ═══ birincil (test_accuracy)
    X = {h: (T[h]["kmeans"], T[h]["baseline"], F[h]["kmeans"], F[h]["baseline"]) for h in hs}
    B, P = aile(X, k)
    # duyarlılık (karar vermez)
    S1 = toplu([(x, r, (x - r).std(ddof=1)) for x, r, _ in P])
    S2 = toplu([(x * 100, r * 100, 1.0) for x, r, _ in P])
    S3 = {}
    for g in GOVDE:
        Pg = [p_ for (b, _), p_ in zip(HUCRELER, P) if b == g]
        if Pg:
            S3[g] = toplu(Pg)
    B["duyarlilik"] = dict(S1_sigma_esli_fark=S1, S2_ham_puan=S2, S3_govde_basina=S3)
    R["birincil"] = B
    # ═══ val (aynı hesap, raporlanır)
    V, _ = aile({h: (VAL[h]["kmeans"], VAL[h]["baseline"]) for h in hs}, k)
    R["val"] = V
    # ═══ ikincil (betimsel)
    G = np.array([B["hucre"][h]["G"] for h in hs])
    dv = np.array([H19[v]["delta_v"] for _, v in HUCRELER])
    rho = stats.spearmanr(G, dv)
    lev = np.array([R["kol_ozet"][h]["baseline"]["ort"] for h in hs])
    rho_l = stats.spearmanr(lev, G)
    R["ikincil"] = dict(
        f1_G={h: B["hucre"][h]["f1_D_puan"] for h in hs},
        ece_G={h: float((ECE[h]["kmeans"] - ECE[h]["baseline"]).mean() * 100) for h in hs},
        h19_isaret_uyumu=dict(sayi=int(sum(np.sign(G) == np.sign(dv))), n=k,
                              hucre={h: dict(G=float(g_), delta_v=float(d_), uyum=bool(np.sign(g_) == np.sign(d_)))
                                     for h, g_, d_ in zip(hs, G, dv)}),
        h19_spearman=dict(rho=float(rho[0]), p=float(rho[1]), not_="betimsel; doğrulayıcı iddia yok"),
        rastgele_duzey_G_spearman=dict(rho=float(rho_l[0]), p=float(rho_l[1]), not_="[KEŞİF]"),
        meta=meta)
    # ═══ (1) görülmemiş eşikler
    inc = []
    for (b, v), h in zip(HUCRELER, hs):
        e = B["hucre"][h]
        if e["G"] > G_INCELE:
            inc.append(f"İNCELE: {h} G {e['G']:+.2f} > +{G_INCELE}")
        for kol in KOLLAR:
            o = R["kol_ozet"][h][kol]
            for ad, ref in (("s0–9", H19[v]["kmeans_ort10"]), ("s0–19", H19[v]["kmeans_ort20"])):
                if (o["ort"] - ref) * 100 > MPNET_ASIM:
                    inc.append(f"İNCELE: {h} {kol} ort {o['ort']:.4f} > MPNet kmeans ({ad}) {ref:.4f} + {MPNET_ASIM} puan")
            met, es = TAVAN_INCELE[v]
            deger = o["f1_ort" if met == "f1" else "ort"]
            if deger > es:
                inc.append(f"İNCELE: {h} {kol} test {met} ort {deger:.4f} > {es}")
            if v in TAVAN_KIRMIZI and o["ort"] > TAVAN_KIRMIZI[v]:
                inc.append(f"KIRMIZI → DUR: {h} {kol} test ort {o['ort']:.4f} > {TAVAN_KIRMIZI[v]}")
    R["esikler"] = inc
    if any(x.startswith("KIRMIZI") for x in inc):
        R["birincil"]["karar"] += " [KIRMIZI → DUR: sızıntı teşhisi bitene dek karar askıda]"
    return R


def rapor_md(R, baslik_ek=""):
    p = lambda x: f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"
    B, V, I = R["birincil"], R["val"], R["ikincil"]
    L = [f"# Test sonuçları v2 — açılış-2 (H21 gövde aktarımı; kilit TEK SEFER açıldı){baslik_ek}", "",
         f"*{R.get('zaman', '-')} · scripts/v2_test_ac_h21.py ac · onay: {R.get('onay', '-')} · betik sha256 "
         f"{R.get('betik_sha256', '-')[:16]}… · k = {R['k']} ({', '.join(R['hucreler'])}); Holm-{R['k']}; "
         f"sayım eşiği ⌈0.7·{R['k']}⌉ = {R['k_kurali']['esik_sayim']} · \"anlamlı\" = Holm p < {R['alfa']} VE |G| ≥ "
         f"{R['pratik_marj']} puan (yalnız rapor).*", "",
         "- Düşen hücreler (kural 0a, kmeans görülmeden): " + "; ".join(f"{h}: {n}" for h, n in R["dusen"].items()),
         "- Hücre başına G = ort_s[kmeans − baseline] × 100 (eşli, s0–9). Toplu: d = fark / σ (σ = baseline 10 test "
         "doğruluğu std, ddof = 1; Glass Δ), 50 değer `wilcoxon(two-sided, zero_method=\"wilcox\", correction=False)`; "
         "yön = HL sözde-medyanı."]
    if R.get("uyarilar"):
        L += ["", "**Uyarılar:**", *[f"- {u}" for u in R["uyarilar"]]]
    if R["esikler"]:
        L += ["", "**Görülmemiş eşik bayrakları (kural 1):**", *[f"- {u}" for u in R["esikler"]]]
    L += ["", f"## Karar: **{B['karar']}**", "",
          f"P_top^G = {p(B['toplu']['p'])} (n = {B['toplu']['n']}), HL^G = {B['toplu']['HL']:+.3f}, d̄ = "
          f"{B['toplu']['d_ort']:+.3f}; Ḡ = {B['Gbar']:+.2f} puan; #{{G > 0}} = {B['n_pozitif']}/{R['k']} "
          f"(eşik {B['esik_sayim']}); #anlamlı-pozitif {B['n_anlamli_pozitif']}, #anlamlı-negatif {B['n_anlamli_negatif']}.",
          "", "| Hücre | kmeans | baseline | G puan [boot %95] | t p | Holm p | anlamlı | kazanç | σ (puan) | G F1 | val G | ECE Δ (puan) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h, e in B["hucre"].items():
        an = ("POZİTİF" if e["G"] > 0 else "NEGATİF") if e["anlamli"] else "hayır"
        L.append(f"| {h} | {e['ort']:.4f} | {e['ref_ort']:.4f} | {e['G']:+.2f} [{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}] | "
                 f"{p(e['t_p'])} | {p(e['t_p_holm'])} | {an} | {e['kazanc']} | {e['sigma']*100:.2f} | {e['f1_D_puan']:+.2f} | "
                 f"{V['hucre'][h]['G']:+.2f} | {I['ece_G'][h]:+.2f} |")
    d = B["duyarlilik"]
    L += ["", "Duyarlılık (karar vermez): S1 σ = eşli fark std → p = " + p(d["S1_sigma_esli_fark"]["p"])
          + f", HL {d['S1_sigma_esli_fark']['HL']:+.3f}; S2 ham puan → p = {p(d['S2_ham_puan']['p'])}, HL "
          f"{d['S2_ham_puan']['HL']:+.3f}; S3 gövde başına: "
          + "; ".join(f"{g} (n = {t['n']}) p = {p(t['p'])}, HL {t['HL']:+.3f}" for g, t in d["S3_govde_basina"].items()) + ".",
          "", f"Val (aynı hesap): P_top = {p(V['toplu']['p'])}, HL {V['toplu']['HL']:+.3f}, #{{G > 0}} = {V['n_pozitif']}/{R['k']} "
          f"→ eşdeğer etiket {V['karar']} (betimsel).",
          "", "## İkincil (betimsel)", "",
          f"- H19 (MPNet, s0–19) Δ_v ile işaret uyumu: {I['h19_isaret_uyumu']['sayi']}/{I['h19_isaret_uyumu']['n']}; "
          f"Spearman ρ = {I['h19_spearman']['rho']:+.3f} (p {p(I['h19_spearman']['p'])}; {R['k']} hücre, bağlı Δ_v).",
          f"- Rastgele (baseline) düzeyi ↔ G Spearman ρ = {I['rastgele_duzey_G_spearman']['rho']:+.3f} "
          f"(p {p(I['rastgele_duzey_G_spearman']['p'])}) [KEŞİF].",
          "", "| Hücre | kol | test acc ort ± std | F1 ort | val ort | ECE ort | govde_son_loss | egitim_sure_sn | max_vram_mb |",
          "|---|---|---|---|---|---|---|---|---|"]
    for h in R["hucreler"]:
        for kol in KOLLAR:
            o = R["kol_ozet"][h][kol]; m = I["meta"].get(f"{h}|{kol}", {})
            f = lambda x, fmt: "-" if x is None else format(x, fmt)
            L.append(f"| {h} | {kol} | {o['ort']:.4f} ± {o['std']:.4f} | {o['f1_ort']:.4f} | {o['val_ort']:.4f} | "
                     f"{o['ece_ort']:.4f} | {f(m.get('govde_son_loss'), '.4f')} | {f(m.get('egitim_sure_sn'), '.0f')} | "
                     f"{f(m.get('max_vram_mb'), '.0f')} |")
    return "\n".join(L) + "\n"


# ───────────────────────── sahte veri (yalnız --kuru) ─────────────────────────
def sahte_veri(M, senaryo, rng):
    """Gerçek val düzeyleri çevresinde rastgele test sayıları. senaryo: (hücre başına kmeans kayması puan listesi)."""
    import numpy as np
    T, F, VAL, ECE = ({} for _ in range(4))
    for (b, v), kay in zip(HUCRELER, senaryo):
        h = hk(b, v)
        val_b = np.array([M[h]["baseline"][s]["val"] for s in SEEDLER])
        val_k = np.array([M[h]["kmeans"][s]["val"] for s in SEEDLER])
        tb = np.clip(val_b + rng.normal(0, 0.01, 10), 0, 1)
        tk = np.clip(tb + kay / 100 + rng.normal(0, 0.006, 10), 0, 1)
        T[h] = dict(baseline=tb, kmeans=tk)
        F[h] = dict(baseline=np.clip(tb - 0.005, 0, 1), kmeans=np.clip(tk - 0.005, 0, 1))
        VAL[h] = dict(baseline=val_b, kmeans=val_k)
        ECE[h] = dict(baseline=rng.uniform(0.02, 0.1, 10), kmeans=rng.uniform(0.02, 0.1, 10))
    return T, F, VAL, ECE


SAHTE_SENARYO = {   # beklenen karar (dal sınaması); kaymalar puan, HUCRELER sırasıyla
    "AKTARILIR": ([+2.0, +1.0, +2.0, +1.0, +1.5], "AKTARILIR"),
    "KISMEN": ([+3.0, +3.0, +3.0, -0.6, -0.6], "KISMEN"),
    "GÖSTERİLEMEDİ": ([0.0, 0.0, 0.0, 0.0, 0.0], "GÖSTERİLEMEDİ"),
    "TERS": ([-2.0, -1.0, -2.0, -1.0, -1.5], "TERS"),
}


# ───────────────────────── hash-teyit ─────────────────────────
def cmd_hash_teyit(a):
    E = envanter(); Q = kuyruk_oku()
    M, _, _, _ = esleme(E, Q)
    satirlar, ok_hepsi = [], True
    for var, s in TEYIT_BEKLENEN:
        ks = [k for k in E.get((var + "-test", s), []) if k["kuyruk"] == KUYRUK]
        r = dict(varyant=var + "-test", seed=s)
        b_, kol = var.split("_")[0], var.split("_")[1]
        v_ = var.split("_", 2)[2]
        asil = M.get(hk(b_, v_), {}).get(kol, {}).get(s)
        if len(ks) != 1 or asil is None:
            r.update(durum="HATA", neden=f"teyit koşumu {len(ks)} adet; asıl {'yok' if asil is None else 'var'}")
            satirlar.append(r); ok_hepsi = False; continue
        t = ks[0]
        D = jyukle(t["dir"] / ".done") if (t["dir"] / ".done").exists() else {}
        tm = D.get("metrics") or {}
        K = dict(rc0=t["rc"] == 0, donanim_ayni=t["donanim"] == asil["donanim"],
                 komut_ayni_out_haric=_komut_out_haric(t["komut"]) == _komut_out_haric(asil["komut"]),
                 val_accuracy_bitbit=tm.get("val_accuracy") is not None and tm.get("val_accuracy") == asil["val"],
                 val_macro_f1_bitbit=tm.get("val_macro_f1") is not None and tm.get("val_macro_f1") == asil["val_f1"],
                 preds_val_sha256=(t["dir"] / "preds_val.csv").exists()
                 and sha256(t["dir"] / "preds_val.csv") == sha256(asil["dir"] / "preds_val.csv"))
        try:
            K["secim_havuz_idx"] = jyukle(t["dir"] / "secim.json")["havuz_idx"] == jyukle(asil["dir"] / "secim.json")["havuz_idx"]
        except Exception:
            K["secim_havuz_idx"] = False
        if a.kuru:
            K["preds_test_sha256"] = (f"KURU: hash alınmadı (yalnız varlık: teyit={(t['dir'] / KILITLI_CSV).exists()}, "
                                      f"asıl={(asil['dir'] / KILITLI_CSV).exists()})")
            ok = all(x is True for kk, x in K.items() if kk != "preds_test_sha256")
        else:
            pt, pa = t["dir"] / KILITLI_CSV, asil["dir"] / KILITLI_CSV
            if pt.exists() and pa.exists():
                ht, ha = sha256(pt), sha256(pa)
                K["preds_test_sha256"] = ht == ha; r.update(sha_teyit=ht, sha_asil=ha)
            else:
                K["preds_test_sha256"] = False
            ok = all(x is True for x in K.values())
        r.update(teyit_run=t["run_id"], asil_run=asil["run_id"], kontroller=K, durum="AYNI" if ok else "FARKLI")
        ok_hepsi &= ok
        satirlar.append(r)
    sonuc = dict(zaman=datetime.now().isoformat(timespec="seconds"), kuru=bool(a.kuru), gecti=bool(ok_hepsi),
                 beklenen=[f"{v}-test_s{s}" for v, s in TEYIT_BEKLENEN], satirlar=satirlar,
                 not_="Test DEĞERİ hesaplanmadı; preds_test_kilitli.csv yalnız bayt SHA-256 ile karşılaştırıldı.",
                 betik_sha256=sha256(Path(__file__)))
    print(f"hash-teyit (açılış-2): {'GEÇTİ' if ok_hepsi else 'GEÇMEDİ'} — {len(satirlar)} teyit koşumu"
          + (" [KURU: test hash'i alınmadı, dosya yazılmadı]" if a.kuru else ""))
    for r in satirlar:
        print(f"  {r['varyant']} s{r['seed']}: {r['durum']} {r.get('neden', '')} "
              + " ".join(f"{k}={v}" for k, v in (r.get("kontroller") or {}).items()))
    if not a.kuru:
        atomik_yaz(TEYIT_JSON, json.dumps(sonuc, ensure_ascii=False, indent=2, default=str))
        md = ["# v2 açılış-2 A+ determinizm teyidi (hash)", "", f"*{sonuc['zaman']} · v2_test_ac_h21.py hash-teyit · {sonuc['not_']}*",
              "", f"**Sonuç: {'GEÇTİ' if ok_hepsi else 'GEÇMEDİ'}**", "",
              "| Teyit | Asıl | kontroller | Durum |", "|---|---|---|---|"]
        for r in satirlar:
            md.append(f"| {r.get('teyit_run', '?')} | {r.get('asil_run', '?')} | "
                      + ", ".join(f"{k}={v}" for k, v in (r.get('kontroller') or {}).items()) + f" | {r['durum']} |")
        atomik_yaz(TEYIT_JSON.with_suffix(".md"), "\n".join(md) + "\n")
        print(f"yazıldı: {TEYIT_JSON} (+ .md)")
    return 0 if ok_hepsi else 2


# ───────────────────────── ön koşullar (kuru ve ac ortak; test dosyası açılmaz) ─────────────────────────
def on_kosullar():
    sorun = []
    hk_ = sha256(KART)
    if hk_ != KART_SHA256:
        sorun.append(f"kart H21.md sha256 {hk_[:16]}… ≠ sabit {KART_SHA256[:16]}… (kart değişmiş)")
    E = envanter(); Q = kuyruk_oku()
    M, satir, s_es, disari = esleme(E, Q)
    sorun += s_es
    d0a, s0a = denetim_0a(E); sorun += s0a
    H19 = h19_kaynak()
    oz0c, s0c = denetim_0c(M, H19); sorun += s0c
    a1 = jyukle(KILIT_A1) if KILIT_A1.exists() else None
    if not a1 or a1.get("durum") != "AÇILDI":
        sorun.append("açılış-1 kilidi yok ya da AÇILDI değil (açılış-2 açılış-1'den sonra yapılır)")
    return dict(E=E, Q=Q, M=M, satir=satir, disari=disari, d0a=d0a, oz0c=oz0c, H19=H19, a1=a1, sorun=sorun)


def cmd_kuru(a, O):
    import numpy as np
    print("KURU MOD — hiçbir preds_test_kilitli.csv / test_kilitli.json / test.parquet açılmadı (yalnız varlık).")
    print(f"Kilit a2: {'VAR (ac reddedilir)' if KILIT.exists() else 'yok'} · a1: {O['a1'].get('durum') if O['a1'] else 'YOK'}"
          f" · betik sha256 {sha256(Path(__file__))}")
    print(f"Sha kayıtları: kart H21.md {sha256(KART)[:16]}… (sabit {'=' if sha256(KART) == KART_SHA256 else '≠'}); "
          f"a1 betik {A1_BETIK_SHA256[:16]}… (=); a1 sonuç json {A1_JSON_SHA256[:16]}… (=)")
    print("hücre | kol | n/10 | aşama | kilitli csv/json | donanım")
    for r in O["satir"]:
        print(f"{r['hucre']} | {r['kol']} | {r['n']}/10 | {r['asama']} | {r['kilitli_csv']}/{r['kilitli_json']} | {','.join(r['donanim'])}")
    print(f"Kuyruk {KUYRUK}: {len(O['Q'])} satır; sayılmayan: {', '.join(O['disari']) or '-'}")
    print("(0a) ön-uçuş (v2-gd): " + "; ".join(f"{d['hucre']} val {d['val']:.4f} {'<' if d['duser'] else '≥'} {d['esik']} "
                                              f"→ {'DÜŞTÜ' if d['beyan_dustu'] else 'kalır'}" for d in O["d0a"]))
    print("(0c) havuz_idx = H19 aynı-seed: " + ", ".join(f"{h}={x}" for h, x in O["oz0c"].items()))
    n_say = sum(r["n"] for r in O["satir"])
    print(f"Sayılan koşum: {n_say}/{len(HUCRELER) * len(KOLLAR) * len(SEEDLER)}; k = {len(HUCRELER)}, "
          f"sayım eşiği ⌈0.7k⌉ = {math.ceil(SAYIM_ORAN * len(HUCRELER) - 1e-12)}")
    print(f"--onay: {'var' if a.onay else 'VERİLMEDİ'}; hash-teyit json: "
          + (f"VAR, geçti={jyukle(TEYIT_JSON).get('gecti')}, kuru={jyukle(TEYIT_JSON).get('kuru')}" if TEYIT_JSON.exists() else "YOK"))
    # ── sahte uçtan uca
    sahte_ok = True
    if all(len(O["M"][hk(b, v)][kol]) == len(SEEDLER) for b, v in HUCRELER for kol in KOLLAR):
        rng = np.random.default_rng(SAHTE_RNG)
        meta = ikincil_meta(O["M"])
        for ad, (kay, bek) in SAHTE_SENARYO.items():
            T, F, VAL, ECE = sahte_veri(O["M"], kay, rng)
            R = analiz(T, F, VAL, ECE, O["H19"], meta, sahte=True)
            md = rapor_md(R, " [SAHTE — KURU SINAMA]")
            json.dumps(R, ensure_ascii=False, default=float)
            ok = R["birincil"]["karar"].startswith(bek)
            sahte_ok &= ok
            B = R["birincil"]
            print(f"SAHTE[{ad}]: karar {B['karar']} (beklenen {bek}) {'OK' if ok else 'HATA'} · P {B['toplu']['p']:.2e} "
                  f"HL {B['toplu']['HL']:+.3f} n {B['toplu']['n']} #G>0 {B['n_pozitif']}/{R['k']} · val {R['val']['karar']} · "
                  f"bayrak {len(R['esikler'])} · md {len(md)} kr")
            if a.kuru_md and ad == "AKTARILIR":
                Path(a.kuru_md).write_text(md, encoding="utf-8")
                print(f"  sahte rapor: {a.kuru_md}")
    else:
        sahte_ok = False
    print("Sorunlar: " + ("yok" if not O["sorun"] else "\n  " + "\n  ".join(O["sorun"])))
    gecti = not O["sorun"] and sahte_ok
    print(f"KURU SINAMA: {'GEÇTİ' if gecti else 'GEÇMEDİ'}")
    return 0 if gecti else 3


# ───────────────────────── ac ─────────────────────────
def test_oku(p: Path):
    """KİLİTTEN SONRA. preds_test_kilitli.csv: idx,label,pred,proba_* (açılış-1 metrik_csv yolu + ECE)."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score
    df = pd.read_csv(p)
    if not {"idx", "label", "pred"} <= set(df.columns):
        raise SystemExit(f"HATA: {p} başlığı beklenmedik: {list(df.columns)[:5]}")
    y, pr = df["label"].to_numpy(), df["pred"].to_numpy()
    pc = sorted([c for c in df.columns if c.startswith("proba_")], key=lambda c: int(c.split("_")[1]))
    e = ece(df[pc].to_numpy(dtype=float), y) if pc else float("nan")
    return dict(acc=float((pr == y).mean()), f1=float(f1_score(y, pr, average="macro")), ece=e, n=len(df),
                etiket_hash=hashlib.sha256(y.astype("int64").tobytes()).hexdigest())


def cmd_ac(a):
    if KILIT.exists():
        print(f"HATA: v2 açılış-2 kilidi ZATEN AÇILDI ({KILIT}). İkinci açılış reddedildi.\n"
              f"Kilit içeriği:\n{KILIT.read_text(encoding='utf-8')}", file=sys.stderr)
        return 4
    O = on_kosullar()
    if a.kuru:
        return cmd_kuru(a, O)
    if not a.onay:
        raise SystemExit("HATA: --onay verilmedi (kullanıcı açılış-2 onayı zorunlu; kilide yazılır).")
    if O["sorun"]:
        raise SystemExit("HATA: ön koşul sorunları, test açılmadı:\n  " + "\n  ".join(O["sorun"]))
    teyit = jyukle(TEYIT_JSON) if TEYIT_JSON.exists() else None
    if not a.teyitsiz and (not teyit or teyit.get("kuru") or not teyit.get("gecti")):
        raise SystemExit("HATA: v2-a2-hash-teyit yok ya da GEÇMEDİ. Önce `hash-teyit`; ya da kullanıcı kararıyla --teyitsiz.")
    M, H19 = O["M"], O["H19"]
    meta = ikincil_meta(M)

    # ── KİLİT (münhasır; test bundan SONRA açılır)
    kilit = dict(zaman=datetime.now().isoformat(timespec="seconds"), durum="AÇILIYOR", onay=a.onay,
                 hucreler=[hk(*x) for x in HUCRELER], k=len(HUCRELER), dusen={hk(*x): n for x, n in DUSEN_0A.items()},
                 teyitsiz=bool(a.teyitsiz), betik=str(Path(__file__)), betik_sha256=sha256(Path(__file__)),
                 kart_sha256=KART_SHA256, hash_teyit=dict(gecti=teyit.get("gecti"), zaman=teyit.get("zaman")) if teyit else None)
    try:
        fd = os.open(KILIT, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        print("HATA: kilit eşzamanlı oluşturulmuş; reddedildi.", file=sys.stderr); return 4
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(kilit, ensure_ascii=False, indent=2))

    import numpy as np
    uyari = []
    # H19 MPNet etiket dizisi (aynı veri, baseline s0) — test sırası/etiket hizası denetimi
    ref_et = {}
    for v in sorted({v for _, v in HUCRELER}):
        r0 = test_oku(RUNS / H19[v]["run_id"]["baseline"][0] / KILITLI_CSV)
        ref_et[v] = (r0["etiket_hash"], r0["n"])
    T, F, VAL, ECE, RUN = ({} for _ in range(5))
    for b, v in HUCRELER:
        h = hk(b, v)
        for D in (T, F, VAL, ECE, RUN):
            D[h] = {}
        for kol in KOLLAR:
            xs, fs, vs, es, rs = [], [], [], [], []
            for s in SEEDLER:
                kk = M[h][kol][s]
                r = test_oku(kk["dir"] / KILITLI_CSV)
                if (r["etiket_hash"], r["n"]) != ref_et[v]:
                    raise SystemExit(f"HATA: {kk['run_id']} test etiket dizisi/n H19 MPNet ({v}) ile farklı.")
                tj = kk["dir"] / KILITLI_JSON
                if tj.exists():
                    tjv = jyukle(tj).get("test_accuracy")
                    if tjv is None or abs(tjv - r["acc"]) > 1e-12:
                        uyari.append(f"{kk['run_id']}: test_kilitli.json {tjv} ≠ csv {r['acc']}")
                xs.append(r["acc"]); fs.append(r["f1"]); vs.append(kk["val"]); es.append(r["ece"]); rs.append(kk["run_id"])
            T[h][kol], F[h][kol], VAL[h][kol], ECE[h][kol] = map(np.array, (xs, fs, vs, es))
            RUN[h][kol] = {f"s{s}": x for s, x in zip(SEEDLER, rs)}
    R = analiz(T, F, VAL, ECE, H19, meta, sahte=False)
    R.update(zaman=kilit["zaman"], onay=a.onay, betik_sha256=kilit["betik_sha256"], kart_sha256=KART_SHA256,
             run_id=RUN, h19_ref={v: dict(delta_v=x["delta_v"], kmeans_ort10=x["kmeans_ort10"],
                                          kmeans_ort20=x["kmeans_ort20"]) for v, x in H19.items()},
             onucus_0a=O["d0a"], havuz_idx_0c=O["oz0c"])
    R["uyarilar"] = uyari
    atomik_yaz(CIKTI_JSON, json.dumps(R, ensure_ascii=False, indent=2, default=float))
    atomik_yaz(CIKTI_MD, rapor_md(R))
    kilit.update(durum="AÇILDI", bitis=datetime.now().isoformat(timespec="seconds"),
                 ciktilar=[str(CIKTI_JSON.relative_to(WS)), str(CIKTI_MD.relative_to(WS))], uyari_sayisi=len(uyari),
                 H21=R["birincil"]["karar"])
    atomik_yaz(KILIT, json.dumps(kilit, ensure_ascii=False, indent=2))
    print(f"V2 AÇILIŞ-2 TAMAM. H21 {R['birincil']['karar']}. Yazıldı: {CIKTI_MD.name}/.json; kilit {KILIT.name}. "
          f"Uyarı {len(uyari)}, eşik bayrağı {len(R['esikler'])}")
    for u in uyari + R["esikler"]:
        print("  ", u)
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="komut", required=True)
    h = sp.add_parser("hash-teyit", help="açılış-2 A+ determinizm (yalnız SHA-256; test değeri hesaplanmaz)")
    h.add_argument("--kuru", action="store_true", help="test hash'i alma, dosya yazma")
    c = sp.add_parser("ac", help="v2 açılış-2 (H21) test kilidini TEK SEFER aç")
    c.add_argument("--kuru", action="store_true", help="test içeriğine dokunmadan denetim + sahte uçtan uca analiz")
    c.add_argument("--kuru-md", default=None, help="(yalnız --kuru) sahte AKTARILIR senaryosu raporunu bu yola yaz")
    c.add_argument("--onay", default=None, help="kullanıcı açılış-2 onayı (zorunlu; kilide yazılır)")
    c.add_argument("--teyitsiz", action="store_true", help="hash-teyit GEÇTİ olmadan aç (kullanıcı kararı)")
    a = p.parse_args()
    if a.komut == "ac" and a.kuru_md and not a.kuru:
        raise SystemExit("HATA: --kuru-md yalnız --kuru ile.")
    return cmd_hash_teyit(a) if a.komut == "hash-teyit" else cmd_ac(a)


if __name__ == "__main__":
    sys.exit(main())
