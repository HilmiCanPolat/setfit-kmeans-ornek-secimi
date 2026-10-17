#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""leaderboard_test.py — sonuclar/test-sonuclari.json (+ betimsel önbellek) → sonuclar/leaderboard-test.md.
Yeni test hesabı yapmaz; yalnız k5_test_ac.py çıktısını ve k5_betimsel_test_sonrasi.py önbelleğini (val seviyeleri,
felaket sayıları) biçimlendirir."""
import json
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
R = json.loads((WS / "sonuclar/test-sonuclari.json").read_text(encoding="utf-8"))
B = json.loads((WS / "sonuclar/analiz_cache/k5_betimsel_cikti.json").read_text(encoding="utf-8"))
AD = {"sst2": "SST-2", "cr": "CR", "trec": "TREC", "agnews": "AG News"}
KOL_ACK = {"kmeans": "kmeans (kazanan; H03/H03b)", "R20": "R20 = rakip SetFit rastgele (baseline s0–9 ∪ K0 s10–19)",
           "vekil8": "vekil8 (H02/H16; oracle-etiketli havuz bilgisi)", "kmeansrast": "kmeansrast (yalnız kapsama; H04)",
           "tipik8": "tipik8 (yalnız merkezlik; H10)"}
KARS = {}
for A in R["aileler"]:
    for k, e in A["sonuc"].items():
        kol, rest = k.split("↔"); ref, v = rest.split("|")
        KARS[(kol, v)] = (A["ad"], ref, e)

L = ["# Test leaderboard'u (K5 — test kilidi bir kez açıldı)", "",
     f"*Kaynak: `sonuclar/test-sonuclari.json` ({R['zaman']}, `scripts/k5_test_ac.py ac`). Üreten: `scripts/leaderboard_test.py`. "
     "Val sütunu aynı koşumların `val_accuracy` ortalamasıdır (`sonuclar/analiz_cache/k5_betimsel_cikti.json`). "
     "Sıralama test ortalamasına göre; **sıralama bir seçim değildir**: kazanan (kmeans) test açılmadan, yalnız val ile donduruldu. "
     "Δ, p ve Holm ön-kayıtlı ailelerden (Aile 1 kmeans↔R20 Holm4, Aile 2 vekil8↔R20 Holm4, Aile 3 ablasyon ↔ K0 Holm6). "
     "\"anlamlı\" = Holm-düzeltilmiş eşli t p < 0.05 VE Δ ≥ 0.5 puan. Son iki sütun test sonrası betimseldir.*", ""]
for v in ["sst2", "cr", "trec", "agnews"]:
    L += [f"## {AD[v]}", "",
          "| # | Kol | n | test acc ort ± std | min | val ort (aynı koşumlar) | test macro-F1 | Δ test (puan) [boot %95] | kıyas | eşli t p (Holm) | anlamlı | std oranı | test < 0.70 (betimsel) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    sat = [(kol, oz[v]) for kol, oz in R["kol_ozet"].items() if v in oz]
    sat.sort(key=lambda x: -x[1]["ort"])
    for i, (kol, o) in enumerate(sat, 1):
        val = B["seviye"].get(f"{kol}|{v}", {}).get("val")
        if (kol, v) in KARS:
            aile, ref, e = KARS[(kol, v)]
            d = f"{e['D_puan']:+.2f} [{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}]"
            p = f"{e['t_p']:.3g} ({e['t_p_holm']:.3g})"
            an = "**EVET**" if e["anlamli"] else "hayır"
            so = f"{e['std_oran']:.2f}"
            kv = f"{ref} ({aile.split(' (')[0]})"
        else:
            d, p, an, so, kv = "—", "—", "—", "—", "(referans)" if kol == "R20" else "—"
        fel = sum(1 for x in o["seed_deger"].values() if x < 0.70)
        L.append(f"| {i} | {KOL_ACK[kol]} | {o['n']} | {o['ort']*100:.2f} ± {o['std']*100:.2f} | {o['min']*100:.2f} | "
                 f"{val:.2f} | {o['f1_ort']*100:.2f} | {d} | {kv} | {p} | {an} | {so} | {fel}/{o['n']} |")
    if v in R.get("literatur", {}):
        lt = R["literatur"][v]
        L.append(f"\nLiteratür çıpası (rakip, N=8): R20 test {lt['R20_test_ort']:.2f} ± {lt['R20_test_std']:.2f} ↔ "
                 f"{lt['lit_ort']} ± {lt['lit_std']} ({lt['kaynak']}); fark {lt['fark']:+.2f} → tolerans içinde: "
                 f"{'EVET' if lt['tolerans_ici'] else 'HAYIR'}.")
    if v == "cr":
        c = R["cr_8_vs_64"]
        L.append(f"CR betimsel (Holm dışı): kmeans N=8 test {c['kmeans_cr_test_ort']:.2f} ↔ SetFit N=64 {c['N64']['deger']} ± {c['N64']['std']} ({c['N64']['kaynak'].split(' (')[0]}). "
                 "R20'nin de literatür N=8 değerinin +1.27 üstünde okunduğuna dikkat (seviye kayması); kazanç olarak kmeans−R20 = +1.04 (n.s.) "
                 "< N=64−N=8 = +1.9 (Tunstall 2022 T2). \"8 = 64\" iddiası kurulmaz (`karar.md` §5).")
    L.append("")
a1 = next(A for A in R["aileler"] if A["ad"].startswith("Aile 1"))
e = R["etkilesim"]
L += ["## Özet satırları", "",
      f"- Aile 1 Δ̄ (4 veri) = {a1['D_ort_puan']:+.2f} puan; toplu 80-çift z-Wilcoxon p = {a1['toplu_z_wilcoxon']['p']:.4f} "
      f"(kazanç {a1['toplu_z_wilcoxon']['kazanc']}). Val'de: Δ̄ +1.83, p = 4.1e−6.",
      f"- Ön-kayıtlı etkileşim I_TREC (s10–19, n=10) = {e['I_puan']:+.2f} [{e['ci_puan'][0]:+.2f}, {e['ci_puan'][1]:+.2f}], "
      f"t p = {e['t_p']:.3f}, W p = {e['w_p']:.3f} (val +9.91, p 1.1e−4).",
      "- A+ determinizm teyidi GEÇTİ (8/8 hash aynı; `k5-hash-teyit.md`).", ""]
(WS / "sonuclar/leaderboard-test.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
