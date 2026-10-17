# -*- coding: utf-8 -*-
"""Birden çok kuyruğa bölünmüş tek bir turun beklenti kapısını koşar (şef, 2026-10-04).

beklenti_kontrol.py koşumları tek kuyruk adına göre süzer; tur 1 bellek kesilmesi yüzünden tur1-v2 + tur1-v3'e
bölündü. Bu sarmalayıcı betiği DEĞİŞTİRMEZ: modülü içe aktarır, `kosumlar` fonksiyonunu verilen kuyrukların
birleşimini döndürecek şekilde sarar ve aynı main()'i koşturur. Rapor adı ilk kuyruğun adıyla yazılır.

  python kapi_birlesik.py --kok WS --kuyruklar tur1-v2 tur1-v3 --asama 3 --beklenti WS/kuyruk/tur1-v3.beklenti.json [--yetim-disla]

--yetim-disla (tur 2, deney-yürütücü; tur 1 yanlış alarmı dersi): rc=96 (yetim damgası) ya da rc=98 (zaman) koşum,
AYNI varyant+seed için verilen kuyruklardan birinde rc=0 bir koşum varsa (yani yeniden koşulmuşsa) birleşik kapıdan
düşülür ve stdout'a listelenir. Yeniden koşulmamış yetim düşülmez (gerçek eksik İHLAL kalır). Varsayılan: kapalı.
"""
import argparse, importlib.util, sys
from pathlib import Path

SK = Path(__file__).resolve().parents[1] / "tools" / "beklenti_kontrol.py"

p = argparse.ArgumentParser()
p.add_argument("--kok", required=True); p.add_argument("--kuyruklar", nargs="+", required=True)
p.add_argument("--asama", type=int, required=True); p.add_argument("--beklenti", required=True)
p.add_argument("--yetim-disla", action="store_true", help="yeniden koşulmuş rc=96/98 koşumları kapıdan düş")
a = p.parse_args()

spec = importlib.util.spec_from_file_location("beklenti_kontrol", SK)
bk = importlib.util.module_from_spec(spec); spec.loader.exec_module(bk)
asil = bk.kosumlar


def birlesik(kok, kuyruk, asama):
    out = []
    for k in a.kuyruklar:
        out += asil(kok, k, asama)
    if a.yetim_disla:
        basarili = {(x["varyant"], x["seed"]) for x in out if x["rc"] == 0}
        dus = [x for x in out if x["rc"] in (96, 98) and (x["varyant"], x["seed"]) in basarili]
        for x in dus:
            print(f"[kapi_birlesik] yeniden koşulmuş yetim düşüldü: {x['run_id']} rc={x['rc']}")
        out = [x for x in out if x not in dus]
    return out


bk.kosumlar = birlesik
sys.argv = [str(SK), "--kok", a.kok, "--kuyruk", "+".join(a.kuyruklar), "--asama", str(a.asama), "--beklenti", a.beklenti]
sys.exit(bk.main())
