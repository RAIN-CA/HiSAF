#!/usr/bin/env python3
"""分析 passing-side:d-behind% / s-behind% / 最小间距 vs 速度。用法: python 本脚本 <sweep目录>/passing_side"""
import json, glob, os, sys, csv
from collections import defaultdict
d=sys.argv[1] if len(sys.argv)>1 else "."
agg=defaultdict(lambda: defaultdict(list))
for f in sorted(glob.glob(os.path.join(d,"*.json"))):
    b=os.path.basename(f)[:-5]
    try: variant,rest=b.split("_speed"); sp,sd=rest.split("_seed")
    except ValueError: continue
    j=json.load(open(f)); cd=j.get("counts_d",j.get("counts",{})); cs=j.get("counts_s",{})
    fbd=cd.get("front",0)+cd.get("behind",0); fbs=cs.get("front",0)+cs.get("behind",0)
    a=agg[(variant,float(sp))]
    a["bd"].append(cd.get("behind",0)/fbd if fbd else None)
    a["bs"].append(cs.get("behind",0)/fbs if fbs else None)
    a["mg"].append(j.get("min_dist_mean_success"))
def mean(xs): xs=[x for x in xs if x is not None]; return sum(xs)/len(xs) if xs else None
speeds=sorted({s for (_,s) in agg}); variants=sorted({v for (v,_) in agg})
def fmt(x,pct):
    if x is None: return "  n/a"
    return f"{100*x:5.1f}" if pct else f"{x:5.2f}"
for metric,name,pct in [("bd","d-behind%",True),("bs","s-behind%",True),("mg","min_dist(m)",False)]:
    print(f"\n--- {name} ---"); print(f"{'speed':>6} |"+"".join(f" {v:>10} |" for v in variants))
    for s in speeds:
        print(f"{s:6.2f} |"+"".join(f" {fmt(mean(agg[(v,s)][metric]),pct):>10} |" for v in variants))
outcsv=os.path.join(os.path.dirname(d.rstrip('/')),"passing_side_full_analysis.csv")
with open(outcsv,"w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["speed","variant","d_behind_pct","s_behind_pct","min_dist_mean"])
    for s in speeds:
        for v in variants:
            a=agg[(v,s)]; bd=mean(a["bd"]); bs=mean(a["bs"]); mg=mean(a["mg"])
            w.writerow([f"{s:.2f}",v,"" if bd is None else f"{100*bd:.1f}","" if bs is None else f"{100*bs:.1f}","" if mg is None else f"{mg:.4f}"])
print(f"\nCSV -> {outcsv}")
