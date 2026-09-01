"""V4 final tables: real episode length (policy_query_count) + seed-noise ruler."""
import json, glob, os, statistics as st
M4="outputs/v3_eval/matrix_20260821_200750/json"
SL="outputs/v3_eval/scn17_slowdiag/json"
rows=[("V4-full(3seed)",["nogoal3","v4full43","v4full44"]),("V4-nosup",["v4nosup"]),
      ("V4-noroll(3seed)",["v4noroll","v4noroll43","v4noroll44"]),("V4-noattn",["v4noattn"]),
      ("V4-goalseeded",["bevsup3"]),("legacy-noroll",["noroll3"])]
def table(dirp,scn,title):
    print("\n"+"="*92+f"\n  {title}\n"+"="*92)
    print(f"{'model':<22}{'succ%':>8}{'coll%':>8}{'ep_len':>9}{'cap':>5}{'n':>4}")
    for lab,keys in rows:
        su,co,ln,cap=[],[],[],0
        for k in keys:
            for f in glob.glob(os.path.join(dirp,f"{k}_scn{scn}_seed*.json")):
                d=json.load(open(f)); dc=max(d.get("done_count",0),1)
                su.append(d.get("success_count",0)/dc*100); co.append(d.get("collision_count",0)/dc*100)
                pq=d.get("policy_query_count")
                if pq: ln.append(float(pq)*float(d.get("num_envs",1024))/dc)
                if pq and int(pq)>=int(d.get("steps",800)): cap+=1
        if su:
            m=lambda v: st.mean(v) if v else float("nan")
            print(f"{lab:<22}{m(su):>8.1f}{m(co):>8.1f}{m(ln):>9.1f}{cap:>5}{len(su):>4}")
for scn,t in [("16","scn16 in-dist 0.9-1.9"),("17","scn17 headon 0.9-1.9"),("18","scn18 curve OOD 0.9-1.9")]:
    table(M4,scn,t)
table(SL,"17","scn17 SLOW 0.5-0.9 (cap>0 = right-censored by 800-step limit)")
def ruler(title, keys):
    print(f"\n== seed-noise ruler ({title} collision%) ==")
    for scn in ["16", "17", "18"]:
        vals = []
        for k in keys:
            cs = []
            for f in glob.glob(os.path.join(M4, f"{k}_scn{scn}_seed*.json")):
                d = json.load(open(f)); cs.append(d["collision_count"] / max(d["done_count"], 1) * 100)
            if cs: vals.append(st.mean(cs))
        if len(vals) >= 2:
            print(f"scn{scn}: {[round(v, 1) for v in vals]} n={len(vals)} sigma={st.stdev(vals):.2f}")
        elif vals:
            print(f"scn{scn}: {[round(v, 1) for v in vals]} n=1 (single training seed)")
ruler("V4-full s42/43/44", ["nogoal3", "v4full43", "v4full44"])
ruler("V4-noroll s42/43/44", ["v4noroll", "v4noroll43", "v4noroll44"])
