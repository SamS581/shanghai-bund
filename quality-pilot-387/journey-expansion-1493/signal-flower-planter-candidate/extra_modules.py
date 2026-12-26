from initial_fit import fit
from crop_context import *
tgt=[176.,-5.1,518.2];f=1100
# Explicit source picks at visible red cap centers, not predicted extrapolated coordinates.
obs={
5:{58:[460,281],59:[427,302],60:[408,308],61:[392,319],62:[379,316]},
6:{58:[431,273],59:[396,296],60:[376,304],61:[356,314],62:[344,313]},
7:{58:[409,264],59:[367,293],60:[345,300],61:[323,311],62:[310,310]},
8:{58:[383,258],59:[340,288],60:[315,298],61:[291,307],62:[275,302]},
9:{58:[358,249],59:[314,284],60:[286,294],61:[260,304],62:[239,299]},
}
hold={5:{63:[353,330],64:[315,337]},6:{63:[316,328],64:[276,336]},7:{63:[277,324],64:[238,333]},8:{63:[237,320],64:[199,331]},9:{63:[199,317],64:[159,329]}}
import crop_context as cc
rows={}
for k,d in obs.items():
 p,e=fit(d,tgt,f);cc.F=f;he={i:float(np.linalg.norm(project(C[i],p,tgt)-xy))for i,xy in hold[k].items()};print(k,p,list(e.values()),he)
 rows[k]={'xyz':p.tolist(),'trainMedianPx':float(np.median(list(e.values()))),'trainMaxPx':float(max(e.values())),'holdoutPx':he}
(O/'planter-extra-centers-private.json').write_text(json.dumps({'rows':rows,'limits':'Additional centers visually identified independently, not extrapolated. Frames63/64 excluded from fitting.'},indent=2))
