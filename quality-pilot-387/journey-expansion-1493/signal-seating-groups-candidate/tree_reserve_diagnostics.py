import crop_context as cc
import json,numpy as np
O=cc.O;G=json.load(open(O/'five-young-tree-groups-geometry-v1-public.json'))['groups'];targets=json.load(open(O/'target-cameras-private.json'))['targets'];poses=json.load(open(cc.P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
cc.F=1100
# Independently hand-read source-only image close-ups. Omit support/tie where trunk identification is unclear.
obs={'B':{'87':{'root':[535,529],'tie':[540,424]},'92':{'root':[545,516],'tie':[551,414]}},'C':{'87':{'root':[536,502],'tie':[535,427]},'92':{'root':[535,515],'tie':[532,421]},'97':{'tie':[522,405]}},'D':{'87':{'tie':[538,405]},'92':{'root':[520,511],'tie':[526,415]},'97':{'root':[484,480],'tie':[489,403]}},'E':{'92':{'root':[549,488],'tie':[548,418]},'97':{'root':[524,481],'tie':[524,394]},'102':{'root':[519,475],'tie':[522,397]}},'F':{'92':{'root':[536,476],'tie':[530,409]},'97':{'root':[508,487],'tie':[500,398]}}}
res={}
for k,rows in obs.items():
 tar=np.array(targets[k]);r={}
 for i,oo in rows.items():
  p=poses[int(i)];assert p['role']=='appearance-reserve';c=np.array(p['candidateCameraLocalM']);rr={}
  for j,pkeys in [('root',['freeSourceRootXYZ','renderGroundRootXYZ']),('tie',['tieXYZ'])]:
   if j not in oo:continue
   for key in pkeys:
    estimate=cc.project(c,np.array(G[k][key]),tar)
    rr[key]=float(np.linalg.norm(estimate-oo[j]))
    print(k,i,key,oo[j],estimate,rr[key])
  r[i]=rr
 res[k]={'rawReserveResidualsPx':r,'reserveMedianPx':{key:float(np.median([rr[key]for rr in r.values()if key in rr]))for key in ['freeSourceRootXYZ','renderGroundRootXYZ','tieXYZ']}}
print({k:r['reserveMedianPx']for k,r in res.items()})
res['limitations']='Approximate human annotations to clear root/trunk tie only, wholly withheld panorama raw candidate poses without reserve fitting. 1100px focal length; plausible ~2–5px annotation uncertainty; source root vs selected physical ground root compared separately. No independent canopy segmentation metric or whole-image appearance claim.'
(O/'tree-whole-reserve-validation-public.json').write_text(json.dumps(res,indent=2));(O/'tree-whole-reserve-observations-private.json').write_text(json.dumps(obs,indent=2))
