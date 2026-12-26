"""Joint many-building fit in the northern context, incorporating independent
3D-GloBFP shape/height alternatives for three pre-2020 OSM footprints.
2020 height estimates are NOT trusted as measurements: tall control estimates
can be severely low. Optimize only five training views, reserve two training
checks and three whole-photo holdouts. Preserve all explicitly tagged heights.
"""
from pathlib import Path
import numpy as np,json,cv2,math,xml.etree.ElementTree as ET
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0].replace('height-trial.in','height-joint-trial.in').replace('height-trial.out','height-joint-trial.out'),'1200 shared training/raster','exec'))
GLO=json.load(open(d/'globfp-1208-public.json'));rows={r['sceneIndex']:r for r in GLO['rows'] if r['sceneIndex'] is not None};raw=json.load(open(d/'globfp-subset-1208.geojson'));root=ET.parse(d/'osm-small-area-1205-public.osm').getroot();tags={e.attrib['id']:{t.attrib['k']:t.attrib['v'] for t in e.findall('tag')} for e in root.findall('way')};ids=[90,101,110];Vcenter={i:np.mean(np.asarray(q['V'])[:,[0,2]],axis=0) for i,q in enumerate(D)}
# Scene neighbors whose geometry can compensate for incorrect overlapping tall
# target masses. Explicit source height tags remain unchanged.
N=[i for i in range(len(D)) if min(np.linalg.norm(Vcenter[i]-Vcenter[t]) for t in ids)<125 and i in rows and not tags.get(D[i]['object'].split()[-1],{}).get('height')]
Ptree=cKDTree(P[:,[0,2]]);options={}
for i in N:
 q=current.get(i,D[i]);V=np.array(q['V']);top=float(V[:,1].max());bottom=float(V[:,1].min());oldH=top-bottom
 # retain land area orientation and source footprint. 2020 RF only one proposal,
 # never a direct truth, especially tall estimates. Use source high estimates
 # and fit candidates around the existing scene and local point cloud.
 row=rows[i];h0=float(row['best']['heightM']);iou=float(row['best']['IoU'])
 if i not in ids and oldH<40 and h0<40:continue
 if tags.get(D[i]['object'].split()[-1],{}).get('building:levels'):
  fl=float(tags[D[i]['object'].split()[-1]]['building:levels']);lo=max(8,fl*2.8);hi=fl*4.3
 else:lo=8;hi=max(70,oldH+45)
 poly=cv2.convexHull(V[:,[0,2]].astype('f4')).reshape(-1,2)
 near=Ptree.query_ball_point(Vcenter[i],max(np.linalg.norm(V[:,[0,2]]-Vcenter[i],axis=1))+5)
 y=P[[n for n in near if cv2.pointPolygonTest(poly,tuple(map(float,P[n,[0,2]])),True)>-3],1]
 H={oldH}
 if i in ids:H.update([15,20,30,40,50,60,75,90,105,120,h0,h0*1.3,h0*1.7])
 else:H.update([oldH-15,oldH+15,oldH-30,oldH+30])
 if iou>.3:H.update([h0,h0*1.25])
 if len(y)>=8:H.update([float(np.percentile(y,70)-bottom),float(np.percentile(y,90)-bottom)])
 opts=[]
 for h in sorted(set(round(float(a),1) for a in H if lo<=a<=hi and abs(a-oldH)>3)):
  v=V.copy();v[:,1]=np.where(v[:,1]>bottom+.5,bottom+h*(v[:,1]-bottom)/max(oldH,.1),v[:,1]);opts.append({'object':q['object'],'V':v.tolist(),'F':q['F'],'method':'source bounds and training skyline joint height fit','heightM':h})
 if opts:options[i]=opts
N=list(options);print('candidate objects',N,'options',sum(map(len,options.values())),flush=True)
FIT=[q for q in train if q['name'] in fitkeys];CHECK=[q for q in train if q['name'] in checkkeys];A=raster(current,train);R={}
for q in train:
 key=q['name'];R[key]=maximum_filter(np.isin(A[key],N),size=55)>0
def evaluate(B,views):
 ans={}
 for q in views:
  key=q['name'];sky,bld=maps[key];m=R[key];b=B[key]>=0;a=A[key]>=0
  ans[key]={'sky':int((sky&m&b).sum()),'true':int((bld&m&b).sum()),'baseSky':int((sky&m&a).sum()),'baseTrue':int((bld&m&a).sum())}
 return ans
def totals(a):
 return {k:sum(z[k] for z in a.values()) for k in ['sky','true','baseSky','baseTrue']}
def value(a):
 s=totals(a);return (s['baseSky']-s['sky'])-4.0*max(0,s['baseTrue']-s['true'])
# Two different starting hypotheses: previous geometry and 2020-guided
# low podium/roof candidates. Coordinate descent on joint silhouette objective.
def initial(low):
 J=dict(current)
 if low:
  for i in ids:
   est=rows[i]['best']['heightM'];J[i]=min(options[i],key=lambda q:abs(q['heightM']-est))
 return J
runs=[];best=None
for low in (True,False):
 J=initial(low);val=value(evaluate(raster(J,FIT),FIT));print('1213 initial',low,val,flush=True)
 # each object optimized against full current silhouette, not own ID plane.
 for sweep in range(2):
  changed=0
  for i in ids+[a for a in N if a not in ids]:
   base=J.get(i,D[i]);choice=base;bestv=val
   cand=options[i]+[current.get(i,D[i])]
   for c in cand:
    v=value(evaluate(raster({**J,i:c},FIT),FIT))
    if v>bestv+25:bestv=v;choice=c
   if choice is not base:
    J[i]=choice;val=bestv;changed+=1
  print('1213 sweep',low,sweep,changed,val,flush=True)
  if not changed:break
 f=evaluate(raster(J,FIT),FIT);c=evaluate(raster(J,CHECK),CHECK);ft=totals(f);ct=totals(c);good=(ft['baseSky']-ft['sky']>100 and ct['baseSky']-ct['sky']>40 and ft['true']>=.997*ft['baseTrue'] and ct['true']>=.997*ct['baseTrue'] and value(c)>0)
 # only training checks control candidate promotion
 changes={i:q for i,q in J.items() if i not in current or q!=current[i]}
 run={'lowStart':low,'fit':ft,'check':ct,'fitObjective':value(f),'checkObjective':value(c),'selectedChanges':[{ 'id':i,'heightM':float(np.ptp(np.asarray(q['V'])[:,1]))} for i,q in changes.items()],'qualifies':bool(good)};print('1213',run,flush=True);runs.append(run)
 if good and (best is None or value(f)>best[0]):best=(value(f),J,changes)
sel=best[2] if best else {};J=best[1] if best else current;B=raster(J,Q);AA=raster(current,Q);metrics=[]
for q in Q:
 k=q['name'];sky,bld=maps[k];a=AA[k]>=0;b=B[k]>=0;metrics.append({'case':k,'role':q['role'],'priorFalseSky':int((sky&a).sum()),'candidateFalseSky':int((sky&b).sum()),'priorBuildingOverlap':int((bld&a).sum()),'candidateBuildingOverlap':int((bld&b).sum())})
(d/'joint-sky-priority-1213-private.json').write_text(json.dumps({str(i):q for i,q in sel.items()}));(d/'joint-sky-priority-1213-public.json').write_text(json.dumps({'sources':'OSM ODbL 1.0 and 3D-GloBFP CC BY 4.0 (Che et al., 2025 metadata https://doi.org/10.5281/zenodo.15487037), actual static stereo and semantic training views. GloBFP values weak estimates, not exact heights.','runs':runs,'candidateObjectCount':len(N),'wholePhotoEvaluation':metrics,'selectedObjectCount':len(sel),'limits':'Scene geometric occupancy check only, not actual render. Explicit OSM heights unchanged. Two separated training checks and whole-photo holdout results reported after choice.'},indent=2));print('1213 FINAL',len(sel),metrics,flush=True)
