"""Training-only cap of another gross north context height mismatch.
Exact original footprint and geometry below new cap preserved. 1023
sparse stereo height supports bounds; no claim of exact tower identity."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'geometry-audit-1061';G=json.load(open(p/'actual-north-context-1029-private.json'));oid=next(i for i,q in enumerate(G) if '442978944' in q['object']);G0=G[oid];verts=np.array(G0['V']);top=verts[:,1].max();V=[q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'];cases=[]
for q in V:
 f=np.load(d/(q['name']+'-raster-1061-private.npz'));m=f['ids']==oid
 if not m.any():continue
 y,x=np.where(m);lo=np.array([x.min(),y.min()]);hi=np.array([x.max()+1,y.max()+1]);a=m[lo[1]:hi[1],lo[0]:hi[0]];S=f['sky'][lo[1]:hi[1],lo[0]:hi[0]]&a;B=f['building'][lo[1]:hi[1],lo[0]:hi[0]]&a;cases.append((q,lo,hi,S,B))
def project(P,q):
 a=(P-q['C'])@np.array(q['R']).T;uv=a[:,:2]/a[:,2:]*q['F']+np.asarray(q['shape'][::-1])/2;return uv
def eval(height):
 P=verts.copy();P[:,1]=np.minimum(P[:,1],height);rows=[]
 for q,lo,hi,S,B in cases:
  uv=project(P,q)-lo;im=Image.new('L',tuple((hi-lo).tolist()));dr=ImageDraw.Draw(im)
  for f in G0['F']:dr.polygon([tuple(u) for u in uv[f]],fill=1)
  m=np.asarray(im)>0;rows.append({'case':q['name'],'oldSkyFalse':int(S.sum()),'newSkyFalse':int((S&m).sum()),'oldBuilding':int(B.sum()),'lostBuilding':int((B&~m).sum())})
 s0=sum(q['oldSkyFalse'] for q in rows);s=sum(q['newSkyFalse'] for q in rows);lost=sum(q['lostBuilding'] for q in rows);b=sum(q['oldBuilding'] for q in rows)
 # Stereo 90–99th heights around137.5–142.1 m, favor those without
 # demanding all stereo points belong to this exact volume.
 return s+1.3*lost+max(0,137.5-height)**2*12,rows
options=[]
for height in np.arange(130,top,.5):
 score,rows=eval(height);options.append((score,float(height),rows))
best=min(options,key=lambda a:a[0]);height=best[1];rows=best[2];P=verts.copy();P[:,1]=np.minimum(P[:,1],height);report={'object':G0['object'],'oldTopM':float(top),'newTopM':height,'originalFootprintPreserved':True,'rows':rows,'trainingSkyFalseBase':sum(q['oldSkyFalse'] for q in rows),'trainingSkyFalseCandidate':sum(q['newSkyFalse'] for q in rows),'trainingBuildingOverlap':sum(q['oldBuilding'] for q in rows),'trainingLostBuildingPixels':sum(q['lostBuilding'] for q in rows),'limits':'Training-only original target projected geometry subset; stereo height plausible but identity uncertain. Frozen candidate before reserve validation.'};(d/'tower-cap-1071-public.json').write_text(json.dumps(report,indent=2));(d/'tower-cap-1071-geometry-private.json').write_text(json.dumps({'V':P.tolist(),'F':G0['F']}));print(report,flush=True)
