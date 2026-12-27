"""Fit vertical facade planes from independently matched three-or-more view tracks.
Plane consensus explicitly weighted by distinct cameras and vertical extent, not RGB pixels.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-guangming-shaft-1778';C=J/'signal-south-guangming-1768';a=json.load(open(D/'shaft-tracks-public.json'));P=np.asarray([x['worldXYZ']for x in a['records']]);rng=np.random.default_rng(1779)
if len(P)<30:raise ValueError('Insufficient tracks')
# Longer-baseline tracks and 3+ observations establish reliable static planes.
ok=np.array([r['baselineM']>=12 for r in a['records']]);Q=P[ok];print('eligible',len(Q))
mask=np.ones(len(Q),bool);planes=[]
for it in range(4):
 q=Q[mask];best=None
 if len(q)<25:break
 for _ in range(3500):
  a0,b=q[rng.choice(len(q),2,replace=False),:][:,[0,2]];e=b-a0;L=np.linalg.norm(e)
  if L<3:continue
  n=np.array([-e[1],e[0]])/L;c=n@a0;d=np.abs(q[:,[0,2]]@n-c);m=d<.85
  if m.sum()<20:continue
  heights=q[m,1];span=np.percentile(heights,90)-np.percentile(heights,10);score=m.sum()*min(1,span/60)
  if best is None or score>best[0]:best=(score,m,n,c)
 if best is None:break
 # orthogonal least squares then tight residual classification
 _,m,n,c=best
 for _ in range(3):
  z=q[m][:,[0,2]];center=z.mean(0);_,_,vh=np.linalg.svd(z-center,full_matrices=False);n=vh[-1];c=n@center;d=np.abs(q[:,[0,2]]@n-c);m=d<.85
 e=np.array([n[1],-n[0]]);z=q[m];t=z[:,[0,2]]@e;h=z[:,1];rec={'normalXZ':n.tolist(),'offset':float(c),'count':int(m.sum()),'medianResidualM':float(np.median(d[m])),'heightPercentilesM':np.percentile(h,[5,50,95]).tolist(),'alongPercentilesM':np.percentile(t,[5,50,95]).tolist(),'pointMeanXYZ':z.mean(0).tolist()}
 planes.append(rec);idx=np.flatnonzero(mask);mask[idx[m]]=False
 print(rec)
out={'limits':'Vertical-plane robust fit to three-view triangulated training features. Planes approximate outer shaft walls; no full wall model or independent silhouette validation yet. Repetitive windows may produce outliers.','eligibleTracks':len(Q),'planes':planes,'unassignedTracks':int(mask.sum())}
(D/'shaft-planes-public.json').write_text(json.dumps(out,indent=2))
# Geographic top-view point distribution, illustrated directly from measured data.
im=Image.new('RGB',(800,760),'#18232f');d=ImageDraw.Draw(im);bbox=np.array([[130.,600.],[200.,672.]])
def proj(p):
 p=np.asarray(p);return tuple(((p-bbox[0])/(bbox[1]-bbox[0])*[700,660]+[50,50]).tolist())
for x in range(130,201,10):d.line([proj([x,600]),proj([x,672])],fill='#354450');d.text(proj([x,600]),str(x),fill='white')
for z in range(600,673,10):d.line([proj([130,z]),proj([200,z])],fill='#354450');d.text(proj([130,z]),str(z),fill='white')
for p in Q:
 x,y=proj(p[[0,2]]);d.ellipse((x-2,y-2,x+2,y+2),fill='#9dd0da')
for k,p in enumerate(planes):
 n=np.asarray(p['normalXZ']);e=np.array([n[1],-n[0]]);c=p['offset'];mn,_,mx=p['alongPercentilesM'];d.line([proj(n*c+e*mn),proj(n*c+e*mx)],fill=['#ffa460','#e0e659','#ff7ca6','#ad8cff'][k],width=4)
d.text((50,14),f'{len(Q)} measured multi-view tracks; vertical plane consensus (top view X/Z)',fill='white');im.save(D/'shaft-plane-consensus-private.jpg',quality=94)
