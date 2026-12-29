"""Training-only rail-top trace projection onto measured deck elevation, diagnose geometry.
No rail moves automatically; the inferred top rail height is tested over a bounded
physical range and cross-view consistency, not fit to a withheld photograph.
"""
import json,numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.loads((R/'original-corridor-middle-rail-bay-train-cameras-private.json').read_text())};M=json.loads((R/'original-corridor-middle-rail-bay-train-top-traces-private.json').read_text());D=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text())for r in ('third','fourth')];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rails=[];dirs=[];stations=[]
for q in D:
 V=np.array(q['rail']);U=np.array(q['shore'])-V;U[:,2]=0.;U/=np.maximum(np.linalg.norm(U,axis=1,keepdims=True),.001);s=np.linspace(q['stationStart'],q['stationEnd'],len(V));g=np.arange(s[0],s[-1]+.001,.04);rails.append(np.stack([np.interp(g,s,V[:,i])for i in range(3)],-1));dirs.append(np.stack([np.interp(g,s,U[:,i])for i in range(3)],-1));stations.append(g)
R0=np.concatenate(rails);U0=np.concatenate(dirs);st=np.concatenate(stations);T=cKDTree(R0[:,:2]);samples=[];sheet=Image.new('RGB',(800,270*len(M)),'#222');draw=ImageDraw.Draw(sheet)
for j,(key,segs) in enumerate(M.items()):
 row=int(key);c=C[row];assert c['part']=='train';P=B@np.array(c['cameraLocalM']);A=np.array(c['cameraFrame']);pts=[];im=Image.open(R/f'original-corridor-middle-rail-bay-{row}-train-source-private.jpg').convert('RGB');d=ImageDraw.Draw(im)
 for line in segs:
  d.line([tuple(a)for a in line],fill='#35ff85',width=3)
  for a,b in zip(line[:-1],line[1:]):
   a,b=np.array(a),np.array(b);n=max(2,int(np.linalg.norm(b-a)/8));pts.extend(a+t*(b-a)for t in np.linspace(0,1,n,endpoint=False))
 pts=np.array(pts);r=np.c_[(pts-np.array(c['principal']))/c['focalPx'],np.ones(len(pts))]@A@B.T;r/=np.linalg.norm(r,axis=-1,keepdims=True);samples.append((row,P,r,pts));sheet.paste(im.resize((400,250)),(0,j*270+20));draw.text((3,j*270+3),f'training {row} rail top trace',fill='white')

def project(H):
 result=[]
 for row,P,r,pts in samples:
  valid=r[:,2]<-.08;rr=r[valid];pp=pts[valid];height=np.full(len(rr),np.median(R0[:,2])+H);t=(height-P[2])/rr[:,2];V=P+rr*t[:,None]
  for _ in range(4):
   _,idx=T.query(V[:,:2]);height=R0[idx,2]+H;t=(height-P[2])/rr[:,2];V=P+rr*t[:,None]
  _,idx=T.query(V[:,:2]);base=R0[idx]+U0[idx]*(.15*H)+np.array([0,0,H]);off=((V-base)*U0[idx]).sum(-1);ok=(t>2)&(t<22)&(abs(off)<4.)
  for v,s,o,xy in zip(V[ok],st[idx[ok]],off[ok],pp[ok]):result.append(dict(row=row,station=float(s),world=v.tolist(),offsetM=float(o),pixel=xy.tolist()))
 return result

def summarize(points):
 bins=np.arange(min(st),max(st)+1,1.);groups=[]
 for a,b in zip(bins[:-1],bins[1:]):
  q=[v for v in points if a<=v['station']<b];r={v['row']for v in q}
  if len(r)<2:continue
  meds=[np.median([v['offsetM']for v in q if v['row']==k])for k in r];med=float(np.median(meds));res=float(np.median(abs(np.asarray(meds)-med)));groups.append(dict(station=(a+b)/2,independentViews=len(r),medianOffsetM=med,crossViewMedianDeviationM=res))
 return groups
trials=[]
for h in (.90,.97,1.04,1.11,1.18):
 P=project(h);G=summarize(P);trials.append(dict(heightM=h,sourcePoints=len(P),crossSupportedBins=len(G),medianCrossViewDeviationM=float(np.median([q['crossViewMedianDeviationM']for q in G]))if G else None,medianOffsetM=float(np.median([q['medianOffsetM']for q in G]))if G else None))
print(trials,flush=True);P=project(.97);G=summarize(P);rec=dict(trials=trials,referenceHeightM=.97,rawTrainingProjectedPoints=P,crossSupportedStationBins=G,limits='Training source rail top trace on assumed physical top height over known deck. Diagnostic only: large disagreement or offsets require manual geometry and deck integration before selection; no current geometry is overwritten.')
(R/'original-corridor-middle-rail-bay-top-source-audit-private.json').write_text(json.dumps(rec,indent=2));sheet.save(R/'original-corridor-middle-rail-bay-top-source-traces-private.jpg',quality=94)
