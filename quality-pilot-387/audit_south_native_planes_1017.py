"""Compare independent native stereo points to actual individual map shell
faces, including frozen hotel cap. Do not assign a height by nearest footprint
alone; report repeated plane support and possible bias for further review."""
import json,numpy as np
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent;d=p/'south-finance-981';o=p/'south-city-native-1014'
G=json.load(open(d/'context-ray-1000-private.json'))['geometry'];r=json.load(open(d/'hotel-cap-1011-public.json'));rows=[]
P=[];A=[]
for j,f in enumerate(sorted(o.glob('*-depth-private.npz'))):
 a=np.load(f);C=a['C'];R=a['R'];F=float(a['F']);D=a['depth'];H,W=D.shape;y,x=np.where(a['crossSupported']);ray=np.stack(((x+.5-W/2)/F,(y+.5-H/2)/F,np.ones_like(x)),axis=-1)@R;P.append(C+ray*D[y,x,None]);A.append(np.full(len(x),j))
P=np.concatenate(P);A=np.concatenate(A);faces=[]
for g in G:
 V=np.array(g['V']);center=V.mean(0)
 if g['name']==r['object']:V[np.isclose(V[:,1],r['oldTopM']),1]=r['capM']
 if 'spire' in g['name']:continue
 for j,f in enumerate(g['F']):
  if len(f)<3:continue
  v=V[f];N=np.cross(v[1]-v[0],v[2]-v[0]);norm=np.linalg.norm(N)
  if norm<1e-5:continue
  N/=norm
  if abs(N[1])>.1 or max(abs((v-v[0])@N))>.15:continue
  if (v.mean(0)-center)@N<0:N=-N
  T=np.cross([0,1,0],N);T/=np.linalg.norm(T);u=v@T;low=v[:,1].min();high=v[:,1].max()
  if u.max()-u.min()<8 or high-low<12:continue
  uP=P@T;delta=(P-v[0])@N;ok=(uP>u.min()+.5)&(uP<u.max()-.5)&(P[:,1]>max(15,low+1))&(P[:,1]<high-1)&(abs(delta)<18)
  faces.append({'object':g['name'],'faceIndex':j,'normalM':N.tolist(),'axisM':T.tolist(),'uRange':[float(u.min()),float(u.max())],'verticalRangeM':[float(low),float(high)],'candidateNear':ok,'delta':delta,'v':v})
# Assign only nearest of these planes and report per-anchor discrepancy; this
# is not whole-city or exact occlusion classification, so no auto geometry edits.
D=np.stack([np.where(q['candidateNear'],abs(q['delta']),np.inf) for q in faces]);best=D.argmin(0);near=D.min(0)
for j,q in enumerate(faces):
 ok=(best==j)&np.isfinite(near);n0=int(ok.sum());n1=int((ok&(near<6)).sum());n2=int((ok&(near<3)).sum());meds=[]
 for a in np.unique(A):
  w=ok&(A==a)
  if w.sum()>=20:meds.append({'anchorIndex':int(a),'samples':int(w.sum()),'medianPlaneOffsetM':float(np.median(q['delta'][w])),'madM':float(np.median(abs(q['delta'][w]-np.median(q['delta'][w]))))})
 if n0<20:continue
 rows.append({'object':q['object'],'faceIndex':q['faceIndex'],'candidatePointsWithin18m':n0,'within6m':n1,'within3m':n2,'perAnchor':meds,'planeNormalM':q['normalM'],'faceWidthM':q['uRange'][1]-q['uRange'][0],'heightRangeM':q['verticalRangeM']})
rows.sort(key=lambda q:-q['within6m'])
rep={'crossSupportedMeasuredPoints':int(len(P)),'testedVerticalFaces':len(faces),'candidateAssignedPoints':int(np.isfinite(near).sum()),'rows':rows,'limits':'Nearest actual exported plane within 18m and strict face interior, ambiguity at adjacent shells; per-anchor signed offset reported. Not exact identity, full mesh, or auto-fit.'}
(o/'plane-audit-1017-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
