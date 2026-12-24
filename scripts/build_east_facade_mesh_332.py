"""Observed coherent vertical façade patches from CP331 planes.
Use only the 10 fitting reference maps to form geometry. No invented
full-height rectangles: retain occupied 4m cells plus small bounded holes.
Reserve actual held reference depth maps, and whole-photo validation later."""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(1);root=Path('east-lower-native-330');meta=json.load(open(root/'metrics.json'));r=json.load(open('east-planes-331/report.json'));held=set(r['heldReferenceOrdinals']);out=Path('east-facade-mesh-332');out.mkdir(exist_ok=True);P=[];V=[]
for i,q in enumerate(meta['referenceViews']):
 if i in held:continue
 d=np.load(root/(q['id']+'-east.npz'));ok=d['valid'];P.append(d['world'][ok]);V.append(np.full(ok.sum(),i,'i2'))
P=np.concatenate(P);V=np.concatenate(V);XZ=P[:,[0,2]];sel=[]
for q in r['accepted']:
 if q['name'] in ['Shanghai Tower','Shanghai World Financial Center','Jin Mao Tower'] or abs(q['planeShiftM'])>25:continue
 existing=[s for s in sel if s['name']==q['name']]
 if len(existing)>=2:continue
 n=np.array(q['normalXZ']);c=np.array(q['centerXZ'])+n*q['planeShiftM']
 # Reject almost parallel duplicate hypothesis on same building.
 if any(abs(np.dot(n,s['normalXZ']))>.94 and np.linalg.norm(c-(np.array(s['centerXZ'])+np.array(s['normalXZ'])*s['planeShiftM']))<22 for s in existing):continue
 sel.append(q)
allP=[];allF=[];group=[];rows=[];step=4.
for q in sel:
 n=np.array(q['normalXZ']);u=np.array(q['tangentXZ']);c=np.array(q['centerXZ'])+n*q['planeShiftM'];rel=XZ-c;along=rel@u;perp=rel@n
 lo,hi=q['observedAlongRangeM'];yb,yt=q['observedHeightRangeM'];lo=max(lo-4,-q['mapLengthM']/2-6);hi=min(hi+4,q['mapLengthM']/2+6);yb=max(-3,yb-4);yt=min(q['mapHeightM']+12,yt+4)
 ix=np.floor((along-lo)/step).astype(int);iz=np.floor((P[:,1]-yb)/step).astype(int);W=int(np.ceil((hi-lo)/step));H=int(np.ceil((yt-yb)/step))
 ok=(abs(perp)<9)&(ix>=0)&(ix<W)&(iz>=0)&(iz<H)
 # Distinct fitting reference support per world-plane cell.
 count=np.zeros((H,W),'u1')
 for j in np.unique(V[ok]):
  v=ok&(V==j);cells=np.zeros((H,W),'u1');cells[iz[v],ix[v]]=1;count+=cells
 observed=count>=2;closed=cv2.morphologyEx(observed.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)>0
 # Bounded gap fill only where close to actually supported cells.
 near=cv2.dilate(observed.astype('u1'),np.ones((3,3),np.uint8))>0;closed=(observed|closed)&near
 num,l,stats,_=cv2.connectedComponentsWithStats(closed.astype('u1'),8);use=(l>0)&(stats[l,cv2.CC_STAT_AREA]>=4)
 if use.sum()<10:continue
 # Tesselate each plane cell as one 4m square (same vertices/indices).
 planeId=len(rows);ids={}
 def vert(k,j):
  if (k,j) in ids:return ids[k,j]
  pos=c+u*(lo+k*step);idx=len(allP);allP.append([pos[0],yb+j*step,pos[1]]);group.append(planeId);ids[k,j]=idx;return idx
 for j,k in zip(*np.where(use)):
  a,b,cc,d=vert(k,j),vert(k+1,j),vert(k,j+1),vert(k+1,j+1);allF.extend([[a,b,cc],[b,d,cc]])
 rows.append({'building':q['name'],'edge':q['edgeIndex'],'axisXZ':c.tolist(),'normalXZ':n.tolist(),'tangentXZ':u.tolist(),'heightBounds':[yb,yt],'alongBounds':[lo,hi],'observedCells':int((use&observed).sum()),'boundedFilledCells':int((use&~observed).sum()),'areaM2':float(use.sum()*step**2),'cellSizeM':step,'trainSamples':int(ok.sum()),'heldReferenceMedianM':q['internalHeldReferenceMedianM']})
np.savez_compressed(out/'geometry.npz',vertices=np.asarray(allP,'f4'),triangles=np.asarray(allF,'u4'),group=np.asarray(group,'i2'))
report={'planes':len(rows),'buildings':len(set(q['building'] for q in rows)),'vertices':len(allP),'triangles':len(allF),'observedAreaM2':sum(q['observedCells']*step**2 for q in rows),'boundedFillAreaM2':sum(q['boundedFilledCells']*step**2 for q in rows),'rows':rows,'limits':'Actual cell support from >=2 distinct fitting reference depth maps, plane fitted from training cross-supported stereo with map orientation. Small bounded missing cells inferred; no unobserved full building boxes. Independent whole-photo comparison required.'};(out/'report.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'},flush=True)
