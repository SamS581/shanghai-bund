"""Bounded night-specific facade cells from corrected TRAIN depth. Reserve
internal held depth maps, reject duplicate planes, use >=2 distinct fitting
reference maps per occupied cell. No invented full building boxes."""
import json,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(1);root=Path('night-planes-362');r=json.load(open(root/'report.json'));D=np.load(root/'private-corrected-points.npz');valid=~np.isin(D['source'],D['held']);P=D['world'][valid];V=D['source'][valid];XZ=P[:,[0,2]];out=Path('night-plane-mesh-363');out.mkdir(exist_ok=True);sel=[]
for q in r['accepted']:
 if abs(q['planeShiftM'])>25:continue
 exist=[s for s in sel if s['name']==q['name']]
 if len(exist)>=2:continue
 n=np.array(q['normalXZ']);c=np.array(q['centerXZ'])+n*q['planeShiftM']
 if any(abs(np.dot(n,s['normalXZ']))>.94 and np.linalg.norm(c-(np.array(s['centerXZ'])+np.array(s['normalXZ'])*s['planeShiftM']))<24 for s in exist):continue
 sel.append(q)
allP=[];allF=[];group=[];rows=[];step=3.
for q in sel:
 n=np.array(q['normalXZ']);u=np.array(q['tangentXZ']);c=np.array(q['centerXZ'])+n*q['planeShiftM'];rel=XZ-c;along=rel@u;perp=rel@n
 lo,hi=q['observedAlongRangeM'];yb,yt=q['observedHeightRangeM'];lo=max(lo-3,-q['mapLengthM']/2-5);hi=min(hi+3,q['mapLengthM']/2+5);yb=max(-3,yb-3);yt=min(q['mapHeightM']+8,yt+3)
 ix=np.floor((along-lo)/step).astype(int);iz=np.floor((P[:,1]-yb)/step).astype(int);W=int(np.ceil((hi-lo)/step));H=int(np.ceil((yt-yb)/step));ok=(abs(perp)<8)&(ix>=0)&(ix<W)&(iz>=0)&(iz<H);count=np.zeros((H,W),'u1')
 for j in np.unique(V[ok]):
  v=ok&(V==j);cells=np.zeros((H,W),'u1');cells[iz[v],ix[v]]=1;count+=cells
 obs=count>=2;closed=cv2.morphologyEx(obs.astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT)>0;closed=(obs|closed)&(cv2.dilate(obs.astype('u1'),np.ones((3,3),np.uint8))>0);num,l,stats,_=cv2.connectedComponentsWithStats(closed.astype('u1'),8);use=(l>0)&(stats[l,cv2.CC_STAT_AREA]>=5)
 if use.sum()<10:continue
 plane=len(rows);ids={}
 def vert(k,j):
  if (k,j) in ids:return ids[k,j]
  pos=c+u*(lo+k*step);idx=len(allP);allP.append([pos[0],yb+j*step,pos[1]]);group.append(plane);ids[k,j]=idx;return idx
 for j,k in zip(*np.where(use)):
  a,b,cc,d=vert(k,j),vert(k+1,j),vert(k,j+1),vert(k+1,j+1);allF.extend([[a,b,cc],[b,d,cc]])
 rows.append({'building':q['name'],'edge':q['edgeIndex'],'axisXZ':c.tolist(),'heightBounds':[yb,yt],'alongBounds':[lo,hi],'observedCells':int((use&obs).sum()),'boundedFilledCells':int((use&~obs).sum()),'areaM2':float(use.sum()*step**2),'cellSizeM':step,'trainSamples':int(ok.sum()),'heldReferenceMedianM':q['internalHeldReferenceMedianM']})
np.savez_compressed(out/'geometry.npz',vertices=np.asarray(allP,'f4'),triangles=np.asarray(allF,'u4'),group=np.asarray(group,'i2'),rgb=np.zeros((len(allP),3),'f4')+.15)
report={'planes':len(rows),'buildings':len(set(q['building'] for q in rows)),'vertices':len(allP),'triangles':len(allF),'observedAreaM2':sum(q['observedCells']*step**2 for q in rows),'boundedFillAreaM2':sum(q['boundedFilledCells']*step**2 for q in rows),'rows':rows,'limits':'Night geometry supported by >=2 distinct fitting maps per cell; bounded nearby holes only. Actual photo checks still required.'};(out/'report.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='rows'})
