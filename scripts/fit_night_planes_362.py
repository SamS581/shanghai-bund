"""Night map-edge plane fit using actual owner training depth maps, corrected
camera rays (same fitted angular correction; depth itself unchanged). Reserve
two depth maps before fitting; whole-photo holdouts remain excluded. Private
camera intrinsics/poses never published. Aggregate plane results only."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.spatial.transform import Rotation
from PIL import Image,ImageDraw
cv2.setNumThreads(1);out=Path('night-planes-362');out.mkdir(exist_ok=True);root=Path('private-night-stereo');E=Rotation.from_rotvec(json.load(open('night-structure-355/camera-correction-private.json'))['rotvec']).as_matrix();P=[];V=[];oldP=[]
for i in range(7):
 d=np.load(root/f'depth-{i}.npz');ok=d['valid']&(d['agree']>=2);W=d['world'][ok];C=d['C'];R=d['R'];W2=C+((W-C)@R.T)@E@R;oldP.append(W);P.append(W2);V.append(np.full(ok.sum(),i,'i2'))
P=np.concatenate(P);oldP=np.concatenate(oldP);V=np.concatenate(V);held=np.array([1,4]);train=~np.isin(V,held);X=P[:,[0,2]];b=json.load(open('bund-progress/data/bund-osm.json'))['east'];rows=[];accepted=[]
for q in b:
 name=q.get('name','');height=float(q['height']);ring=np.array(q['ring'],dtype=float)
 if not name or height<25 or len(ring)<3 or name in ('Shanghai Tower','Shanghai World Financial Center','Jin Mao Tower','Oriental Pearl Tower'):continue
 center=ring.mean(0)
 for j,(a,c) in enumerate(zip(ring,np.roll(ring,-1,axis=0))):
  u=c-a;L=np.linalg.norm(u)
  if L<12:continue
  u/=L;n=np.array([-u[1],u[0]]);mid=(a+c)/2
  if np.dot(n,mid-center)<0:n=-n
  if n[0]>-.1:continue
  rel=X-mid;along=rel@u;normal=rel@n;possible=(abs(along)<L/2+15)&(abs(normal)<45)&(P[:,1]>-4)&(P[:,1]<height+20);f=possible&train
  if f.sum()<80:continue
  hist,edge=np.histogram(normal[f],bins=np.arange(-45,50,5));peak=int(np.argmax(hist/(1+abs((edge[1:]+edge[:-1])/2)/70)));shift0=(edge[peak]+edge[peak+1])/2;core=f&(abs(normal-shift0)<8)
  if not core.any():continue
  shift=float(np.median(normal[core]));hit=possible&(abs(normal-shift)<8);ft=hit&train;ho=hit&~train
  if ft.sum()<80:continue
  v=np.unique(V[ft]);vh=np.unique(V[ho]);lo,hi=np.quantile(along[ft],[.04,.96]);yb,yt=np.quantile(P[ft,1],[.04,.96]);err=float(np.median(abs(normal[ft]-shift)));test=float(np.median(abs(normal[ho]-shift))) if ho.any() else None;prior=float(np.median(abs(normal[ho]))) if ho.any() else None
  good=abs(shift)<28 and len(v)>=3 and ho.sum()>=30 and len(vh)>=1 and hi-lo>10 and yt-yb>14 and err<5.5 and test is not None and test<6.5
  r={'name':name,'edgeIndex':j,'centerXZ':mid.tolist(),'normalXZ':n.tolist(),'tangentXZ':u.tolist(),'mapLengthM':float(L),'mapHeightM':height,'planeShiftM':shift,'trainDepthSamples':int(ft.sum()),'testDepthSamples':int(ho.sum()),'trainReferenceViews':len(v),'testReferenceViews':len(vh),'observedAlongRangeM':[float(lo),float(hi)],'observedHeightRangeM':[float(yb),float(yt)],'fitMedianM':err,'internalHeldReferenceMedianM':test,'priorMedianOnHeldReferenceM':prior,'accepted':bool(good)};rows.append(r)
  if good:accepted.append(r)
rows.sort(key=lambda x:x['trainDepthSamples'],reverse=True);accepted.sort(key=lambda x:x['trainDepthSamples'],reverse=True);report={'stereoPoints':len(P),'referenceMaps':7,'fitReferenceMaps':5,'heldReferenceOrdinals':held.tolist(),'testedPlanes':len(rows),'acceptedPlanes':len(accepted),'acceptedBuildings':len(set(r['name'] for r in accepted)),'medianRayPositionAdjustmentM':float(np.median(np.linalg.norm(P-oldP,axis=1))),'accepted':accepted,'limits':'Night owner TRAIN only; ray correction from train roof marks, original stereo depth unchanged. Internal reference depth tests not whole-photo validation. Map-oriented planes are hypotheses.'};(out/'report.json').write_text(json.dumps(report,indent=2));(out/'all-candidates.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(out/'private-corrected-points.npz',world=P,source=V,held=held);print({k:v for k,v in report.items() if k!='accepted'})
for r in accepted[:20]:print(r['name'],r['edgeIndex'],r['trainDepthSamples'],r['testDepthSamples'],round(r['planeShiftM'],2),round(r['internalHeldReferenceMedianM'],2),flush=True)
