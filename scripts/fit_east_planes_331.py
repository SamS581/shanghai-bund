"""Fit physically coherent vertical facade planes to actual independently
cross-supported long-baseline stereo; map footprints only supply candidate
orientations/bounds. Reserve entire reference depth maps from fit. This is
not whole-photo holdout validation; later actual image tests still required."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
out=Path('east-planes-331');out.mkdir(exist_ok=True);root=Path('east-lower-native-330');meta=json.load(open(root/'metrics.json'));P=[];V=[];S=[]
for i,r in enumerate(meta['referenceViews']):
 d=np.load(root/(r['id']+'-east.npz'));ok=d['valid'];P.append(d['world'][ok]);V.append(np.full(ok.sum(),i,'i2'));S.append(d['agree'][ok])
P=np.concatenate(P);V=np.concatenate(V);S=np.concatenate(S);m=len(meta['referenceViews']);held=np.array([2,6,10,13]);held=held[held<m];train=~np.isin(V,held);b=json.load(open('bund-progress/data/bund-osm.json'))['east'];rows=[];accepted=[];samples=[]
for q in b:
 name=q.get('name','');height=float(q['height']);ring=np.array(q['ring'],dtype=float)
 if not name or height<25 or len(ring)<3:continue
 center=ring.mean(0);X=P[:,[0,2]]
 for j,(a,c) in enumerate(zip(ring,np.roll(ring,-1,axis=0))):
  u=c-a;length=np.linalg.norm(u)
  if length<12:continue
  u/=length;n=np.array([-u[1],u[0]])
  mid=(a+c)/2
  if np.dot(n,mid-center)<0:n=-n
  # Visible side must face at least approximately west (the walk).
  if n[0]>-.15:continue
  rel=X-mid;along=rel@u;normal=rel@n
  possible=(np.abs(along)<length/2+18)&(np.abs(normal)<55)&(P[:,1]>-5)&(P[:,1]<height+30)
  f=possible&train
  if f.sum()<100:continue
  values=normal[f];hist,edge=np.histogram(values,bins=np.arange(-55,60,5));# penalize large shifts only mildly
  peak=int(np.argmax(hist/(1+np.abs((edge[1:]+edge[:-1])/2)/90)));shift0=(edge[peak]+edge[peak+1])/2;core=f&(np.abs(normal-shift0)<9)
  if not core.any():continue
  shift=float(np.median(normal[core]));hit=possible&(np.abs(normal-shift)<9);ft=hit&train;ho=hit&~train
  ids=np.flatnonzero(ft);idd=np.flatnonzero(ho)
  if len(ids)<100:continue
  v=np.unique(V[ft]);vh=np.unique(V[ho]);lo,hi=np.quantile(along[ft],[.05,.95]);yb,yt=np.quantile(P[ft,1],[.05,.95]);err=float(np.median(abs(normal[ft]-shift)));err0=float(np.median(abs(normal[ft])));test=float(np.median(abs(normal[ho]-shift))) if ho.any() else None
  # Also evaluate *same* independent reference sample set before shift.
  test0=float(np.median(abs(normal[ho]))) if ho.any() else None
  good=abs(shift)<42 and len(v)>=3 and len(idd)>=35 and len(vh)>=1 and hi-lo>12 and yt-yb>18 and err<5.5 and test is not None and test<7
  r={'name':name,'edgeIndex':j,'centerXZ':mid.tolist(),'normalXZ':n.tolist(),'tangentXZ':u.tolist(),'mapLengthM':float(length),'mapHeightM':height,'planeShiftM':shift,'trainDepthSamples':int(ft.sum()),'testDepthSamples':int(ho.sum()),'trainReferenceViews':len(v),'testReferenceViews':len(vh),'observedAlongRangeM':[float(lo),float(hi)],'observedHeightRangeM':[float(yb),float(yt)],'fitMedianM':err,'priorMedianOnFitM':err0,'internalHeldReferenceMedianM':test,'priorMedianOnHeldReferenceM':test0,'accepted':bool(good)}
  rows.append(r)
  if good:accepted.append(r)
rows.sort(key=lambda x:x['trainDepthSamples'],reverse=True);accepted.sort(key=lambda x:x['trainDepthSamples'],reverse=True)
report={'stereoPoints':len(P),'referenceMaps':m,'fitReferenceMaps':int(m-len(held)),'heldReferenceOrdinals':held.tolist(),'testedPlanes':len(rows),'acceptedPlanes':len(accepted),'acceptedBuildings':len(set(r['name'] for r in accepted)),'accepted':accepted,'limits':'Vertical map-edge orientations and fitted normal shifts, with actual cross-checked stereo. Internal reference-depth holdout only, not independent photo appearance. Overlapping candidate planes may represent wrong adjacent structures. Further projection/whole-photo validation needed.'};(out/'report.json').write_text(json.dumps(report,indent=2));(out/'all-candidates.json').write_text(json.dumps(rows,indent=2));print({k:v for k,v in report.items() if k!='accepted'},flush=True)
for r in accepted[:25]:print(r['name'],r['edgeIndex'],r['trainDepthSamples'],r['testDepthSamples'],r['planeShiftM'],r['internalHeldReferenceMedianM'],flush=True)
# Actual points and accepted fitted planes projected in map xz.
W,H=1100,710;img=Image.new('RGB',(W,H),'#152433');d=ImageDraw.Draw(img);xmin,xmax=250,2300;zmin,zmax=-900,1200
def xy(x,z):return (35+(x-xmin)/(xmax-xmin)*(W-70),35+(z-zmin)/(zmax-zmin)*(H-70))
for q in b:
 ring=np.array(q['ring']);d.polygon([xy(x,z) for x,z in ring],outline='#40586b')
for x,y,z in P[::max(1,len(P)//180000)]:
 if xmin<x<xmax and zmin<z<zmax:d.point(xy(x,z),fill=(int(65+min(140,max(0,y)/2)),185,135))
for r in accepted:
 a=np.array(r['centerXZ'])+np.array(r['normalXZ'])*r['planeShiftM'];u=np.array(r['tangentXZ']);l,h=r['observedAlongRangeM'];p1=a+u*l;p2=a+u*h;d.line([xy(*p1),xy(*p2)],fill='#ffdd55',width=3);x,z=xy(*a);d.text((x+3,z+1),r['name'][:22],fill='white')
d.text((7,8),'Actual long-baseline depth points / accepted training-fit map-oriented facade planes',fill='white');img.save(out/'map-plane-fit.jpg',quality=92)
