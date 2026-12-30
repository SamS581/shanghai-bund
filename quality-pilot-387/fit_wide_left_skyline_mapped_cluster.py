"""Batch source-only roof association using wider calibrated photo baseline.
Independent holdouts evaluated only after training ranking/ambiguity exclusion.
No generic massing, no arbitrary height raster, no native selection."""
import math,json,collections,numpy as np
from pathlib import Path
from osgeo import ogr
from scipy.spatial import cKDTree
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
O=(121.48613,31.2397);S=(111320*math.cos(math.radians(O[1])),111125)
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((P/'north-ground-source-candidate-corrected-private.json').open());region=ogr.CreateGeometryFromWkt(D['region_wkt']);V=np.array(D['vertices']);tree=cKDTree(V[:,:2])
old=json.load((P/'left-skyline-mapped-roof-fit-private.json').open());prior=next(q for q in old['candidates'] if q['selectedForNativeAudit'])
def project_map(g):
 d=json.loads(g.ExportToJson())
 def cv(v):return [(v[0]-O[0])*S[0],(v[1]-O[1])*S[1]] if isinstance(v[0],(int,float)) else [cv(x) for x in v]
 d['coordinates']=cv(d['coordinates']);return ogr.CreateGeometryFromJson(json.dumps(d))
def camera(q):
 return np.asarray(q['cameraLocalM'])@B.T,B@np.asarray(q['cameraFrame']).T,float(q['focalPx']),np.array(q['principal'])
def uv(pts,cam):
 o,m,f,pp=cam;v=(pts-o)@m;return pp+f*v[:,:2]/v[:,2:],v[:,2]
def views(role):
 out={}
 for kind,stem,bb in [('narrow','pudong','left-skyline'),('wide','low-context','wide-left-skyline')]:
  C=json.load((R/f'original-corridor-middle-{stem}-{role}-cameras-private.json').open());D=json.load((P/f'{bb}-boundaries-{role}-private.json').open());Q={q['row']:np.array([np.nan if x is None else x for x in q['boundary']])for q in D}
  for q in C:
   assert q['part']==role
   # Same whole-photo row never counted twice. Prefer actual wider crop.
   out[q['row']]=dict(row=q['row'],kind=kind,cam=camera(q),boundary=Q[q['row']])
 return sorted(out.values(),key=lambda q:q['row'])
train=views('train');assert len(train)==20
a=next(q for q in train if q['row']==83);anchor=a['cam'];A0=a['boundary']
tracks=json.load((R/'original-corridor-middle-pudong-tracks-private.json').open());W=np.array([q['world'] for q in tracks]);pp,d=uv(W,anchor)
sel=(d>0)&(pp[:,0]>=60)&(pp[:,0]<445)&(pp[:,1]>240)&(pp[:,1]<388)&(W[:,2]>10);T=W[sel]
pts=[]
for p in T:
 x=ogr.Geometry(ogr.wkbPoint);x.AddPoint_2D(float(p[0]),float(p[1]));pts.append(x)
def roof(pts,view):
 pix,d=uv(pts,view['cam']);f=view['cam'][2];scale=650/f
 if np.any(d<=0):return None
 a,b=pix[:,0].min(),pix[:,0].max()
 if (b-a)*scale<4.8 or a<6 or b>len(view['boundary'])-6:return None
 # vectorized upper roof silhouette in native crop coordinates
 xs=np.linspace(a+.10*(b-a),b-.10*(b-a),8);p0,p1=pix,np.roll(pix,-1,axis=0)
 valid=((p0[None,:,0]<=xs[:,None])&(xs[:,None]<p1[None,:,0]))|((p1[None,:,0]<=xs[:,None])&(xs[:,None]<p0[None,:,0]))
 den=p1[:,0]-p0[:,0]
 v=np.divide(xs[:,None]-p0[None,:,0],den[None,:],out=np.zeros_like(valid,dtype=float),where=valid)
 y=p0[None,:,1]+v*(p1-p0)[None,:,1];yy=np.min(np.where(valid,y,np.inf),axis=1)
 obs=view['boundary'][np.rint(xs).astype(int)]
 e=(yy-obs)*scale;e=e[np.isfinite(e)]
 if len(e)<6:return None
 ag=int((abs(e)<=3.5).sum());intr=int((e< -4).sum());supported=ag>=.60*len(e) and intr<=.15*len(e)
 return dict(row=view['row'],kind=view['kind'],valid=len(e),agreement=ag,skyIntrusion=intr,supported=bool(supported),medianAbsNormPx=float(np.median(abs(e))),medianSignedNormPx=float(np.median(e)),projectedXInterval=[float(a),float(b)],projectedRoofMedianY=float(np.median(yy)))
def summarize(xy,h,views):
 top=np.c_[xy,np.full(len(xy),h)];out=[]
 for v in views:
  rec=roof(top,v)
  if rec:out.append(rec)
 supported=[r for r in out if r['supported']];ag=sum(r['agreement'] for r in out);sk=sum(r['skyIntrusion'] for r in out);n=sum(r['valid'] for r in out)
 pp=[v['cam'][0] for v in views if any(v['row']==r['row'] for r in supported)]
 span=max((np.linalg.norm(a[:2]-b[:2]) for a in pp for b in pp),default=0.)
 return dict(views=out,supportedViews=len(supported),wideSupported=sum(r['kind']=='wide' for r in supported),narrowSupported=sum(r['kind']=='narrow'for r in supported),supportBaselineM=float(span),agreementFraction=ag/max(n,1),skyIntrusionFraction=sk/max(n,1),validSamples=n)
def centroid_roof_height(cx,cy,z0,view):
 cam=view['cam'];o,m,f,pp=cam;h=z0+70
 for _ in range(3):
  p,d=uv(np.array([[cx,cy,h]]),cam)
  x=int(np.rint(p[0,0]))
  if x<0 or x>=len(view['boundary']) or not np.isfinite(view['boundary'][x]):return None
  tar=(view['boundary'][x]-pp[1])/f;v0=(np.array([cx,cy,0])-o)@m
  den=m[2,1]-tar*m[2,2]
  if abs(den)<1e-6:return None
  h=(tar*v0[2]-v0[1])/den
 return float(h)
sources=[r for f in sorted(P.glob('overture-building-*-public-wkb.json')) for r in json.load(f.open())['features']]
stats=collections.Counter();candidates=[]
for r in sources:
 if r['id']==prior['id']:continue
 g=project_map(ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry'])))
 if g.GetGeometryName()!='POLYGON' or g.GetGeometryCount()!=1 or not g.IsValid() or g.GetArea()<250:continue
 if not region.Intersects(g) or g.Intersection(region).GetArea()<.98*g.GetArea():continue
 ctr=g.Centroid();cx,cy=ctr.GetX(),ctr.GetY()
 pix,z=uv(np.array([[cx,cy,80]]),anchor)
 if z[0]<=0 or pix[0,0]<60 or pix[0,0]>=445:continue
 ds=np.array([g.Distance(p) for p in pts]);near=ds<60
 if near.sum()<2 or not np.any(ds<25):continue
 stats['track_neighborhood_candidates']+=1
 ring=g.GetGeometryRef(0);xy=np.array([[ring.GetX(i),ring.GetY(i)] for i in range(ring.GetPointCount()-1)])
 d,j=tree.query(xy)
 if d.max()>45 or np.ptp(V[j,2])>5:stats['no_ground']+=1;continue
 base=float(V[j,2].min());ahi=centroid_roof_height(cx,cy,base,a)
 if ahi is None:stats['no_anchor_silhouette']+=1;continue
 # Nearby tracks support geographic area, not automatic building identity.
 # Anchor roof bounds avoid height proposals above known sky.
 lo=max(base+12,float(np.max(T[ds<25,2]))-30 if (ds<25).any() else base+12,ahi-45)
 hi=min(base+230,ahi+8)
 if lo>=hi:stats['height_interval_rejected']+=1;continue
 best=None
 def fit(h):
  q=summarize(xy,h,train);s=q['supportedViews']*3+q['agreementFraction']*2-q['skyIntrusionFraction']*20
  return s,q
 for h in np.arange(lo,hi+.01,3):
  s,q=fit(h)
  if best is None or s>best[0]:best=(s,float(h),q)
 if best is None:continue
 for h in np.arange(max(lo,best[1]-3),min(hi,best[1]+3)+.001,.5):
  s,q=fit(h)
  if s>best[0]:best=(s,float(h),q)
 score,top,q=best
 if not(q['supportedViews']>=9 and q['wideSupported']>=3 and q['narrowSupported']>=3 and q['supportBaselineM']>=90 and q['agreementFraction']>=.45 and q['skyIntrusionFraction']<=.05):
  stats['train_rejected']+=1;continue
 stats['train_qualified']+=1
 candidates.append(dict(id=r['id'],ring=xy.tolist(),baseZ=base,roofZ=top,heightM=top-base,footprintAreaM2=g.GetArea(),closeTrackCount=int((ds<25).sum()),nearTrackCount=int(near.sum()),train=q,trainScore=score,sources=r['sources']))
 print('train qualified',len(candidates),round(top-base,1),q['supportedViews'],round(q['supportBaselineM'],1),flush=True)
# Exclude ambiguous same projected silhouette assignments on training views only.
def same_silhouette(a,b):
 av={r['row']:r for r in a['train']['views'] if r['supported']};bv={r['row']:r for r in b['train']['views'] if r['supported']};com=set(av)&set(bv);n=0
 for row in com:
  x,y=av[row],bv[row];a0,a1=x['projectedXInterval'];b0,b1=y['projectedXInterval'];ov=max(0.,min(a1,b1)-max(a0,b0))/max(.001,min(a1-a0,b1-b0));f=next(v['cam'][2] for v in train if v['row']==row)
  if ov>.65 and abs(x['projectedRoofMedianY']-y['projectedRoofMedianY'])*650/f<4:n+=1
 return n>=4
p0=dict(prior,train=summarize(np.array(prior['ring']),prior['roofZ'],train))
selected=[]
for q in sorted(candidates,key=lambda r:(-r['train']['supportedViews'],-r['closeTrackCount'],-r['trainScore'])):
 if same_silhouette(q,p0) or any(same_silhouette(q,r) for r in selected):stats['ambiguous_projection_rejected']+=1;continue
 selected.append(q)
# Freeze fitted heights/association BEFORE withheld source boundaries are loaded.
hold=views('holdout');assert not {q['row'] for q in train}&{q['row'] for q in hold}
qualified=[]
for q in selected:
 s=summarize(np.array(q['ring']),q['roofZ'],hold);q['holdout']=s
 q['selectedForNativeAudit']=bool(s['supportedViews']>=5 and s['narrowSupported']>=3 and s['wideSupported']>=1 and s['agreementFraction']>=.45 and s['skyIntrusionFraction']<=.07)
 if q['selectedForNativeAudit']:qualified.append(q)
 print('held',round(q['heightM'],1),s['supportedViews'],s['wideSupported'],round(s['agreementFraction'],2),q['selectedForNativeAudit'],flush=True)
report=dict(uniqueTrainingViews=len(train),uniqueWholePhotoHoldoutViews=len(hold),gates=dict(stats),trainingUnambiguous=len(selected),heldQualified=len(qualified),qualifiedFootprintAreaM2=sum(q['footprintAreaM2'] for q in qualified),limits='Fixed actual map footprints, nearby triangulated training track neighborhood, wider source baseline and angular-normalized silhouette fit; no repeated frame count or held fit. Occluded roof views give no positive support. Source-qualified only; independent native physical/overlap and appearance tests mandatory.')
(P/'wide-left-skyline-mapped-cluster-private.json').write_text(json.dumps(dict(report=report,candidates=selected),separators=(',',':')));print(json.dumps(report,indent=2))
