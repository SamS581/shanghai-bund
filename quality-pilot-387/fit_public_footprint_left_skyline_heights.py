"""Source-only roof height proposal: fixed mapped footprint + multiple calibrated silhouettes.
No CNBH massing, no texture, no native selection. Heldout data only evaluate.
"""
import math,json,collections,numpy as np
from pathlib import Path
from osgeo import ogr
from scipy.spatial import cKDTree
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
O=(121.48613,31.2397);S=(111320*math.cos(math.radians(O[1])),111125)
B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((P/'north-ground-source-candidate-corrected-private.json').open());region=ogr.CreateGeometryFromWkt(D['region_wkt']);V=np.array(D['vertices']);tree=cKDTree(V[:,:2])
def project_map(g):
 d=json.loads(g.ExportToJson())
 def cv(v):return [(v[0]-O[0])*S[0],(v[1]-O[1])*S[1]] if isinstance(v[0],(int,float)) else [cv(x) for x in v]
 d['coordinates']=cv(d['coordinates']);return ogr.CreateGeometryFromJson(json.dumps(d))
def camera(q):
 return np.asarray(q['cameraLocalM'])@B.T,B@np.asarray(q['cameraFrame']).T,float(q['focalPx']),np.array(q['principal'])
def uv(pts,cam):
 o,m,f,pp=cam;v=(pts-o)@m;return pp+f*v[:,:2]/v[:,2:],v[:,2]
train_records=json.load((R/'original-corridor-middle-pudong-train-cameras-private.json').open())
hold_records=json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open())
def boundaries(role,records):
 b={q['row']:np.array([np.nan if x is None else x for x in q['boundary']]) for q in json.load((P/f'left-skyline-boundaries-{role}-private.json').open())}
 assert all(q['part']==role for q in records)
 return [(q['row'],camera(q),b[q['row']]) for q in records]
train=boundaries('train',train_records)
anchor=next(c for row,c,_ in train if row==83)
tracks=json.load((R/'original-corridor-middle-pudong-tracks-private.json').open());W=np.array([q['world'] for q in tracks]);pp,d=uv(W,anchor)
sel=(d>0)&(pp[:,0]>=60)&(pp[:,0]<445)&(pp[:,1]>240)&(pp[:,1]<388)&(W[:,2]>10);T=W[sel];Tpix=pp[sel]
pts=[]
for w in T:
 p=ogr.Geometry(ogr.wkbPoint);p.AddPoint_2D(float(w[0]),float(w[1]));pts.append(p)
def roof(top,cam,boundary):
 pix,d=uv(top,cam)
 if np.any(d<=0):return None
 a,b=pix[:,0].min(),pix[:,0].max()
 if b-a<5 or a<6 or b>len(boundary)-6:return None
 xs=np.linspace(a+.12*(b-a),b-.12*(b-a),8)
 ys=[]
 for x in xs:
  p0,p1=pix,np.roll(pix,-1,axis=0);mask=((p0[:,0]<=x)&(x<p1[:,0]))|((p1[:,0]<=x)&(x<p0[:,0]))
  yy=p0[mask,1]+(x-p0[mask,0])*(p1[mask,1]-p0[mask,1])/(p1[mask,0]-p0[mask,0])
  ys.append(float(yy.min()) if len(yy) else np.nan)
 obs=boundary[np.round(xs).astype(int)];res=np.array(ys)-obs;res=res[np.isfinite(res)]
 if len(res)<6:return None
 # Positive residual means roof is below first skyline surface (possibly occluded).
 return dict(valid=len(res),agreement=int((abs(res)<=3.5).sum()),skyIntrusion=int((res< -4).sum()),medianAbs=float(np.median(abs(res))),medianSigned=float(np.median(res)),widthPx=float(b-a))
def summarize(roof_vertices,height,views):
 p=np.c_[roof_vertices,np.full(len(roof_vertices),height)];out=[]
 for row,cam,b in views:
  rec=roof(p,cam,b)
  if rec:out.append(dict(row=row,**rec))
 supported=sum(r['agreement']>=.60*r['valid'] and r['skyIntrusion']<=.15*r['valid'] for r in out)
 ag=sum(r['agreement'] for r in out);vi=sum(r['skyIntrusion'] for r in out);n=sum(r['valid'] for r in out)
 return dict(views=out,supportedViews=supported,agreementFraction=ag/max(n,1),skyIntrusionFraction=vi/max(n,1),validSamples=n)
sources=[r for f in sorted(P.glob('overture-building-*-public-wkb.json')) for r in json.load(f.open())['features']]
candidates=[];stats=collections.Counter()
for r in sources:
 g=project_map(ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry'])))
 if g.GetGeometryName()!='POLYGON' or g.GetGeometryCount()!=1 or not g.IsValid() or g.GetArea()<200:continue
 if not region.Intersects(g) or g.Intersection(region).GetArea()<.98*g.GetArea():continue
 ds=np.array([g.Distance(p) for p in pts]);near=ds<20
 if near.sum()<2 or not np.any(ds<5):continue
 stats['track_near_footprints']+=1
 ring=g.GetGeometryRef(0);xy=np.array([[ring.GetX(i),ring.GetY(i)] for i in range(ring.GetPointCount()-1)])
 d,i=tree.query(xy)
 if d.max()>45 or np.ptp(V[i,2])>5:stats['no_ground']+=1;continue
 base=float(np.min(V[i,2]));trackz=T[near,2]
 # Anchor visibility/low skyline zone prior. Search only height range supported by source features.
 lo=max(base+12,float(np.max(trackz))-20);hi=min(base+230,float(np.max(trackz))+100)
 if lo>=hi:stats['invalid_height_range']+=1;continue
 pix,_=uv(np.c_[xy,np.full(len(xy),(lo+hi)/2)],anchor)
 if np.mean(pix[:,0])<60 or np.mean(pix[:,0])>=445:stats['anchor_outside']+=1;continue
 h0=None
 def fit(h):
  c=summarize(xy,h,train)
  # Fixed gate/score: maximize repeated source support, penalize forbidden sky occlusion.
  s=c['supportedViews']*3+c['agreementFraction']*2-c['skyIntrusionFraction']*10
  return s,c
 for h in np.arange(lo,hi+1,2):
  s,c=fit(h)
  if h0 is None or s>h0[0]:h0=(s,float(h),c)
 for h in np.arange(max(lo,h0[1]-2),min(hi,h0[1]+2)+.01,.5):
  s,c=fit(h)
  if s>h0[0]:h0=(s,float(h),c)
 _,top,fitres=h0
 if not(fitres['supportedViews']>=7 and fitres['agreementFraction']>=.55 and fitres['skyIntrusionFraction']<=.10):
  stats['train_rejected']+=1;continue
 stats['train_qualified']+=1
 candidates.append(dict(id=r['id'],ring=xy.tolist(),baseZ=base,roofZ=top,heightM=top-base,footprintAreaM2=g.GetArea(),trackCount=int(near.sum()),closeTrackCount=int((ds<5).sum()),trackHeightRangeM=[float(trackz.min()),float(trackz.max())],train=fitres,sources=r['sources']))
 print('training qualified',len(candidates),round(top-base,1),fitres['supportedViews'],round(fitres['agreementFraction'],2),flush=True)
# Do not load or use holdout boundary data until candidates and heights fixed.
hold=boundaries('holdout',hold_records);qualified=[]
for q in candidates:
 fitres=summarize(np.array(q['ring']),q['roofZ'],hold)
 q['holdout']=fitres;q['selectedForNativeAudit']=bool(fitres['supportedViews']>=3 and fitres['agreementFraction']>=.5 and fitres['skyIntrusionFraction']<=.10)
 if q['selectedForNativeAudit']:qualified.append(q)
 print('held',round(q['heightM'],1),fitres['supportedViews'],round(fitres['agreementFraction'],2),q['selectedForNativeAudit'],flush=True)
report=dict(sourceFootprints=len(sources),actualAnchorTrackCount=len(T),gates=dict(stats),heldQualified=len(qualified),sourceQualifiedFootprintAreaM2=sum(q['footprintAreaM2'] for q in qualified),limits='Mapped footprint with roof height fit to training source sky silhouettes, depth tracks and public approximate ground; true full roof shape, hidden sides and materials not measured. Frozen held silhouette only evaluated after train height fit. No native/actual selection.')
(P/'left-skyline-mapped-roof-fit-private.json').write_text(json.dumps(dict(report=report,candidates=candidates),separators=(',',':')));print(json.dumps(report,indent=2))
