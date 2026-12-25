"""Sample separately attributed CNBH-10m raster on new untagged actual OSM
footprints. Preserve actual tagged and validated stereo heights. Evaluate
whether the silhouette-tested inferred gap has a verified mapped footprint."""
import json,numpy as np,cv2,math
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387');d=p/'osm-extent-432';m=json.load(open(d/'buildings.json'));rows=m['buildings'];raw=np.loadtxt(p/'cnbh-433/height.xyz');la,lo=json.load(open('bund-repo/data/bund-osm.json'))['origin'];e=111320*math.cos(math.radians(la));n=111125;X=np.stack([(raw[:,0]-lo)*e,(la-raw[:,1])*n],-1);V=raw[:,2];valid=np.isfinite(V)&(V>0)&(V<255);X=X[valid];V=V[valid]
from scipy.spatial import cKDTree
tree=cKDTree(X);count=0
for b in rows:
 if b['heightSource']!='default low context estimate':continue
 r=np.asarray(b['ring']);mid=r.mean(0);rad=np.max(np.linalg.norm(r-mid,axis=1))+5;idx=tree.query_ball_point(mid,rad);inside=[i for i in idx if cv2.pointPolygonTest(np.float32(r),tuple(X[i]),False)>=0]
 if not inside:
  dis,i=tree.query(mid)
  if dis<8:inside=[i]
 if inside:
  h=float(np.median(V[inside]));b['height']=round(max(3,h),1);b['heightSource']=b['source']='CNBH-10m (2020) estimate';count+=1
# Specific inferred gap volume 11 now has a real mapped footprint. Re-evaluate
# its silhouette on actual shape rather than copying a guessed block.
g=next(x for x in json.load(open(p/'gap-volumes-425/report.json'))['accepted'] if x['id']==11);b=next(x for x in rows if x['id']=='952180429');r=np.asarray(b['ring']);metrics=[]
for s in json.load(open(p/'physical-sources-413-east/manifest.json'))['sources']:
 if s['mode']!='dusk':continue
 old=np.load(p/'physical-sources-413-east'/(s['key']+'-visibility.npz'))['objectId']>0;h,w=old.shape;A=np.asarray(Image.open(s['sourceFile']).convert('RGBA').resize((w,h),Image.Resampling.BOX))[...,3]>150;P=np.array([[x,y,z] for y in [-3.4,g['heightM']] for x,z in r]);cam=(P-np.asarray(s['cameraWorldM']))@np.asarray(s['rotationWorldToCamera']).T;K=np.asarray(s['intrinsicsNormalized'])
 if cam[:,2].min()<1:continue
 uv=(cam[:,:2]/cam[:,2,None]*K[:2]+K[2:])*[w,h];poly=cv2.convexHull(np.rint(uv).astype('i4'));M=np.zeros((h,w),'u1');cv2.fillConvexPoly(M,poly,1);add=M.astype(bool)&~old;N=int(add.sum())
 if N>=8:metrics.append({'key':s['key'],'addedPixels':N,'actualBuildingMaskFraction':float((A&add).sum()/N)})
f=[x['actualBuildingMaskFraction'] for x in metrics];accepted=len(f)>=3 and np.median(f)>=.78 and min(f)>=.56
if accepted:b['height']=round(g['heightM'],1);b['heightSource']=b['source']='measured stereo + multi-source silhouette estimate on OSM footprint'
counts={k:sum(a['heightSource']==k for a in rows) for k in sorted({a['heightSource'] for a in rows})};rep={'source':'CNBH-10m (2020), Wanben Wu CC BY4.0, Zenodo 7923866; official OSM API ODbL separate footprints','rasterCells':len(raw),'validCells':len(V),'rasterValidMaxM':float(V.max()),'newRasterHeightCount':count,'footprints':len(rows),'heightSourceCounts':counts,'mappedFootprintTrial':{'id':b['id'],'accepted':accepted,'estimatedHeightIfAcceptedM':g['heightM'],'sourceChecks':metrics},'limits':'ML raster low/mid-rise estimate, not survey; preserve independent measured tall-building estimates and mapped tag facts.'};out=p/'cnbh-433';(out/'report.json').write_text(json.dumps(rep,indent=2));(d/'buildings-433.json').write_text(json.dumps({'buildings':rows,'report':rep},indent=2));print(rep,flush=True)
