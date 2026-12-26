"""Turn expanded cross-supported stereo into auditable physical candidate
anchors and mapped wall observations, not an opaque point-cloud surface.
Only training source data; no appearance holdouts used. Vegetation
requires distinct reference camera votes and conservative corridor filter."""
import numpy as np,json,xml.etree.ElementTree as ET
from pathlib import Path
from scipy.spatial import cKDTree
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-full-static-fusion-1594';D.mkdir(exist_ok=True);S=np.load(P/'west-full-static-stereo-1586/west-stereo-1586-private.npz');X=S['xyz'];C=S['rgb'];L=S['label'];R=S['reference'];G=np.load(P/'west-full-ground-direct-1570/direct-ground-profile-private.npz');path=G['cameraPath'];ST=G['station'];YY=G['smoothedY'];X2=X[:,[0,2]];T=cKDTree(path);dist,ii=T.query(X2);st=G['cameraStation'][ii];ground=np.interp(st,ST,YY);h=X[:,1]-ground
# Label 8 vegetation in Cityscapes. Reject points on the central
# pedestrian strip at walking height, unless canopy above 4.5m.
ok=(L==8)&(h>.18)&(h<18)&(dist<38)&((dist>3.0)|(h>4.5));x=X[ok];c=C[ok];r=R[ok]
def fuse(x,c,r,pitch,mincams):
 v=np.floor(x/pitch).astype(np.int32);uv,inv=np.unique(v,return_inverse=True,axis=0);cnt=np.bincount(inv);pairs=np.unique(np.stack([inv,r],1),axis=0);cams=np.bincount(pairs[:,0],minlength=len(uv));sel=cams>=mincams
 cent=np.stack([np.bincount(inv,weights=x[:,i],minlength=len(uv))/cnt for i in range(3)],1)[sel];col=np.stack([np.bincount(inv,weights=c[:,i],minlength=len(uv))/cnt for i in range(3)],1)[sel];return cent,col,cams[sel],cnt[sel]
V,RGB,cam,ct=fuse(x,c,r,.4,2);np.savez_compressed(D/'vegetation-anchors-private.npz',xyz=V.astype('f4'),rgb=RGB.astype('f4'),distinctReferenceCameras=cam,rawPointCount=ct)
# A true explicit leaf mesh (sampled anchor centers, authored local
# foliage geometry). Do not invent trunk, branch, or coverage in holes.
rng=np.random.default_rng(1594);verts=[];faces=[];cols=[]
for p,col,n in zip(V,RGB,cam):
 for k in range(min(10,5+int(n))):
  center=p+rng.uniform(-.16,.16,3);t=rng.uniform(0,2*np.pi);v=np.array([np.cos(t),rng.uniform(-.45,.45),np.sin(t)]);v/=np.linalg.norm(v);u=np.cross(v,[0.,1.,0.]);u/=np.linalg.norm(u);rad=rng.uniform(.035,.095);w=rng.uniform(.021,.055);i=len(verts);bend=rng.uniform(.008,.022)
  verts.extend([center-v*rad,center+u*w,center+v*rad,center-u*w,center+[0.,bend,0.]])
  faces.extend([[i,i+1,i+4],[i+1,i+2,i+4],[i+2,i+3,i+4],[i+3,i,i+4]])
  # Keep measured dusk color as guide, not absolute albedo.
  color=np.clip(col*rng.uniform(.88,1.12),0,1);cols.extend([color]*4)
if verts:
 np.savez_compressed(D/'vegetation-leaf-candidate-private.npz',vertices=np.asarray(verts,'f4'),triangles=np.asarray(faces,'i4'),rgb=np.asarray(cols,'f4'))
# Map-near facade evidence (no arbitrary extrapolation from uncertain
# roof samples). For each straight mapped wall, signed lateral offsets of
# points in an interior edge segment; record median only where support
# from >=4 distinct reference cameras with enough points.
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];root=ET.parse(P/'map/journey-corridor.osm').getroot();nodes={q.get('id'):((float(q.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(q.get('lat')))*o['metersPerDegLat'])for q in root.findall('node')};ok=(L==2)&(h>1)&(h<85)&(dist<125);B=X[ok];BR=R[ok];Q=B[:,[0,2]];records=[]
for way in root.findall('way'):
 tags={q.get('k'):q.get('v')for q in way.findall('tag')}
 if tags.get('building') is None:continue
 try:W=np.array([nodes[q.get('ref')]for q in way.findall('nd')])
 except KeyError:continue
 if len(W)<4 or not np.allclose(W[0],W[-1]):continue
 if T.query(W[:-1])[0].min()>125:continue
 for j,(a,b) in enumerate(zip(W[:-1],W[1:])):
  e=b-a;le=np.linalg.norm(e)
  if le<5:continue
  u=e/le;n=np.array([-u[1],u[0]]);l=(Q-a)@u;d=(Q-a)@n
  q=(l>1.5)&(l<le-1.5)&(abs(d)<4.5);n0=int(q.sum())
  if n0<60 or len(np.unique(BR[q]))<4:continue
  dd=d[q];md=float(np.median(dd));mad=float(np.median(abs(dd-md)));s0=q&(abs(d-md)<max(.8,min(2.5,2.5*mad)));camn=len(np.unique(BR[s0]))
  if s0.sum()<40 or camn<4:continue
  records.append({'osmWay':way.get('id'),'name':tags.get('name:en',tags.get('name','')),'edge':j,'wallLengthM':float(le),'rawNearPoints':n0,'robustPoints':int(s0.sum()),'referenceCameras':camn,'signedMappedPlaneOffsetMedianM':md,'offsetMedianAbsDeviationM':mad,'observedY10_90':np.percentile(B[s0,1],[10,90]).tolist(),'limits':'Candidate point support only; not roof/height or verified offset.'})
rep={'inputCrossSupportedSamples':len(X),'vegetationEligibleSamples':len(x),'distinctReferenceVegetationVoxels':len(V),'vegetationNearCorridorVoxels':int((cKDTree(path).query(V[:,[0,2]])[0]<12).sum())if len(V)else 0,'candidatePhysicalLeafTriangles':len(faces),'mapWallObservations':records,'limits':'Cross-validated training stereo is uncertain. Candidate leaves are authored around corroborated centers, not leaf scans. Wall point summaries require independent camera/visual tests; no modifications selected.'};(D/'west-static-fusion-1594-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
