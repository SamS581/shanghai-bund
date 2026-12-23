"""Validate official Mapillary cluster poses using image observations.
Provider binaries stay in a local cache; report only aggregate diagnostics.
Camera coordinate convention: ENU world, spherical camera x right/y down/z front.
"""
import argparse,json,math,zlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('report',type=Path);p.add_argument('--extra',type=Path);a=p.parse_args()
cv2.setNumThreads(2)
rows=json.loads((a.cache/'catalog.json').read_text());groups=defaultdict(list)
for r in rows:groups[r['sequence']].append(r)
def ecef(lon,lat,h=0):
    lon,lat=np.radians([lon,lat]);a=6378137.;e2=6.69437999014e-3;N=a/np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-e2)+h)*np.sin(lat)])
def enu(lon,lat):
    lon,lat=np.radians([lon,lat]);s,c=np.sin(lon),np.cos(lon);t,u=np.sin(lat),np.cos(lat)
    return np.array([[-s,c,0],[-t*c,-t*s,u],[u*c,u*s,t]])
O=ecef(121.48613,31.2397);E=enu(121.48613,31.2397)
def map_origin(lon,lat,h=0):
    return E@(ecef(lon,lat,h)-O)
poses={};stats={};available={}
for seq,rr in groups.items():
    path=a.cache/(seq+'.cluster')
    if not path.exists():continue
    raw=json.loads(zlib.decompress(path.read_bytes()))
    if len(raw)!=1:raise ValueError('Unexpected multiple cluster components')
    cl=raw[0];ref=cl['reference_lla'];off=map_origin(ref['longitude'],ref['latitude'],ref['altitude']);frame=E@enu(ref['longitude'],ref['latitude']).T;sh=list(cl['shots'].values());deviations=[];heights=[]
    for r in rr:
        shot=min(sh,key=lambda q:abs(q['capture_time']-r['captured_at']/1000))
        if abs(shot['capture_time']-r['captured_at']/1000)>.11:continue
        R=Rotation.from_rotvec(shot['rotation']).as_matrix();C=frame@(-R.T@np.array(shot['translation']))+off
        lon,lat=r['computed_geometry']['coordinates'];D=map_origin(lon,lat)
        deviations.append(float(np.linalg.norm((C-D)[:2])));heights.append(float(C[2]))
        id=str(r['id']);poses[id]=(C,frame@R.T)
        for root in (a.cache,a.extra):
            if root and (root/(id+'.jpg')).exists():available[id]=root/(id+'.jpg');break
    stats[seq]={'clusterShots':len(sh),'sparsePoints':len(cl['points']),'matchedCatalogCameras':len(deviations),
        'computedGpsHorizontalDeviationM':float(np.median(deviations)),'cameraLocalZRangeM':[min(heights),max(heights)]}
def rays(uv,w,h):
    az=(uv[:,0]/w-.5)*2*np.pi;el=(uv[:,1]/h-.5)*np.pi
    return np.stack([np.cos(el)*np.sin(az),np.sin(el),np.cos(el)*np.cos(az)],axis=-1)
def tri(ids,uv):
    C=np.array([poses[i][0] for i in ids]);R=np.array([poses[i][1] for i in ids]);r=np.stack([rays(uv[:,i],2048,1024)@R[i].T for i in range(len(ids))],axis=1)
    M=np.eye(3)-r[...,None]*r[...,None,:];A=M.sum(1);b=np.einsum('tijk,ik->tj',M,C)
    valid=np.linalg.cond(A)<1e7
    X=np.full((len(uv),3),np.nan);X[valid]=np.linalg.solve(A[valid],b[valid,...,None])[...,0]
    d=X[:,None]-C;depth=(d*r).sum(-1);d/=np.linalg.norm(d,axis=-1,keepdims=True)
    e=np.arccos(np.clip((d*r).sum(-1),-1,1))*2048/(2*np.pi)
    return e.max(1),depth.min(1)
# Previous independently identified architecture features, no fitting here.
tracks=json.loads(Path('data/reconstruction/mapillary-2026-sparse.json').read_text())['threeViewTracks'];ids=[o['capture'] for o in tracks[0]['observations']]
uv=np.array([[o['pixel'] for o in t['observations']] for t in tracks])
err,dep=tri(ids,uv)
old={'count':len(tracks),'medianWorstAngularErrorPxAt2048':float(np.nanmedian(err)),'p90WorstAngularErrorPxAt2048':float(np.nanquantile(err,.9)),'positiveDepthFraction':float(np.mean(dep>0))}
# Independent feature detection for sequence overlaps. Choose static architecture/foreground
# using a broad elevation band, with robust descriptor ratio and positive depth tests.
sift=cv2.SIFT_create(nfeatures=6500,contrastThreshold=.009)
def feat(id):
    im=cv2.imread(str(available[id]),cv2.IMREAD_REDUCED_COLOR_2);im=cv2.resize(im,(2048,1024),interpolation=cv2.INTER_AREA)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);mask=np.zeros(gray.shape,np.uint8);mask[280:590]=255
    k,d=sift.detectAndCompute(gray,mask);return np.array([v.pt for v in k]),d
bf=cv2.BFMatcher()
def compare(i,j):
    uv1,a1=feat(i);uv2,a2=feat(j);m={v.queryIdx:v.trainIdx for v,n in bf.knnMatch(a1,a2,k=2) if v.distance<.72*n.distance};n={v.queryIdx:v.trainIdx for v,b in bf.knnMatch(a2,a1,k=2) if v.distance<.72*b.distance}
    pairs=[(k,v) for k,v in m.items() if n.get(v)==k]
    co=np.stack([uv1[[k for k,v in pairs]],uv2[[v for k,v in pairs]]],axis=1)
    e,d=tri([i,j],co);valid=np.isfinite(e)&(d>2)&(d<3000);ok=valid&(e<1.5)
    return {'ids':[i,j],'baselineM':float(np.linalg.norm(poses[i][0]-poses[j][0])),'reciprocalMatches':len(pairs),'positiveDepthMatches':int(valid.sum()),'under1p5Px':int(ok.sum()),'medianWorstAngularErrorPxAt2048Positive':float(np.median(e[valid])) if valid.any() else None,'medianAcceptedErrorPxAt2048':float(np.median(e[ok])) if ok.any() else None}
pairs=[];gs=[(s,rr) for s,rr in groups.items() if s in stats]
for (s,rr),(s2,rr2) in zip(gs,gs[1:]):
    first=[str(r['id']) for r in rr[-3:] if str(r['id']) in available];second=[str(r['id']) for r in rr2[:3] if str(r['id']) in available]
    if first and second:pairs.append({'from':s,'to':s2,**compare(first[-1],second[0])})
out={'source':'Mapillary official computed camera poses and local SfM clusters; raw provider resources not redistributed.',
     'limits':'WGS84 ECEF to common ENU conversion. Cluster height datum is arbitrary. Correspondences compare angular agreement rather than independently surveyed absolute positions. Descriptor matches can include moving objects; accepted threshold is explicitly reported.',
     'clusterSummary':stats,'previousArchitectureTracks':old,'boundaryComparisons':pairs}
a.report.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
