"""Generate fifth and sixth regional ground geometry from qualified
training depth sections and bounded inferred missing spans. Exact previous
seams. Use measured shade axes if supplied to refine the provisional rail;
no claim surveyed geometry in unobserved gaps."""
import json,numpy as np,zipfile
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-remaining-ground-fits-private.json'));Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=np.array([q['cameraLocalM']for q in P])@B.T;cs=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C[:,:2],axis=0),axis=-1))]
raw=D['sections'];stations=np.array([q['station']for q in raw]);zsrc=np.array([q['centerZ']for q in raw]);slopeSrc=np.array([q['crossSlope']for q in raw]);widthSrc=np.array([np.clip(q.get('rightObservedM',7.0)+1.2,6.6,9.5)for q in raw]);prev=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));s0=prev['stationEnd'];sEnd=D['stationEnd'];cut=439.3
# Camera trajectory contains short sideways deviations from the underlying
# pavement. Smooth it just enough to avoid overlapping cross-sections;
# independently triangulated lantern axes still anchor the river edge.
denseS=np.linspace(0,cs[-1],int(np.ceil(cs[-1]/.10))+1);rawXY=np.stack([np.interp(denseS,cs,C[:,i])for i in range(2)],-1)
smoothXY=gaussian_filter1d(rawXY,3.5/(denseS[1]-denseS[0]),axis=0,mode='nearest');smoothD=np.gradient(smoothXY,denseS,axis=0)
def path(s):
 c=np.stack([np.interp(s,denseS,smoothXY[:,i])for i in range(2)],-1);dx=np.interp(s,denseS,smoothD[:,0]);dy=np.interp(s,denseS,smoothD[:,1]);l=np.hypot(dx,dy).clip(1e-6);u=np.stack([-dy/l,dx/l],-1);return c,u
p0,u0=path(np.array([s0]));oldRail=np.array(prev['rail'][-1]);startLat=float((oldRail[:2]-p0[0])@u0[0]);anchors=[(s0,startLat,'fourth exact seam')]
for q in D['railClusters']:
 if q['views']>=2 and q['lateralSpreadM']<1.6:anchors.append((q['station'],q['lateralM'],'sparse depth rail cluster'))
piersPath=R/'original-corridor-remaining-pier-selected-private.json';piers=json.load(open(piersPath))if piersPath.exists()else []
# Measured shade centers override less reliable coarse rail points in their
# immediate neighborhood; root/cap still inferred vertical mast relation.
for p in piers:
 q=p['shade'];st=q['station'];xy=np.array(q['world'])[:2];c,u=path(np.array([st]));lat=float((xy-c[0])@u[0])
 anchors=[a for a in anchors if a[2]=='fourth exact seam' or abs(a[0]-st)>2.0];anchors.append((st,lat,'measured shade axes'))
anchors.sort(key=lambda q:q[0]);xe=[];le=[]
for a,b,c in anchors:
 if xe and abs(xe[-1]-a)<.15:continue
 xe.append(float(a));le.append(float(np.clip(b,-11.,-1.9)))
if xe[-1]<sEnd:xe.append(sEnd);le.append(le[-1])
assert len(xe)>=2
reports=[]
for region,a,b in [('fifth',s0,cut),('sixth',cut,sEnd)]:
 ss=np.linspace(a,b,int(np.ceil((b-a)/.4))+1);c,u=path(ss);z=np.interp(ss,stations,zsrc);slope=np.interp(ss,stations,slopeSrc);right=np.interp(ss,stations,widthSrc);railSide=PchipInterpolator(xe,le)(ss);railSide=np.clip(railSide,-11.,-1.9);left=railSide-.28
 Y=np.linspace(0,1,31);S,M=np.meshgrid(ss,Y,indexing='ij');side=left[:,None]+M*(right-left)[:,None];XY=c[:,None]+side[...,None]*u[:,None];V=np.c_[XY.reshape(-1,2),(z[:,None]+side*slope[:,None]).reshape(-1)].reshape(len(ss),31,3);rail=np.c_[c+railSide[:,None]*u,z+railSide*slope]
 old=np.array(prev['vertices']).reshape(-1,31,3)[-1];blend=np.clip(1-(ss-a)/5.,0,1);V+=blend[:,None,None]*(old-V[0])[None];rail+=blend[:,None]*(np.array(prev['rail'])[-1]-rail[0]);shore=V[:,0];land=V[:,-1];seam=float(np.max(np.linalg.norm(V[0]-old,axis=1)));width=np.linalg.norm(land[:,:2]-shore[:,:2],axis=1);assert seam<1e-8 and width.min()>6.4
 faces=[[i*31+j,i*31+j+1,(i+1)*31+j+1,(i+1)*31+j]for i in range(len(ss)-1)for j in range(30)];uv=np.stack([(S-a)/(b-a),1-M],-1);metric=np.stack([S-a,M*width[:,None]],-1)
 vv=V.reshape(-1,3);ff=np.asarray(faces)[:,::-1];aa=vv[ff[:,1]]-vv[ff[:,0]];bb=vv[ff[:,2]]-vv[ff[:,0]];norm=np.cross(aa,bb);nz=norm[:,2]/np.linalg.norm(norm,axis=1).clip(1e-9);assert nz.min()>.75,(region,float(nz.min()),int((nz<0).sum()))
 q=[x for x in raw if a-.5<=x['station']<=b+.5];r=[x for x in anchors if a-.5<=x[0]<=b+.5];regP=[x for x in piers if a+.3<x['shade']['station']<b-.2]
 rec=dict(stationStart=a,stationEnd=b,physicalContextLengthM=b-a,geometrySections=sum(x['qualified']for x in q),inferredGroundSections=sum(not x['qualified']for x in q),railLateralMeasurements=sum(x[2]!='fourth exact seam'for x in r),shadeAnchors=len(regP),seamResidualM=seam,minimumDeckWidthM=float(width.min()),minimumFaceNormalZ=float(nz.min()),centerlineSmoothingM=3.5,faces=faces,uv=uv.reshape(-1,2).tolist(),metricUV=metric.reshape(-1,2).tolist(),vertices=V.reshape(-1,3).tolist(),rail=rail.tolist(),shore=shore.tolist(),landedge=land.tolist(),supportedAreaM2=0.,supportedFraction=0.,observedAtlasLengthM=b-a,sourceTrainingViewCount=0,limits='Qualified source ground sections and explicitly inferred spans; exactly connected geometry. Rail between source shade/depth clusters inferred. Texture bake, physical ray/visual quality validation pending.')
 (R/f'original-corridor-{region}-refined-deck-private.json').write_text(json.dumps(rec,separators=(',',':')));(R/f'original-corridor-{region}-pier-selected-private.json').write_text(json.dumps(regP,indent=2));reports.append({k:rec[k]for k in ('stationStart','stationEnd','physicalContextLengthM','geometrySections','inferredGroundSections','railLateralMeasurements','shadeAnchors','seamResidualM','minimumDeckWidthM','minimumFaceNormalZ')});prev=rec
(R/'original-corridor-remaining-geometric-prep-private.json').write_text(json.dumps(dict(regions=reports,railAnchors=anchors,limits='Unwalk-tested fifth/sixth geometry and approximate rail interpolation.'),indent=2));print(reports,flush=True)
