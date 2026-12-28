"""Fit source roof-line heights to public footprint hypotheses.
Training photos only; reserve-only reprojection comparison after fitting.
Candidate geometries must still pass actual matched render and duplicate tests."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};groups=json.load(open(R/'northern-missing-skyline-map-association-private.json'));T=json.load(open(R/'northern-missing-skyline-tracks-private.json'))['tracks'];X=np.array([q['world']for q in T]);S={};images={}
for i,q in cs.items():
 im=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB')).astype(float);images[i]=im.astype(np.uint8)
 # Dusk sky is warmer and brighter than the actual distant roof silhouettes.
 # Require a 5-pixel contiguous dark/desaturated region; smooth by 3 columns.
 mask=(im[:310,:,0]<200)&((im[:310,:,0]-im[:310,:,2])<36)
 v=np.full(im.shape[1],310.)
 for x in range(len(v)):
  for y in range(30,305):
   if mask[y:y+5,x].sum()>=4:v[x]=y;break
 S[i]=median_filter(v,size=3)
def project(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]
def roof(P,h,off):
 return np.c_[P[:,0]+off[0],np.full(len(P),h),-(P[:,1]+off[1])]
out=[]
for g in groups:
 p0=g['heightRangeM'][1];n=g['trackCount'];d=g['medianEdgeDistanceM'];tag=g['tags'];id=g['publicOSMWay']
 if p0<70 or n<2 or d>15:continue
 if 'building:levels'in tag:
  try:
   levels=float(tag['building:levels'])
   if p0>levels*6.5+12:continue
  except ValueError:pass
 P=np.array(g['mappedBase']);marks={}
 # A measured roof-like track must project within 20px of the detected sky
 # boundary; select core columns of the footprint where the silhouette agrees.
 for i,q in cs.items():
  uv=project(i,roof(P,p0,[0,0]));lo,hi=uv[:,0].min(),uv[:,0].max();y0=uv[:,1].min();u=project(i,X[g['trackIndices']]);track=np.array([v for v in u if 0<=v[0]<1500 and abs(v[1]-S[i][int(v[0])])<16])
  if len(track)==0:continue
  left=max(0,int(lo+0.20*(hi-lo)));right=min(1499,int(hi-0.20*(hi-lo)))
  if right-left<4:continue
  yy=S[i][left:right+1];x=np.arange(left,right+1)
  valid=(abs(yy-y0)<28)&(abs(yy-np.min(track[:,1]))<22)
  if valid.sum()<max(4,.45*len(valid)):continue
  marks[i]={'xMedian':float(np.median(x[valid])),'roofTopPx':float(np.median(yy[valid])),'roofSupportCols':int(valid.sum())}
 train=[i for i in marks if cs[i]['part']=='training'];reserve=[i for i in marks if cs[i]['part']=='reserve']
 if len(train)<3 or len(reserve)<2:continue
 def residual(params,rows):
  h,dx,dy=params;vals=[]
  for i in rows:
   uv=project(i,roof(P,h,[dx,dy]));lo,hi=uv[:,0].min(),uv[:,0].max();pred=np.median(uv[:,1]);m=marks[i];vals.append(pred-m['roofTopPx']);vals.append(max(lo-m['xMedian'],m['xMedian']-hi,0))
  return np.array(vals)
 opt=least_squares(lambda p:np.r_[residual(p,train),(p[0]-p0)/14,p[1]/4,p[2]/4],x0=[p0,0,0],bounds=([max(35,p0-15),-10,-10],[p0+45,10,10]),loss='soft_l1',f_scale=2)
 before=np.abs(residual([p0,0,0],reserve))[::2];after=np.abs(residual(opt.x,reserve))[::2]
 candidate=dict(publicOSMWay=id,tags=tag,height=float(opt.x[0]),mapOffsetM=opt.x[1:].tolist(),mappedBase=P.tolist(),initialHeight=p0,trainingMedianPx=float(np.median(abs(residual(opt.x,train)[::2]))),reserveRows=reserve,reserveBeforePx=before.tolist(),reserveAfterPx=after.tolist(),candidate=bool(np.median(after)<6 and np.max(after)<12 and np.median(after)<np.median(before)+.01),marks=marks,trackCount=n,limits='Height fitted against visible source envelope using fixed mapped footprint with bounded offset. Not selected; actual visible geometry and independent comparison required.')
 out.append(candidate);print({k:v for k,v in candidate.items()if k not in ('mappedBase','marks')},flush=True)
(R/'northern-missing-skyline-height-candidates-private.json').write_text(json.dumps(out,indent=2));print('qualifying candidates',sum(q['candidate']for q in out),'of',len(out))
