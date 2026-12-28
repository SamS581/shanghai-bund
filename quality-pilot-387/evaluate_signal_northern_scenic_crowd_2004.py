"""Broad distant promenade appearance comparison, not identification or exact
position matching. Region from predeclared mapped grounded scenic positions;
source photograph remains independent of actual render."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import ConvexHull
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));D=json.load(open(R/'northern-scenic-crowd-actual-plan-private.json'))
X=np.array([q['position']for q in D['positions']]);V=np.r_[X,X+[0,0,1.8]];V=np.c_[V[:,0],V[:,2],-V[:,1]];out=[]
def read(p):return np.array(Image.open(p).convert('RGB')).astype(float)/255
for i in [52,88]:
 q=cs[i];v=(V-C[i])@np.array(q['cameraFrame']).T;uv=.6*(np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]);vis=(v[:,2]>35)&(uv[:,0]>5)&(uv[:,0]<895)&(uv[:,1]>90)&(uv[:,1]<350);uv=uv[vis]
 hull=ConvexHull(uv);m=Image.new('L',(900,360));ImageDraw.Draw(m).polygon([tuple(x)for x in uv[hull.vertices]],fill=255);mask=np.asarray(m)>0
 a=read(R/f'northern-missing-skyline-{i}-selected-hotel-canopy-private.png');b=read(R/f'northern-missing-skyline-{i}-scenic-crowd-private.png');ref=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB').resize((900,360))).astype(float)/255
 yy,xx=np.meshgrid(np.arange(360),np.arange(900),indexing='ij');offset=np.asarray(Q['independentAnchorOffsets'][str(i)])*.6;shift=np.stack([map_coordinates(ref[:,:,k],[yy+offset[1],xx+offset[0]],order=1,mode='nearest')for k in range(3)],-1)
 row=dict(row=i,part=q['part'],projectedRegionPixels=int(mask.sum()),modeledProjectedPointCount=int(vis.sum()),darkFractions=[])
 for thresh in [.25,.4,.55]:
  ss=[float((img.mean(-1)[mask]<thresh).mean())for img in (shift,a,b)]
  row['darkFractions'].append(dict(threshold=thresh,source=ss[0],prior=ss[1],candidate=ss[2],absoluteErrorBefore=abs(ss[0]-ss[1]),absoluteErrorAfter=abs(ss[0]-ss[2])))
 row['limits']='Appearance statistic for crowd+ground region, not true person segmentation or exact individual localization.'
 out.append(row);print(row,flush=True)
(R/'northern-scenic-crowd-actual-metrics-private.json').write_text(json.dumps(out,indent=2))
