"""Fixed training/reserve rooftop comparisons of physical renders. Geometry
and rendering never use the reserved source appearance. Report raw and
independent landmark registration correction separately."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));D=json.load(open(R/'northern-west-backdrop-mapsearch-fit-private.json'));marks={int(i):v for i,v in D['marks'].items()}
def read(p):return np.array(Image.open(p).convert('RGB')).astype(float)/255
def stat(a,b,ref,sl):
 e=np.abs(a[sl]-ref[sl]).mean();f=np.abs(b[sl]-ref[sl]).mean();return dict(before=float(e),after=float(f),reduction=float(1-f/max(e,1e-8)))
out=[]
for i in [52,88]:
 q=cs[i];base=R/f'northern-missing-skyline-{i}-selected-hotel-canopy-private.png';trial=R/f'northern-missing-skyline-{i}-west-backdrop-private.png';a,b=read(base),read(trial);ref=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB').resize((900,360))).astype(float)/255
 yy,xx=np.meshgrid(np.arange(360),np.arange(900),indexing='ij');offset=np.asarray(Q['independentAnchorOffsets'][str(i)])*.6;shift=np.stack([map_coordinates(ref[:,:,k],[yy+offset[1],xx+offset[0]],order=1,mode='nearest')for k in range(3)],-1)
 for actor,k in [('left',0),('right',2)]:
  l,r,t=marks[i][k];l,r,t=np.array([l,r,t])*.6;lo=np.floor([l-3-offset[0],t-3-offset[1]]).astype(int);hi=np.ceil([r+3-offset[0],225*.6-offset[1]]).astype(int);sl=np.s_[lo[1]:hi[1],lo[0]:hi[0],:]
  item=dict(row=i,part=q['part'],actor=actor,raw=stat(a,b,ref,sl),anchor=stat(a,b,shift,sl));out.append(item);print(item,flush=True)
(R/'northern-west-backdrop-actual-metrics-private.json').write_text(json.dumps(out,indent=2))
