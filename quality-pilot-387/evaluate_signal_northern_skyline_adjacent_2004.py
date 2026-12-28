"""Actual fixed source-region comparison of physical scene candidates; preserve
unshifted evaluation and separately report independent-anchor correction.
Numerical improvement alone cannot select an incorrect merged silhouette."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-missing-skyline-textured-candidates-private.json'));N=next(v for v in Q if v['publicOSMWay']==446937840);M=json.load(open(R/'northern-skyline-twin-strict-anchor-fit-private.json'));marks={int(i):v for part in json.load(open(R/'northern-skyline-twin-roof-marks-private.json')).values()for i,v in part.items()};rows=[]
def read(p):return np.array(Image.open(p).convert('RGB')).astype(float)/255
def project(i,P):
 q=cs[i];x=(P-C[i])@np.array(q['cameraFrame']).T;return (np.array(q['principal'])+q['focalPx']*x[:,:2]/x[:,2,None])*.6
def stat(a,b,ref,sl):
 e=np.abs(a[sl]-ref[sl]).mean();f=np.abs(b[sl]-ref[sl]).mean();return dict(before=float(e),after=float(f),reduction=float(1-f/e))
for i,q in cs.items():
 base=R/f'northern-missing-skyline-{i}-actual-private.png'
 if not base.exists():continue
 a=read(base);ref=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB').resize((900,360))).astype(float)/255
 yy,xx=np.meshgrid(np.arange(360),np.arange(900),indexing='ij');offset=np.asarray(M['independentAnchorOffsets'][str(i)])*.6;shift=np.stack([map_coordinates(ref[:,:,k],[yy+offset[1],xx+offset[0]],order=1,mode='nearest')for k in range(3)],-1)
 b=R/f'northern-missing-skyline-{i}-narrow-private.png'
 if b.exists():
  P=np.array(N['baseWithoutClosingVertex']);X=np.r_[np.c_[P[:,0],np.full(len(P),N['height']),-P[:,1]],np.c_[P[:,0],np.full(len(P),-3.4),-P[:,1]]];uv=project(i,X);lo=np.floor(uv.min(0)).astype(int);hi=np.ceil(uv.max(0)).astype(int);sl=np.s_[lo[1]:hi[1],lo[0]:hi[0],:];im=read(b);rows.append(dict(actor='narrow',row=i,part=q['part'],raw=stat(a,im,ref,sl),anchor=stat(a,im,shift,sl)))
 b=R/f'northern-missing-skyline-{i}-twin-adjacent-private.png';fused=R/f'northern-missing-skyline-{i}-twin-separated-private.png'
 if b.exists():
  m=marks[i];lo=np.floor(np.array([min(t[0]for t in m)-5,min(t[2]for t in m)-5])*.6-offset).astype(int);hi=np.ceil(np.array([max(t[1]for t in m)+5,282])*.6-offset).astype(int);sl=np.s_[lo[1]:hi[1],lo[0]:hi[0],:];im=read(b);row=dict(actor='adjacent_twins',row=i,part=q['part'],raw=stat(a,im,ref,sl),anchor=stat(a,im,shift,sl))
  if fused.exists():row['vsSeparatedAnchor']=stat(read(fused),im,shift,sl)
  rows.append(row)
(R/'northern-skyline-adjacent-actual-metrics-private.json').write_text(json.dumps(rows,indent=2))
for r in rows:print(json.dumps(r))
