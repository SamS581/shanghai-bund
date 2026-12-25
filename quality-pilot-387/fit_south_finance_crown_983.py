"""Cross-view crown section fit from source-only native silhouettes.
Fixed apex/body parapets from 982. Background color is estimated in
narrow local sky strips; observed edges must be contiguous around same
projected center. Radius is an approximate radial profile, not survey
of hidden rear or exact decorative details."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import median_filter
p=Path('quality-pilot-387/south-finance-981');fit=json.load(open(p/'fit-982-public.json'));V={q['name']:q for q in json.load(open(p/'views-981-private.json'))}
assert all(fit['controlsAccepted'].values());A=np.array(fit['results']['crownBulb']['worldM']);L=np.array(fit['results']['leftBodyParapet']['worldM']);R=np.array(fit['results']['rightBodyParapet']['worldM'])
C=A[[0,2]];bodyY=(L[1]+R[1])/2;frontMid=(L[[0,2]]+R[[0,2]])/2;axis=(L[[0,2]]-R[[0,2]]);width=np.linalg.norm(axis);axis/=width;inward=np.array([-axis[1],axis[0]])
if (C-frontMid)@inward<0:inward=-inward
halfDepth=(C-frontMid)@inward
def project(P,v):
 X=(np.asarray(P)-v['C'])@np.array(v['R']).T;return X[...,:2]/X[...,2,None]*v['F']+np.array(v['shape'][::-1])/2-.5
ys=np.linspace(bodyY+2.0,A[1]-2.0,24);names=['train-150','train-191','train-235','train-285'];rows=[];overlays=[]
for k in names:
 v=V[k];im=Image.open(p/(k+'-private.png')).convert('RGB');Z=np.asarray(im,dtype='f4');h,w=Z.shape[:2];rr=[];dr=ImageDraw.Draw(im)
 for y in ys:
  P=np.array([C[0],y,C[1]]);uv=project(P,v);x0,y0=map(float,uv)
  if not (10<y0<h-10 and 130<x0<w-130):rr.append(None);continue
  # Determine local sky color by robustly sampling outside the maximum
  # expected crown width, separately on both sides; interpolate horizontally.
  z=int(round(y0));x=int(round(x0));left=Z[z-1:z+2,x-115:x-80];right=Z[z-1:z+2,x+80:x+115]
  c0=np.median(left.reshape(-1,3),axis=0);c1=np.median(right.reshape(-1,3),axis=0)
  q=np.arange(x-78,x+79);bg=c0+(c1-c0)*((q-(x-98))/196.)[:,None];color=Z[z-1:z+2,q,:].mean(0);mask=np.linalg.norm(color-bg,axis=-1)>29.
  # Close tiny gaps between bright bands and glass; only central connected component.
  m=cv2.morphologyEx(mask[None,:].astype('u1'),cv2.MORPH_CLOSE,np.ones((1,5),'u1'))[0]>0
  ids=np.flatnonzero(m)
  near=ids[np.abs(q[ids]-x0)<13]
  if not len(near):rr.append(None);continue
  mi=int(near[np.argmin(abs(q[near]-x0))]);lo=mi;hi=mi
  while lo>0 and m[lo-1]:lo-=1
  while hi+1<len(m) and m[hi+1]:hi+=1
  if lo==0 or hi==len(m)-1 or hi-lo<2:rr.append(None);continue
  # Project an approximate superellipse ring at unit radius to convert
  # image half-width to physical radius along both known footprint axes.
  ang=np.linspace(0,2*np.pi,96,endpoint=False);c=np.sign(np.cos(ang))*np.abs(np.cos(ang))**.66;s=np.sign(np.sin(ang))*np.abs(np.sin(ang))**.66
  pp=C+c[:,None]*axis+s[:,None]*inward
  px=project(np.c_[pp[:,0],np.full(len(pp),y),pp[:,1]],v)[:,0]
  scale=(px.max()-px.min())/2
  radius=(q[hi]-q[lo]+1)/2/max(scale,1e-6)
  if abs((q[lo]+q[hi])/2-x0)>6 or not 1.<=radius<=width*.55:rr.append(None);continue
  rr.append(float(radius));dr.line((q[lo],z,q[hi],z),fill='lime',width=1)
  dr.ellipse((x0-1,y0-1,x0+1,y0+1),fill='yellow')
 rows.append(rr);overlays.append(im)
radii=[]
for i,y in enumerate(ys):
 a=[r[i] for r in rows if r[i] is not None];radii.append(float(np.median(a)) if len(a)>=2 else np.nan)
good=np.isfinite(radii);assert good.sum()>=12
rad=np.interp(ys,ys[good],np.array(radii)[good]);rad=median_filter(rad,size=3);rad=np.minimum.accumulate(rad);rad=np.maximum(rad,.7)
# Close small crown tip with bulb, and lower profile with body roof. Height
# and projected width from source, cross-section symmetry/decorative ribs inferred.
prof=[{'y':float(y),'radius':float(r),'supportViews':sum(q[i] is not None for q in rows)} for i,(y,r) in enumerate(zip(ys,rad))]
grid=Image.new('RGB',(1600,2*704),'#222');di=ImageDraw.Draw(grid)
for i,(k,im) in enumerate(zip(names,overlays)):
 xy=(i%2*800,i//2*704);grid.paste(im,xy);di.text((xy[0]+5,xy[1]+683),k+' | measured green horizontal silhouette chord',fill='white')
grid.save(p/'crown-profile-983-private.jpg',quality=92)
report={'crownCenterXZ':C.tolist(),'bodyRoofY':float(bodyY),'bulbY':float(A[1]),'frontLeftWorldM':L.tolist(),'frontRightWorldM':R.tolist(),'frontWidthM':float(width),'frontAxisXZ':axis.tolist(),'inwardAxisXZ':inward.tolist(),'inferredDepthM':float(2*halfDepth),'profile':prof,'directlyMeasuredLevels':int(good.sum()),'profileImageViews':names,'limits':'Native silhouette chords around fixed 982 crown center, a symmetric superellipse approximation. Crown unseen rear, detailed curves, material and lower setbacks inferred; actual heldout geometry and render required.'};(p/'crown-profile-983-public.json').write_text(json.dumps(report,indent=2));print(report)
