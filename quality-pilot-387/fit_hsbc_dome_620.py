"""Fit actual axisymmetric HSBC roof silhouette to the calibrated original
training panorama crops. Extract bright-sky/stone edge in conservative
unoccluded dome-only row intervals. Robust ellipsoidal cap with real
lantern base axis prior; validate leave-one-camera-out. No holdout imagery."""
import cv2,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
cv2.setNumThreads(1)
p=Path('quality-pilot-387/hsbc-dome-619');D={int(q['key'].replace('view-','')):q for q in json.load(open(p/'manifest.json'))['sources']}
bands={110:(540,575),135:(532,565),160:(534,564),190:(536,568),220:(541,572),250:(548,574),280:(555,580)}
data={}
for z,(y0,y1) in bands.items():
 rgb=np.asarray(Image.open(p/f'view-{z}.jpg').convert('RGB'),dtype='f4')/255.;lum=rgb@np.array([.2126,.7152,.0722]);rows=[]
 for y in range(y0,y1+1,3):
  row=lum[y];c=595;sky=np.percentile(np.r_[row[430:490],row[710:770]],70);stone=np.median(row[c-20:c+20]);thr=(sky+stone)*.5
  a=row<thr
  if not a[c] or sky-stone<.13:continue
  l=c;r=c
  while l>430 and a[l-1]:l-=1
  while r<770 and a[r+1]:r+=1
  if r-l<28 or r-l>217 or l<=435 or r>=765:continue
  rows.append([float(y),float(l),float(r)])
 data[z]=np.array(rows)
print('observed rows per camera',[(z,len(a)) for z,a in data.items()],flush=True)
# Projection hull sampled in subpixel float. At given scanline, compute
# analytic edge-plane intersections against convex hull of cap surface.
theta=np.linspace(0,2*np.pi,96,endpoint=False);t=np.linspace(0,1,46)
def points(a):
 cx,cz,y0,y1,R,rTop=a;rad=np.sqrt(rTop*rTop+(R*R-rTop*rTop)*(1-t*t));y=y0+(y1-y0)*t
 return np.stack([cx+rad[:,None]*np.cos(theta),np.broadcast_to(y[:,None],(len(t),len(theta))),cz+rad[:,None]*np.sin(theta)],axis=-1).reshape(-1,3)
def project(V,q):
 x=(V-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];return x[:,:2]/x[:,2:]*[W*fx,H*fy]+[W*cx,H*cy]
def edges(a,z):
 xy=project(points(a),D[z]);h=cv2.convexHull(xy.astype('f4'))[:,0,:];e=np.roll(h,-1,axis=0);out=[]
 for y,l,r in data[z]:
  valid=((h[:,1]<=y)&(e[:,1]>y))|((e[:,1]<=y)&(h[:,1]>y));u=h[valid];v=e[valid]
  if len(u)<2:
   d=min(abs(h[:,1]-y));out.extend([8+d,8+d]);continue
  xs=u[:,0]+(v[:,0]-u[:,0])*(y-u[:,1])/(v[:,1]-u[:,1]);out.extend([xs.min()-l,xs.max()-r])
 return np.array(out)
def residual(a,keys):
 # Lantern top from earlier independent center fit acts only as weak prior.
 return np.concatenate([*[edges(a,z) for z in keys],[(a[0]+54.3896)/.8,(a[1]-184.1903)/.8,(a[3]-43.7)/1.8]])
a0=[-54.3896,184.1903,37.5,43.6,9.5,2.1];bounds=([-60,179,34.5,41.0,6.5,.8],[-49,190,40.5,47.,12.5,4.5])
# float32 hull numerical piecewise projection demands finite difference step.
fit=least_squares(lambda a:residual(a,list(data)),a0,bounds=bounds,loss='soft_l1',f_scale=2.5,diff_step=1e-4,max_nfev=150);a=fit.x
err=np.concatenate([edges(a,z) for z in data]);loo=[]
for z in data:
 b=least_squares(lambda q:residual(q,[k for k in data if k!=z]),a,bounds=bounds,loss='soft_l1',f_scale=2.5,diff_step=1e-4,max_nfev=120).x;loo.extend(np.abs(edges(b,z)).tolist())
rep={'centerXZ':a[:2].tolist(),'baseY':float(a[2]),'topY':float(a[3]),'radiusM':float(a[4]),'topRadiusM':float(a[5]),'trainingCameras':len(data),'observedScanlines':sum(map(len,data.values())),'medianEdgeErrorPx':float(np.median(np.abs(err))),'p90EdgeErrorPx':float(np.percentile(np.abs(err),90)),'medianLeaveOneCameraOutPx':float(np.median(loo)),'p90LeaveOneCameraOutPx':float(np.percentile(loo,90)),'perCameraMedianPx':{str(z):float(np.median(np.abs(edges(a,z)))) for z in data},'observationRows':{str(z):r.tolist() for z,r in data.items()},'limits':'Silhouette only: ellipsoidal cap assumption; lower rim partly ornament/roof, radius and base fit less constrained than upper shape. Lantern center weak prior. No actual independent photos used in fit; need actual held-out render.'}
(p/'dome-fit-620-private.json').write_text(json.dumps(rep,indent=2))
print(json.dumps({k:v for k,v in rep.items() if k!='observationRows'},indent=2))
o=Image.new('RGB',(1000,440),(20,20,20));d=ImageDraw.Draw(o)
for i,z in enumerate(data):
 im=Image.open(p/f'view-{z}.jpg').convert('RGB');dr=ImageDraw.Draw(im);h=cv2.convexHull(project(points(a),D[z]).astype('f4'))[:,0,:];dr.line([tuple(q) for q in np.vstack([h,h[:1]])],fill='#02ff70',width=2)
 for y,l,r in data[z]:
  for x in [l,r]:dr.ellipse((x-1.5,y-1.5,x+1.5,y+1.5),fill='#ffcd13')
 q=im.crop((490,490,710,650)).resize((250,182));x=i%4*250;y=i//4*220;o.paste(q,(x,y+18));d.text((x+5,y+3),str(z),fill='white')
o.save(p/'dome-fit-620-overlay-private.jpg',quality=94)
