"""Estimate local west plaza railing positions from the 2018 source panorama.
Contact rays intersect an estimated flat deck; not independent survey."""
import cv2,numpy as np,json,sys
from pathlib import Path
from PIL import Image
im=cv2.imread(sys.argv[1]);h,w=im.shape[:2];out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
# Camera GPS approximately x=-11,z=-220 in the local map. Orientation is
# tied to known Pearl Tower bearing; ground plane height is estimated.
camera=np.array([-11.,-220.]);eye=1.65;yaw=.585
contacts=[(1500,428),(1520,427),(1560,431),(1600,437),(50,442),(145,452),(220,447),(330,441),(400,431),(450,421),(490,418)]
points=[]
for x,y in contacts:
 a=(x/1600-yaw)*2*np.pi;r=eye/np.tan(np.pi*(y/800-.5));points.append((camera+r*np.array([np.cos(a),np.sin(a)])).tolist())
# Smooth local line to avoid overinterpreting manually marked photo contacts.
points=np.array(points);coef=np.polyfit(points[:,1],points[:,0],2);z=np.linspace(points[:,1].min(),points[:,1].max(),15)
pts=np.c_[np.polyval(coef,z),z]
# Rectify a near-face stone panel using the approximate measured depth.
U,V=np.meshgrid(np.linspace(-1.55,1.55,768),np.linspace(1.12,.08,300))
X=np.full_like(U,-8.);Z=U;Y=V-eye
t=(np.arctan2(Z,X)/(2*np.pi)+yaw)%1;v=.5-np.arctan2(Y,np.hypot(X,Z))/np.pi
patch=cv2.remap(im,(t*w).astype('float32'),(v*h).astype('float32'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
l=cv2.cvtColor(patch,cv2.COLOR_BGR2GRAY).astype(float)+7;base=cv2.GaussianBlur(l,(0,0),45);ratio=np.clip(l/np.maximum(base,8),.55,1.65)
rgb=np.clip(ratio[:,:,None]*np.array([151,148,143])[None,None,:],0,255).astype(np.uint8);Image.fromarray(rgb).save(out/'north-rail-stone.webp',quality=91,method=6)
# Fine observed source variation informs approximate normal intensity.
t=cv2.GaussianBlur(ratio.astype('float32'),(0,0),1);dx=cv2.Sobel(t,cv2.CV_32F,1,0,ksize=3)*.40;dy=cv2.Sobel(t,cv2.CV_32F,0,1,ksize=3)*.40
N=np.stack([-dx,dy,np.ones_like(dx)],2);N/=np.linalg.norm(N,axis=2,keepdims=True);Image.fromarray(np.uint8((N*.5+.5)*255)).save(out/'north-rail-stone-normal.webp',quality=92,method=6)
meta={'source':'Greg Zaal 2018 CC0 panorama','cameraXZ':camera.tolist(),'cameraHeightEstimate':eye,'yawOffsetTurns':yaw,'rawContactPoints':points.tolist(),'smoothedRail':np.round(pts,3).tolist(),'estimatedHeight':1.17,'blocks':[{'z':-220.3,'length':4.1,'height':1.22,'lamp':True},{'z':-238,'length':2.35,'height':1.10,'lamp':True}],'warning':'Estimated from a single photograph using assumed eye height and bearing. Local photo-contact geometry, not surveyed coordinates.'}
(out/'north-rail-layout.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta)
