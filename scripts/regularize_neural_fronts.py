"""Estimate shallow nonplanar facade relief from joint DA3 depth, with explicit
map/plane constraints. Output is a visual approximation, not surveyed depth.
"""
import sys,json,base64
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import map_coordinates,gaussian_filter
from PIL import Image
j=np.load(sys.argv[1]);D=j['depth'][0];C=j['depth_conf'][0];E=j['extrinsics'][0];K=j['intrinsics'][0];boxes=j['boxes']
edges=json.load(open(sys.argv[2]))
items=[('taiwan','1196704496',(667,1000),[(90,201),(517,155),(601,930),(48,937)],24),('daily-news','1196704497',(667,1000),[(190,248),(494,160),(557,978),(108,988)],33.5),('chartered','1196704498',(1000,667),[(220,48),(815,111),(861,649),(191,650)],26.3)]
# The exact similarity fit from prepare_neural_row, recomputed with its 27 anchors.
def backproject(i,size,quad,u,v):
 mat=cv2.getPerspectiveTransform(np.float32([(0,0),(1,0),(1,1),(0,1)]),np.float32(quad))
 P=np.stack((u,v,np.ones_like(u)),axis=-1)@mat.T;px=P[...,:2]/P[...,2:]
 x0,y0,w,h,*_=boxes[i];x=x0+px[...,0]/size[0]*w;y=y0+px[...,1]/size[1]*h
 dep=map_coordinates(D[i],[y,x],order=1,mode='nearest');cf=map_coordinates(C[i],[y,x],order=1,mode='nearest')
 q=np.stack((x,y,np.ones_like(x)),axis=-1)@np.linalg.inv(K[i]).T*dep[...,None]
 return (q-E[i,:,3])@E[i,:,:3],cf
A=[];B=[];W=[]
# Chartered's body-height alignment anchors are at the main wall, excluding crown.
align_items=items[:2]+[('chartered','1196704498',(1000,667),[(216,96),(831,174),(861,649),(191,650)],22.2)]
for i,(_,id,size,quad,h) in enumerate(align_items,1):
 U,V=np.meshgrid([.18,.5,.82],[.18,.45,.72]);a=np.array(edges[id]['south']);b=np.array(edges[id]['north'])
 P,cf=backproject(i,size,quad,U,V);xz=a[None,None,:]*(1-U[...,None])+b[None,None,:]*U[...,None]
 A.extend(P.reshape(-1,3));B.extend(np.stack((xz[...,0],h*(1-V),xz[...,1]),axis=-1).reshape(-1,3));W.extend(cf.ravel())
A=np.array(A);B=np.array(B);W=np.array(W)
def fit(a,b,w):
 w=w/sum(w);u=(a*w[:,None]).sum(0);v=(b*w[:,None]).sum(0);aa=a-u;bb=b-v
 U,S,Vt=np.linalg.svd((aa*w[:,None]).T@bb);Q=U@np.diag([1,1,np.linalg.det(U@Vt)])@Vt
 s=np.sum(S*np.array([1,1,np.linalg.det(U@Vt)]))/np.sum(w*np.sum(aa*aa,1));t=v-s*u@Q
 return s,Q,t
w=np.clip(W,1,8)
for _ in range(6):
 scale,R,t=fit(A,B,w);err=np.linalg.norm(A@R*scale+t-B,axis=1);w=np.clip(W,1,8)/np.maximum(1,err/3)
out={};NX,NY=73,91
for i,(name,id,size,quad,h) in enumerate(items,1):
 U,V=np.meshgrid(np.linspace(0,1,NX),np.linspace(0,1,NY));P,cf=backproject(i,size,quad,U,V);world=P@R*scale+t
 e=edges[id];a=np.array(e['south']);b=np.array(e['north']);d=b-a;d/=np.linalg.norm(d);normal=np.array([-d[1],d[0]])
 if normal[0]<0:normal=-normal
 n=(world[:,:,[0,2]]-(a+b)/2)@normal
 alpha=Image.open(Path('public/facades')/(name+'-facade.webp')).getchannel('A').resize((NX,NY))
 valid=(np.asarray(alpha)>160)&(cf>1.5)&np.isfinite(n)
 X=np.stack((U,V,np.ones_like(U)),axis=-1)
 # Fit a robust low-frequency wall plane; residuals provide estimated relief.
 keep=valid.copy()
 for _ in range(5):
  coef=np.linalg.lstsq(X[keep],n[keep],rcond=None)[0];res=n-X@coef;med=np.median(res[keep]);mad=1.4826*np.median(abs(res[keep]-med));keep=valid&(abs(res-med)<max(.30,2.5*mad))
 res=np.clip(n-X@coef,-1.4,1.4);weight=np.clip((cf-1.3)/3,0,1)*valid
 den=gaussian_filter(weight,.95);num=gaussian_filter(res*weight,.95);sm=np.divide(num,den,out=np.zeros_like(den),where=den>1e-8)
 # Constrain estimated relief so inaccurate low-frequency scale does not
 # deform the mapped frontage; fade unsupported parts to the flat wall.
 # Suppress broad model curvature (the wall plane is map-constrained) and
 # taper relief to zero at its boundaries. This avoids visibly bending a
 # whole photographic wall on an uncertain estimated depth map.
 local=gaussian_filter(sm,1.3)-gaussian_filter(sm,7.5)
 edge=np.clip(np.minimum.reduce([U,1-U,V,1-V])/.08,0,1)
 relief=np.clip(local*np.clip(den/.35,0,1)*edge*.60,-.24,.32)
 out[id]={'nx':NX,'ny':NY,'depthMM':base64.b64encode(np.round(relief*1000).astype('<i2').tobytes()).decode(),'supportFraction':float(valid.mean()),'rawResidual5_95_m':np.percentile(res[valid],[5,95]).tolist(),'usedReliefRange_m':[float(relief.min()),float(relief.max())]}
 print(name,out[id]['supportFraction'],out[id]['rawResidual5_95_m'],out[id]['usedReliefRange_m'])
 cv2.imwrite('/tmp/da3-front-'+name+'.png',cv2.applyColorMap(np.uint8(np.clip((relief+.55)/1.3*255,0,255)),cv2.COLORMAP_TURBO))
Path('data/reconstruction/neural-front-depth.json').write_text(json.dumps({'source':'DA3 Small jointly estimated depth, three mapped wall planes, confidence-weighted constrained relief','limitations':'Estimated, not measured. Geometric low-frequency plane removed; low-frequency curvature removed, boundary tapered and clamped to preserve photo registration. Unsupported parts fade to flat.','fronts':out},separators=(',',':'))+'\n')
