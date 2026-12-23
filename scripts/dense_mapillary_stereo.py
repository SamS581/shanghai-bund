"""Spherical multi-view depth sweep for 3 CC BY-SA panoramas. Static
architectural polygons exclude sky, moving people, vehicles and foliage.
A second independently swept depth map must agree before a sample survives.
No invented depth or filling of unsupported surfaces."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import median_filter
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(2)
poses=json.load(open('data/reconstruction/mapillary-2026-refined.json'))['poses']
C=np.array([v['cameraLocalM'] for v in poses],np.float32);R=np.array([v['rotationCameraToWorld'] for v in poses],np.float32)
imgs=[cv2.imread(str(a.frames/(v['id']+'.jpg'))) for v in poses]
# Coordinates in the visually inspected 1024 x 260 crop (x=1024,y=280).
# Visible architectural surfaces only. Trees and people omitted.
polys=[
 [[(214,217),(214,179),(229,143),(245,166),(244,215)],[(253,225),(253,153),(287,137),(290,94),(304,74),(317,103),(320,129),(350,134),(361,144),(360,224)],[(361,227),(362,144),(382,145),(387,136),(398,129),(413,145),(426,153),(434,153),(440,230)],[(441,233),(441,157),(547,151),(547,216),(522,215),(505,226)],[(555,226),(555,171),(678,169),(678,206),(620,209),(606,225)],[(745,162),(762,129),(786,119),(803,121),(817,110),(830,101),(843,117),(865,123),(872,153),(872,182),(835,175),(814,168),(788,167)],[(942,211),(942,169),(960,158),(974,141),(988,158),(1018,143),(1023,145),(1023,185),(990,188),(978,202)]],
 [[(214,217),(214,179),(229,147),(244,174),(244,216)],[(253,225),(253,154),(282,142),(287,97),(301,80),(314,104),(317,135),(343,139),(363,144),(362,226)],[(365,226),(365,155),(382,149),(391,138),(407,146),(425,157),(427,230)],[(430,232),(430,161),(531,157),(533,218),(514,215),(500,227)],[(536,220),(536,174),(615,172),(610,213)],[(724,169),(741,144),(773,122),(787,118),(802,108),(815,105),(837,116),(852,112),(869,132),(863,161),(826,158),(796,159),(773,157)],[(942,210),(942,164),(957,157),(973,138),(985,158),(1012,142),(1023,143),(1023,183),(988,184),(970,202)]],
 [[(211,217),(211,177),(227,155),(243,174),(243,217)],[(251,226),(251,157),(280,146),(280,101),(293,85),(308,108),(311,136),(342,143),(354,151),(352,223)],[(355,228),(356,153),(375,152),(380,143),(399,149),(417,162),(421,232)],[(423,232),(423,165),(521,162),(522,215),(497,222)],[(526,219),(526,178),(583,174),(581,210)],[(713,173),(733,146),(756,131),(779,124),(789,109),(798,118),(819,122),(837,113),(851,129),(843,160),(811,164),(783,161),(751,159)],[(935,209),(935,164),(949,161),(962,140),(977,158),(1007,142),(1023,146),(1023,182),(984,185),(959,203)]]
]
M=[]
for poly in polys:
 m=np.zeros((1024,2048),np.uint8)
 for q in poly:cv2.fillPoly(m,[np.array(q,np.int32)+[1024,280]],255)
 M.append(cv2.erode(m,np.ones((3,3),np.uint8)))
gray=[cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255 for im in imgs]
def normalized(g):
 mean=cv2.boxFilter(g,-1,(9,9));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mean*mean,.00004));return (g-mean)/std,std
N=[normalized(g) for g in gray]
def getrays(u,v):
 az=u/2048*2*np.pi;el=(.5-v/1024)*np.pi
 return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1).astype(np.float32)
def project(X,j):
 d=(X-C[j])@R[j];dist=np.linalg.norm(d,axis=-1)
 u=(np.arctan2(d[...,0],-d[...,2])%(2*np.pi))*2048/(2*np.pi);v=np.arccos(np.clip(d[...,1]/dist,-1,1))*1024/np.pi
 return u.astype(np.float32),v.astype(np.float32),dist
def remap(im,u,v,mode=cv2.INTER_LINEAR):return cv2.remap(im,u,v,mode,borderMode=cv2.BORDER_WRAP)
# Dense grid at 2 raw pixels per texel; raw source texture retains sharper detail.
u,v=np.meshgrid(np.arange(1024,2048,2,dtype=np.float32),np.arange(320,540,2,dtype=np.float32));H,W=u.shape
levels=np.geomspace(25,250,181).astype(np.float32)
raw=[]
for i in range(3):
 ray=getrays(u,v)@R[i].T;nr=remap(N[i][0],u,v);texture=remap(N[i][1],u,v)
 mask=remap(M[i],u,v,cv2.INTER_NEAREST)>0
 costs=np.empty((len(levels),H,W),np.float32)
 for k,d in enumerate(levels):
  X=C[i]+ray*d;errs=[]
  for j in range(3):
   if i==j:continue
   m,n,_=project(X,j);q=remap(N[j][0],m,n)
   allow=remap(M[j],m,n,cv2.INTER_NEAREST)>0
   diff=cv2.boxFilter(np.minimum(abs(q-nr),2),-1,(5,5))
   errs.append(np.where(allow,diff,3))
  costs[k]=.4*np.minimum(*errs)+.6*np.maximum(*errs)
 bestix=costs.argmin(0);best=np.take_along_axis(costs,bestix[None],0)[0]
 second=np.min(np.where(abs(np.arange(len(levels))[:,None,None]-bestix)>5,costs,np.inf),axis=0)
 dep=levels[bestix];med=median_filter(dep,size=5)
 valid=mask&(bestix>0)&(bestix<len(levels)-1)&(best<.80)&(second-best>.055)&(texture>.018)&(abs(dep-med)<.12*med)
 raw.append((dep,valid,mask,ray,best,second))
 print('reference',i,'candidate',valid.sum(),'masked',mask.sum(),flush=True)
rows=[]
for i,(dep,valid,mask,ray,best,second) in enumerate(raw):
 X=C[i]+ray*dep[...,None];agree=np.zeros((H,W),np.int8)
 for j,(other,ok,*_) in enumerate(raw):
  if j==i:continue
  m,n,dist=project(X,j);m=(m-1024)/2;n=(n-320)/2
  good=cv2.remap(ok.astype(np.uint8),m,n,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
  od=cv2.remap(other,m,n,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
  agree+=good&(abs(od-dist)<np.maximum(2.5,.09*dist))
 valid=valid&(agree>=1)
 # Remove isolated islands (<8 pixels); do not fill missing depth.
 _,labels,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(labels>0)&(st[labels,cv2.CC_STAT_AREA]>=8)
 row={'capture':poses[i]['id'],'selectedPixels':int(mask.sum()),'supportedPixels':int(valid.sum()),'supportFraction':float(valid.sum()/mask.sum()),'medianDepthM':float(np.median(dep[valid])) if valid.any() else None,'bothOtherViews':int((valid&(agree==2)).sum())}
 rows.append(row); print(row,flush=True)
 color=cv2.applyColorMap(np.uint8(np.clip((dep-25)/175,0,1)*255),cv2.COLORMAP_TURBO);color[~valid]=0
 cv2.imwrite(str(a.out/f'depth-{i}.jpg'),color)
 np.savez_compressed(a.out/f'dense-{i}.npz',depth=dep,valid=valid,world=X,rgb=imgs[i][320:540,1024:2048],u=u,v=v,pose=C[i],mask=mask)
(a.out/'metrics.json').write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0','depthRangeM':[25,250],'views':rows,'limits':'Three views, manually selected architectural masks only, cross-referenced raw depth estimates; incomplete coverage. No geometric interpolation.'},indent=2)+'\n')
