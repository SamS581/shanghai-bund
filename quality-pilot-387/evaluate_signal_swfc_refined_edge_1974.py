"""Actual native reserve comparison of physical SWFC through-opening shell.
Fixed 3D projected body mask, post-render source skyline/portal color region,
whole crop; no actual reserve appearance used in candidate geometry fitting."""
import numpy as np,cv2,json,sys
from PIL import Image,ImageDraw
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
D=np.load(O/'east-swfc-refined-geometry-private.npz');P=D['points'];faces=D['faces'];p=np.load(O/'east-swfc-aperture-area-fit-private.npz')['outer'];rows=[52,64,70,82]
plan=json.load(open(O/'east-swfc-refined-render-public.json'));report=[];mont=[]
for row in rows:
 q=next(v for v in plan['views']if v['row']==row and v['variant']=='prior');x,y,X,Y=q['crop'];a=cv2.imread(str(O/f'east-swfc{row}-refined-prior-private.png'));b=cv2.imread(str(O/f'east-swfc{row}-refined-designed-private.png'));c=cv2.imread(str(O/f'east-swfc{row}-refined-edge-private.png'));H,W=a.shape[:2];r=cv2.imread(str(O/f'view{row:02d}-private.jpg'))[y:y+H,x:x+W];assert a.shape==b.shape==c.shape==r.shape
 co=(P-C[row])@A.T;xy=co[:,:2]/co[:,2,None]*1350+[1200-.5,1092-.5]-[x,y];mask=np.zeros((H,W),np.uint8)
 for f in faces:cv2.fillConvexPoly(mask,np.rint(xy[f]).astype(np.int32),255)
 geom=mask>0
 # Source region derived from actual photo only after test completion.
 im,_=load(row);sky=skyline_mask(im);v=(np.array([p[0],350,p[1]])-C[row])@A.T;xc=float(v[0]/v[2]*F+cx-.5)
 m=np.zeros((700,1200),np.uint8)
 for yy in range(280,383):
  runs=np.flatnonzero(np.diff(np.r_[0,sky[yy].astype(np.int8),0])!=0).reshape(-1,2);opts=[(l,R)for l,R in runs if 3<=R-l<=80 and l-6<=xc<=R+6]
  if opts:l,R=min(opts,key=lambda q:abs((q[0]+q[1])/2-xc));m[yy,l:R]=255
 m=cv2.erode(m,np.ones((3,3),np.uint8));M=cv2.resize(m,(2400,1400),interpolation=cv2.INTER_NEAREST)[y:y+H,x:x+W]>0
 # The high-key actual sky portal within source silhouette; pixels fixed
 # before comparing either render. This is an evaluation visibility mask.
 sourcePortal=np.zeros((700,1200),np.uint8);lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype(float);xs=np.arange(1200)
 for yy in range(308,351):
  near=(~sky[yy])&(abs(xs-xc)>35)&(abs(xs-xc)<95)
  if near.sum()<3:continue
  ref=np.median(lab[yy,near],axis=0);sourcePortal[yy]=(np.uint8((m[yy]>0)&(np.linalg.norm(lab[yy]-ref,axis=1)<23)))*255
 n,lab,stats,cent=cv2.connectedComponentsWithStats(sourcePortal);opts=[i for i in range(1,n)if 25<=stats[i,cv2.CC_STAT_AREA]<=650 and 7<=stats[i,cv2.CC_STAT_WIDTH]<=45 and 5<=stats[i,cv2.CC_STAT_HEIGHT]<=30]
 if opts:sourcePortal=np.uint8(lab==max(opts,key=lambda i:stats[i,cv2.CC_STAT_AREA]))*255
 else:sourcePortal[:]=0
 portal=cv2.resize(sourcePortal,(2400,1400),interpolation=cv2.INTER_NEAREST)[y:y+H,x:x+W]>0
 errs=[abs(z.astype(float)-r).mean(2)for z in [a,b,c]];dct={'row':row,'nativeCrop':q['crop'],'regions':[]}
 for name,m0 in [('wholeCrop',np.ones((H,W),bool)),('fixedPhysicalBody',geom),('actualUpperTower',M),('actualVisiblePortal',portal)]:
  dct['regions'].append({'region':name,'pixels':int(m0.sum()),'MAE':[float(e[m0].mean())if m0.any()else None for e in errs]})
 report.append(dct);print(dct,flush=True)
 out=Image.new('RGB',(760,260),'white');dr=ImageDraw.Draw(out)
 for k,(u,label)in enumerate(zip([r,a,b,c],['Actual reserve '+str(row),'CP957 prior','Physical SWFC','Lighter reveal'])):
  pimg=Image.fromarray(u[:,:,::-1]);pimg.thumbnail((183,235));out.paste(pimg,(k*190+(190-pimg.width)//2,22));dr.text((k*190+5,3),label,fill='black')
 mont.append(out)
out=Image.new('RGB',(760,len(mont)*260),'white')
for k,m in enumerate(mont):out.paste(m,(0,k*260))
out.save(O/'east-swfc-refined-edge-comparison-private.jpg',quality=93)
(O/'east-swfc-refined-edge-evaluation-public.json').write_text(json.dumps({'limits':'Fixed crop/body mask and post-render source-only silhouette/bright sky inside actual portal. Portal segmentation approximate; mesh through-hole separately verified. No reserve fitting.','rows':report},indent=2))
