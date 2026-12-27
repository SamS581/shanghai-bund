"""Compare actual native cropped browser/offline physical renders at four
whole-photo reserve cameras. Candidate geometry crop fixed before rendering;
source-only skyline mask is used strictly after renders for evaluation."""
import json,numpy as np,cv2,sys
from PIL import Image,ImageDraw
from dense_signal_east_planesweep_1958 import O,C,A,F,cx,cy,load,skyline_mask
D=np.load(O/'east-shanghai-tower-designed-geometry-private.npz');P=D['points'];rows=[45,60,73,85] if '--novel' not in sys.argv else [52,64,70,82];suffix='-novel' if '--novel' in sys.argv else ''
report=[];montage=[]
plan=json.load(open(O/f'east-shanghai-tower-designed{suffix}-render-public.json'))
p=np.load(O/'east-shanghai-tower-crown-fit-private.npz')['p'];h,w0=P.shape[:2]
for row in rows:
 q=next(v for v in plan['views']if v['row']==row and v['variant']=='prior');x,y,X,Y=q['crop']
 a=cv2.imread(str(O/f'east-tower{row}-prior-private.png'));b=cv2.imread(str(O/f'east-tower{row}-designed-private.png'));assert a.shape==b.shape
 H,W=a.shape[:2];raw=cv2.imread(str(O/f'view{row:02d}-private.jpg'));r=raw[y:y+H,x:x+W];assert r.shape==a.shape
 err=[abs(u.astype(float)-r).mean(2)for u in [a,b]]
 co=(P.reshape(-1,3)-C[row])@A.T;xy=(co[:,:2]/co[:,2,None]*1350+[1200-.5,1092-.5]-[x,y]).reshape(h,w0,2);mask=np.zeros((H,W),np.uint8)
 # Raster the actual candidate mesh projection, no reserve photo fitting.
 for j in range(h-1):
  for i in range(w0-1):
   pts=np.rint(np.array([xy[j,i],xy[j+1,i],xy[j+1,i+1],xy[j,i+1]])).astype(np.int32);cv2.fillConvexPoly(mask,pts,255)
 roi=mask>0;pad=cv2.dilate(mask,np.ones((11,11),np.uint8))>0
 im,_=load(row);sky=skyline_mask(im);center=np.array([p[0],350,p[1]]);c=(center-C[row])@A.T;xc=float(c[0]/c[2]*F+cx-.5);m=np.zeros(sky.shape,np.uint8)
 for yy in range(140,396):
  runs=np.flatnonzero(np.diff(np.r_[0,sky[yy].astype(np.int8),0])!=0).reshape(-1,2);opt=[(l,r)for l,r in runs if 3<=r-l<=85 and l-7<=xc<=r+7]
  if opt:l,R=min(opt,key=lambda q:abs((q[0]+q[1])/2-xc));m[yy,l:R]=255
 sm=cv2.resize(m,(2400,1400),interpolation=cv2.INTER_NEAREST)[y:y+H,x:x+W]>0
 d={'row':row,'nativeCrop':q['crop'],'regions':[]}
 for name,m0 in [('entireCrop',np.ones((H,W),bool)),('candidateGeometryMask',roi),('expandedGeometryMask',pad),('referenceTowerSilhouette',sm)]:
  d['regions'].append({'region':name,'pixels':int(m0.sum()),'MAE':[float(e[m0].mean()) if m0.any() else None for e in err]})
 report.append(d);print(d,flush=True)
 canvas=Image.new('RGB',(750,300),'white');draw=ImageDraw.Draw(canvas)
 for k,(u,l)in enumerate(zip([r,a,b],['Actual reserve '+str(row),'CP955 prior','Designed 3D shell'])):
  pimg=Image.fromarray(u[:,:,::-1]);pimg.thumbnail((244,270));canvas.paste(pimg,(k*250+(250-pimg.width)//2,22));draw.text((k*250+6,4),l,fill='black')
 montage.append(canvas)
out=Image.new('RGB',(750,len(montage)*300),'white')
for k,im in enumerate(montage):out.paste(im,(0,k*300))
out.save(O/f'east-shanghai-tower-designed{suffix}-comparison-private.jpg',quality=93)
(O/f'east-shanghai-tower-designed{suffix}-evaluation-public.json').write_text(json.dumps({'limits':'Fixed candidate 3D silhouette and expanded crop, actual source-only upper tower mask evaluated after rendering, no whole reserve appearance used in fit. Source mask approximates visible building, not exact independent segmentation.','rows':report},indent=2))
