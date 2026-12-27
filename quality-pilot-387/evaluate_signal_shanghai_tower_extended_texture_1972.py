"""Actual lower texture-only evaluation. Fixed lower geometry projection and
whole crop; reference images measured only after the renders."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from dense_signal_east_planesweep_1958 import O,C,A
D=np.load(O/'east-shanghai-tower-refined-geometry-private.npz');P=D['points'];h,w0=P.shape[:2];rep=[];mont=[]
plan=json.load(open(O/'east-shanghai-tower-extended-render-public.json'))
for q in plan['views']:
 row=q['row'];x,y,X,Y=q['crop'];a=cv2.imread(str(O/f'east-tower{row}-refine-refined-private.png'));b=cv2.imread(str(O/f'east-tower{row}-extended-private.png'));H,W=a.shape[:2];r=cv2.imread(str(O/f'view{row:02d}-private.jpg'))[y:y+H,x:x+W]
 co=(P.reshape(-1,3)-C[row])@A.T;xy=(co[:,:2]/co[:,2,None]*1350+[1200-.5,1092-.5]-[x,y]).reshape(h,w0,2);m=np.zeros((H,W),np.uint8)
 for j in range(h-1):
  for i in range(w0-1):
   if float(P[j:j+2,i:i+2,1].mean())>325:continue
   pts=np.rint([xy[j,i],xy[j+1,i],xy[j+1,i+1],xy[j,i+1]]).astype(np.int32);cv2.fillConvexPoly(m,pts,255)
 mask=m>0;e=[abs(q.astype(float)-r).mean(2)for q in [a,b]];change=np.mean(np.any(a!=b,axis=2))
 d={'row':row,'wholeCropMAE':[float(v.mean())for v in e],'fixedLowerShellMAE':[float(v[mask].mean())for v in e],'lowerShellPixels':int(mask.sum()),'changedFraction':float(change)};print(d,flush=True);rep.append(d)
 out=Image.new('RGB',(750,260),'white');dr=ImageDraw.Draw(out)
 for k,(im,l)in enumerate(zip([r,a,b],['Actual reserve','Selected refined','Extended lower color'])):
  p=Image.fromarray(im[:,:,::-1]);p.thumbnail((244,235));out.paste(p,(k*250+(250-p.width)//2,23));dr.text((k*250+5,5),l,fill='black')
 mont.append(out)
out=Image.new('RGB',(750,len(mont)*260),'white')
for k,m in enumerate(mont):out.paste(m,(0,k*260))
out.save(O/'east-shanghai-tower-extended-comparison-private.jpg',quality=93)
(O/'east-shanghai-tower-extended-evaluation-public.json').write_text(json.dumps({'limits':'Texture-only same selected geometry, fixed lower shell world region <=325m, whole source crop, no reserve image fitting.','rows':rep},indent=2))
