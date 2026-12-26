"""New street-side photos: inspect projected current mapped geometry using
provider camera positions, angle-axis ENU orientation, and focal/radial model.
No camera fit or appearance transfer until actual landmark validation."""
from pathlib import Path
import numpy as np,cv2,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-mapillary-1214';D=json.load(open(d/'manifest-1216-private.json'));C={q['id']:q['metadata'] for q in json.load(open(d/'camera-calibration-1216-private.json')) if 'metadata'in q};G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));J=json.load(open(p/'north-context-1016/joint-bank-1091/geometry-1091-private.json'))
def camera(q,w,h):
 c=C[q['id']];lon,lat=c['computed_geometry']['coordinates'];alt=c.get('computed_altitude',1.6)
 O=np.array([(lon-121.48613468)*95183.2,alt,(31.23969986-lat)*111324.7]);R=cv2.Rodrigues(np.array(c['computed_rotation'],'f8'))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]])
 f,k1,k2=c['camera_parameters'];return O,R,f*max(w,h),k1,k2
def proj(V,O,R,f,k1,k2,w,h):
 r=(np.asarray(V)-O)@R.T;pix=r[:,:2]/np.maximum(r[:,2,None],.1);r2=np.sum(pix**2,axis=1);pix*=1+(k1*r2+k2*r2*r2)[:,None];return pix*f+[w/2,h/2],r[:,2]
W=640;H=500;im=Image.new('RGB',(W*4,H*4),'#222');dr=ImageDraw.Draw(im);result=[]
for t,q in enumerate(D):
 a=Image.open(d/q['image']).convert('RGB');w,h=a.size;O,R,f,k1,k2=camera(q,w,h);a=a.resize((W,round(h*W/w)));g=ImageDraw.Draw(a);w2,h2=a.size
 def uv(V):b,Z=proj(V,O,R,f,k1,k2,w,h);return b*W/w,Z
 ids=[q['target']]+[i for i,z in enumerate(G) if i!=q['target'] and np.linalg.norm(np.asarray(z['V'])[:,[0,2]].mean(0)-np.asarray(G[q['target']]['V'])[:,[0,2]].mean(0))<140]
 targetProjected=[]
 for i in reversed(ids):
  z=J.get(str(i),G[i]);V=np.asarray(z['V']);U,Z=uv(V)
  for face in z['F']:
   for e0,e1 in zip(face,face[1:]+face[:1]):
    if min(Z[e0],Z[e1])<1:continue
    A,B=U[e0],U[e1]
    if max(A[0],B[0])<0 or min(A[0],B[0])>W or max(A[1],B[1])<0 or min(A[1],B[1])>h2:continue
    g.line([tuple(A),tuple(B)],fill='lime' if i==q['target'] else 'orange',width=3 if i==q['target'] else 1)
  if i==q['target']:
   ok=Z>1;x=U[ok]
   if len(x):
    g.text(tuple(np.clip(np.median(x,0),[2,2],[W-80,h2-25])),f'ID {i}',fill='lime',stroke_width=1,stroke_fill='black');targetProjected=x
 bx=t%4*W;by=t//4*H;im.paste(a,(bx,by));dr.text((bx+5,by+H-20),f"{q['id']} T{q['target']} | provider pose only",fill='white')
 result.append({'target':q['target'],'imageId':q['id'],'cameraPositionWorldM':O.tolist(),'focalPixels':f,'targetBoundsPhotoPx':np.array(targetProjected).min(0).tolist()+np.array(targetProjected).max(0).tolist() if len(targetProjected) else []})
im.save(d/'provider-pose-overlay-1216-private.jpg',quality=93);(d/'provider-pose-overlay-1216-private.json').write_text(json.dumps(result,indent=2));print('projected',len(result))
