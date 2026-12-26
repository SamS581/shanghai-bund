"""Verify actual current construction shape and close Mapillary camera
alignment against existing source-contained Lot91 radial profile.
Adjacent-day Nov21 structural evidence only; training images and one
whole photo reserve; no geometry or source-color fit yet."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-day-1294';Q=json.load(open(d/'manifest-private.json'));b=p/'lot91-1227';r=json.load(open(b/'profile-1231-public.json'));a=json.load(open(b/'atlas-1233/atlas-1233-public.json'));cx,cz=r['centerXZ'];lev=a['profileY'];rad=a['profileRadii'];rows=[];proof=Image.new('RGB',(1500,400*2),'#222');th=np.linspace(0,2*np.pi,32,endpoint=False)
for j,q in enumerate(Q):
 m=q['metadata'];lon,lat=m['computed_geometry']['coordinates'];C=np.array([(lon-121.48613468)*95183.2,m.get('computed_altitude',1.6),(31.23969986-lat)*111324.7]);rot=cv2.Rodrigues(np.array(m['computed_rotation']))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);f,k1,k2=m['camera_parameters'];im=Image.open(d/q['file']).convert('RGB');im.thumbnail((500,375));W,H=im.size;g=ImageDraw.Draw(im);rings=[]
 for i,(h,s) in enumerate(zip(lev,rad)):
  P=np.stack([cx+s*np.cos(th),np.full(len(th),h),cz+s*np.sin(th)],-1);Z=(P-C)@rot.T;u=Z[:,:2]/np.maximum(Z[:,2,None],.1);s2=(u*u).sum(-1);u*=1+(k1*s2+k2*s2*s2)[:,None];u=u*f*W+[W/2,H/2];rings.append(u)
  pp=[tuple(x) for x in list(u)+[u[0]] if np.max(abs(x))<5000]
  if len(pp)>1:g.line(pp,fill='lime' if i in [0,7] else 'orange',width=1)
  v=u.mean(0)
  if 0<v[0]<W and 0<v[1]<H:g.text(tuple(v),str(round(h))+'m',fill='white')
 for k in range(0,len(th),4):
  pp=[tuple(u[k]) for u in rings if np.max(abs(u[k]))<5000]
  if len(pp)>1:g.line(pp,fill='cyan',width=1)
 rows.append({'id':q['id'],'role':q['role'],'cameraWorldM':C.tolist(),'R':rot.tolist(),'cameraParameters':m['camera_parameters'],'size':[m['width'],m['height']]});x=j%3*500;y=j//3*400;proof.paste(im,(x,y));ImageDraw.Draw(proof).text((x+4,y+378),q['id']+' '+q['role'],fill='white')
proof.save(d/'lot91-projection-audit-1296-private.jpg',quality=94);(d/'lot91-views-1296-private.json').write_text(json.dumps(rows,indent=2))
