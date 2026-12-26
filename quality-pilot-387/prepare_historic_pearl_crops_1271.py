"""Native opposite-bank 21 November 2026 panoramas, provider poses and
actual source direction crops. 8 2017 source candidates and 2 complete whole-photo
reserves. No appearance fitting or geometry yet."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269');M=json.load(open(p/'manifest-private.json'));out=p/'pearl-1271';out.mkdir(exist_ok=True);rows=[]
W,H=1000,1000
for sector,T,F in [('pearl',np.array([883.4889,215.,-251.6993]),440.)]:
 Y,X=np.mgrid[:H,:W];rays=np.stack([(X+.5-W/2)/F,(Y+.5-H/2)/F,np.ones_like(X)],-1);grid=Image.new('RGB',(420*3,444*4),'#222');g=ImageDraw.Draw(grid);items=[]
 for i,q in enumerate(M):
  c=q['metadata'];lon,lat=c['computed_geometry']['coordinates'];alt=c.get('computed_altitude',1.6);C=np.array([(lon-121.48613468)*95183.2,alt,(31.23969986-lat)*111324.7]);rot=cv2.Rodrigues(np.asarray(c['computed_rotation'],'f8'))[0]@np.array([[1,0,0],[0,0,-1],[0,1,0]]);panoR=np.diag([1,-1,-1])@rot;fw=T-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);a=rays@R@panoR.T;a/=np.linalg.norm(a,axis=-1,keepdims=True);u=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi
  im=np.array(Image.open(p/q['file']).convert('RGB'));hh,ww=im.shape[:2];crop=cv2.remap(im,(u*ww-.5).astype('f4'),(v*hh-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);file=q['id']+'-'+sector+'-private.png';I=Image.fromarray(crop);I.save(out/file);I.thumbnail((420,420));xy=i%3*420,i//3*444;grid.paste(I,xy);g.text((xy[0]+4,xy[1]+422),f"{q['role']} {q['metadata']['sequence'][:5]} {q['id']}",fill='white');items.append({'id':q['id'],'role':q['role'],'sequence':q['metadata']['sequence'],'sector':sector,'C':C.tolist(),'R':R.tolist(),'F':F,'shape':[H,W],'file':file,'providerPanoRotation':panoR.tolist(),'altitudeProvided':bool('computed_altitude'in c)})
 grid.save(out/(sector+'-grid-private.jpg'),quality=93);rows+=items
(out/'views-private.json').write_text(json.dumps(rows,indent=2));print('crops',len(rows),flush=True)
