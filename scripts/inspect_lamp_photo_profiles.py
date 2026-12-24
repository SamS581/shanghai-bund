"""Inspect measured lamp heads from nearby training-only calibrated panoramas;
rectify to a tangent plane at the measured shade center. No people exported."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
poses=[p for p in json.load(open('capture/poses.json'))['poses'] if p['role']=='train']
rows=[]
for n in ['mapillary-route-lamps','mapillary-far-south-lamps','mapillary-next-south-lamps','mapillary-next-north-lamps','mapillary-490-south-lamps']:
 rows+=json.load(open('bund-progress/data/reconstruction/'+n+'.json'))['fixtures']
rows.sort(key=lambda r:r['centerWorldM'][2]);out=Path('lamp-profile-crops');out.mkdir(exist_ok=True);ss=192;s=Image.new('RGB',(8*ss,235*((len(rows)+7)//8)),(238,238,238));d=ImageDraw.Draw(s);meta=[]
for i,r in enumerate(rows):
 P=np.array(r['centerWorldM']);p=min(poses,key=lambda q:np.linalg.norm(np.array(q['cameraLocalM'])-P));id=p['id'];C=np.array(p['cameraLocalM']);Q=np.array(p['rotationCameraToWorld']);n=P-C;h=np.cross(n,[0,1,0]);h/=np.linalg.norm(h);up=np.array([0,1,0])
 x,y=np.meshgrid(np.linspace(-.75,.75,ss),np.linspace(.75,-.75,ss));world=P+x[...,None]*h+y[...,None]*up;ray=(world-C)@Q;norm=np.linalg.norm(ray,axis=-1)
 im=np.asarray(Image.open('full-originals/'+id+'.jpg'));u=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi)*im.shape[1]/(2*np.pi)-.5).astype(np.float32);v=((.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*im.shape[0]-.5).astype(np.float32);rgb=cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);fn=f'{i:02}-{id}.jpg';pic=Image.fromarray(rgb);pic.save(out/fn,quality=96);a=i%8*ss;b=i//8*235;s.paste(pic,(a,b));d.line((a+ss/2,b,a+ss/2,b+ss),fill='red',width=1);d.line((a,b+ss/2,a+ss,b+ss/2),fill='red',width=1);d.text((a+2,b+ss+2),f"{i} z{P[2]:.0f} d{np.linalg.norm(n):.1f}\nW{r['diameterEstimateM']:.2f} H{r['luminousHeightEstimateM']:.2f}",fill='black');meta.append({'index':i,'sourceId':id,'centerWorldM':P.tolist(),'distanceM':float(np.linalg.norm(n)),'crop':fn,'cropM':1.5})
s.save('lamp-profile-contact.jpg',quality=92);json.dump(meta,open(out/'manifest.json','w'),indent=2)
