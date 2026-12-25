"""Calibrated frozen train source crops for mapped road audit. No heldout
colors and no exact dynamic vehicle or license-plate identity reconstruction.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
p=Path('quality-pilot-387');out=p/'road-route-812';M=json.load(open(out/'mapped-812-private.json'));tr=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
W=H=720;f=.5/np.tan(np.deg2rad(43));yy,xx=np.mgrid[:H,:W];v=np.stack([(xx+.5-W*.5)/(W*f),(yy+.5-H*.5)/(H*f),np.ones((H,W))],-1);v/=np.linalg.norm(v,axis=-1,keepdims=True);rows=[]
stations=[-235,-205,-180,-150,-120,-90,-60,145,180,218,245]
for z in stations:
 q=min(tr,key=lambda q:abs(q['cameraLocalM'][2]-z));C=np.array(q['cameraLocalM']);a,b,y=min(M,key=lambda q:abs(q['station']-C[2]))['intervals'][0];target=np.array([(a+b)/2,y+2.5,C[2]]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);rc=v@R@np.array(q['rotationCameraToWorld']);u=(np.arctan2(rc[...,0],-rc[...,2])%(2*np.pi))/(2*np.pi);vv=.5-np.arcsin(np.clip(rc[...,1],-1,1))/np.pi
 im=Image.open(Path('native-route-train')/(q['id']+'.jpg')).convert('RGB');im.thumbnail((3840,1920));im=np.array(im);h,w=im.shape[:2];uv=[np.clip(vv*h-.5,0,h-1),(u*w-.5)%w]
 rgb=np.stack([map_coordinates(im[:,:,i],uv,order=1,mode='wrap') for i in range(3)],-1).astype('u1')
 key=f'road-{z}';Image.fromarray(rgb).save(out/(key+'-train-private.jpg'),quality=92)
 rows.append({'key':key,'id':q['id'],'role':'train','C':C.tolist(),'R':R.tolist(),'K':[f,f,.5,.5],'size':[W,H]})
canvas=Image.new('RGB',(1600,1200),'#18191a');d=ImageDraw.Draw(canvas)
for j,q in enumerate(rows):
 im=Image.open(out/(q['key']+'-train-private.jpg'));im=im.resize((400,400));x=(j%4)*400;y=(j//4)*400;canvas.paste(im,(x,y));d.text((x+9,y+9),q['key'],fill='white',stroke_width=1,stroke_fill='black')
canvas.save(out/'road-route-813-contact-private.jpg',quality=91);(out/'training-crops-813-private.json').write_text(json.dumps(rows,indent=2));print('813',len(rows),'source positions',flush=True)
