"""Generate additional calibrated public-survey crops on the same geographic
scene basis, training and reserve predeclared. Existing cropped photographs
are not altered. Additional reserve frames are not used in camera or roof fit.
Camera anchor is the independently established Magnolia silhouette."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R']
cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));fit=json.load(open(R/'northern-context-wide-roof-fit-private.json'));target=np.asarray(fit['front']).mean(0)[[0,2,1]]*[1,1,-1]
W,H=1500,600;f=1230.;old={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};rows=[46,48,50,54,56,59,62,64,68,70,74,76,80,82,84,86];reserve={48,62,76,86};cal=[]
u,v=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5);camray=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1)
for i in rows:
 z=target-C[i];z[1]=0;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);theta=np.deg2rad(22);z=z*np.cos(theta)-right*np.sin(theta);z[1]=-.0;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1);a=np.floor(x).astype(int);b=np.floor(y).astype(int);dx=x-a;dy=y-b;a1=(a+1)%ww;a%=ww;b1=np.minimum(b+1,hh-1);k=im[b,a]*(1-dx)[...,None]*(1-dy)[...,None]+im[b1,a]*(1-dx)[...,None]*dy[...,None]+im[b,a1]*dx[...,None]*(1-dy)[...,None]+im[b1,a1]*dx[...,None]*dy[...,None]
 part='reserve' if i in reserve else 'training';crop=Image.fromarray(np.uint8(np.clip(np.round(k),0,255)));crop.save(R/f'northern-west-extended-{part}{i}-private.jpg',quality=96);cal.append(dict(row=i,part=part,cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],prefix='northern-west-extended'));print(i,part,flush=True)
for q in old.values():q['prefix']='northern-missing-skyline'
allq=sorted(list(old.values())+cal,key=lambda x:x['row'])
(R/'northern-west-extended-camera-private.json').write_text(json.dumps(allq,indent=2))
# Contact sheet uses same fixed unwarped crop for all views; actual images,
# no synthetic panorama. For local private visual quality review.
out=Image.new('RGB',(800,24*112),'#222');d=ImageDraw.Draw(out)
for j,q in enumerate(allq):
 i=q['row'];im=Image.open(R/f"{q['prefix']}-{q['part']}{i}-private.jpg").crop((250,100,650,265)).resize((400,100));out.paste(im,(j%2*400,j//2*112+12));d.text((j%2*400+5,j//2*112),f"{i} {q['part']}",fill='white')
out=out.crop((0,0,800,((len(allq)+1)//2)*112));out.save(R/'northern-west-extended-contact-private.jpg',quality=93)
