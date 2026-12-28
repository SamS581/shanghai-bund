"""Private calibrated source views of fixed riverside dock scenery. No ferry
interaction or boarding implementation; source imagery remains private."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text())
audit=json.loads((R/'east-river-material-audit-private.json').read_text());o=next(x for x in audit['objects'] if 'adjacent private dock visual-only' in x['name']);P=np.mean(o['bounds'],axis=0);target=np.array([P[0],P[2]+3,-P[1]])
tr=[52,54,55,56,59,61,62,63];rv=[57,64,66];w,h=1200,800;f=1000.;u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);camray=np.stack([(u-w/2)/f,(v-h/2)/f,np.ones_like(u)],-1);cal=[]
panel=Image.new('RGB',(3*400,4*290),'#222');D=ImageDraw.Draw(panel)
for j,i in enumerate(sorted(tr+rv)):
 z=target-C[i];z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]);rays=camray@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
 l=rays@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.array(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=(theta/(2*np.pi)+.5)*ww-.5;y=np.clip((.5-e/np.pi)*hh-.5,0,hh-1)
 x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);dx=x-x0;dy=y-y0;x1=(x0+1)%ww;x0%=ww;y1=np.minimum(y0+1,hh-1)
 k=(im[y0,x0]*(1-dx)[...,None]*(1-dy)[...,None]+im[y1,x0]*(1-dx)[...,None]*dy[...,None]+im[y0,x1]*dx[...,None]*(1-dy)[...,None]+im[y1,x1]*dx[...,None]*dy[...,None])
 crop=Image.fromarray(np.clip(np.round(k),0,255).astype('uint8'),'RGB');part='training'if i in tr else'reserve';crop.save(R/f'fixed-dock-source-{part}{i}-private.jpg',quality=95);x=j%3*400;y=j//3*290;panel.paste(crop.resize((400,266),Image.Resampling.LANCZOS),(x,y+24));D.text((x+4,y+4),f'{i} {part}',fill='white');cal.append(dict(row=i,part=part,cameraFrame=A.tolist(),focalPx=f,principal=[w/2,h/2]))
(R/'fixed-dock-source-camera-private.json').write_text(json.dumps(cal,indent=2));panel.save(R/'fixed-dock-source-contact-private.jpg',quality=94)
