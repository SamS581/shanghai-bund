"""Native panorama perspective cuts aimed at the two historic front walls.
Separate source cameras 49/50/51/54/55/56 are training; 52/53 are reserves.
No texture or model change."""
from pathlib import Path
import cv2,numpy as np,json,collections
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cams=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());data=json.loads((R/'asia-club-wall-planes-private.json').read_text());G=collections.defaultdict(list)
for a in data:
 if a['visibleFacing']>=.55:G[a['material']].append(a)
w,h=1500,1125;f=1000.;K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5);rays=np.stack([(u-w/2)/f,(v-h/2)/f,np.ones_like(u)],-1)
out={};stats=[]
for g,(name,faces) in enumerate(G.items()):
 V=np.concatenate([a['verticesXYZ']for a in faces]);V=V[:,[0,2,1]].copy();V[:,2]*=-1;center=V.mean(0);frames={}
 for i in [49,50,51,54,55,56,52,53]:
  c=Q['C'][i];z=center-c;z/=np.linalg.norm(z);x=np.cross(z,np.array([0.,1.,0.]));x/=np.linalg.norm(x);y=np.cross(z,x);A=np.stack([x,y,z]);frames[str(i)]=A.tolist()
  dd=rays@A;dd/=np.linalg.norm(dd,axis=-1,keepdims=True);loc=dd@Q['R'][i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg"));assert im is not None
  xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);img=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);part='reserve'if i in [52,53]else'training';cv2.imwrite(str(R/f'asia-club-wall{g}-{part}{i}-private.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,95])
 out[str(g)]={'material':name,'vertices':V.tolist(),'frame':frames,'K':K.tolist()}
 stats.append({'wall':g,'trainingViews':6,'reserveViews':2,'resolution':[w,h]})
(R/'asia-club-training-camera-private.json').write_text(json.dumps(out,indent=2));(R/'asia-club-training-camera-public.json').write_text(json.dumps({'limits':'Native calibrated perspective source crops, source camera IDs and coordinates private.','walls':stats},indent=2))
print(stats,flush=True)
