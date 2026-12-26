"""Fit the 2023 CC BY-SA aerial ring reference to mapped/published metric
diameter. Manually picked approximate boundaries on a 1000px-width
preview, independent reserved picks. Circular feature alone cannot resolve
absolute yaw/position: use Pearl Tower geographic bearing prior."""
import numpy as np,json,math
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from pathlib import Path
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-ring-aerial-fit-1521';D.mkdir(exist_ok=True);R=P/'licensed-reference-1518/pearl_ring_aerial_2023.jpg'
# Outer and inner actual visible deck edges in 1000x667 reference preview.
outer=np.array([[500,247],[350,259],[400,251],[600,255],[650,262],[700,277],[750,301],[795,337],[824,380],[821,410],[800,447],[750,486],[700,505],[650,517],[600,524],[550,527],[500,529],[450,528],[400,523],[350,515],[300,502],[250,477],[200,435],[177,392],[186,365],[220,329],[265,297],[310,272]],float)
inner=np.array([[500,262],[400,269],[350,280],[300,298],[252,328],[225,359],[222,381],[230,412],[252,439],[300,462],[350,480],[400,489],[450,494],[500,495],[550,493],[600,490],[650,481],[700,465],[750,430],[775,391],[771,370],[756,340],[724,312],[683,290],[642,275],[587,267]],float)
C=np.array([945.97365637,4.47,-50.30408719]);axis=np.array([869.0564768,-244.6201209]);direction=(axis-C[[0,2]])/np.linalg.norm(axis-C[[0,2]]);r0=np.linalg.norm(axis-C[[0,2]])
a=np.linspace(0,2*np.pi,1440,endpoint=False)
def points(radius):return C+np.stack([radius*np.cos(a),np.zeros_like(a),radius*np.sin(a)],1)
W,H=1000,1000*6336/9504;F0=W*35/35.7;rr=[58.75+9.7/2,58.75-9.7/2];pts=[points(r)for r in rr];obs=[outer,inner]
train=[np.arange(len(x))%4!=1 for x in obs]
# x = camera radial delta around published Pearl axis, height, yaw/pitch
# offset to center, roll, focal scale, principal vertical shift. Radius
# and source EXIF fix most scale; bounded principal shifts acknowledge lens.
def proj(x,P):
 dr,cy,dyaw,dpitch,roll,fscale,shifty=x;C0=np.array([C[0]+direction[0]*(r0+dr),cy,C[2]+direction[1]*(r0+dr)]);v=C-C0;theta=math.atan2(v[0],-v[2])+dyaw;phi=math.atan2(v[1],np.linalg.norm(v[[0,2]]))+dpitch;fw=np.array([math.sin(theta)*math.cos(phi),math.sin(phi),-math.cos(theta)*math.cos(phi)]);right=np.array([math.cos(theta),0.,math.sin(theta)]);up=np.cross(right,fw);right,up=right*math.cos(roll)+up*math.sin(roll),up*math.cos(roll)-right*math.sin(roll);V=P-C0;dep=V@fw;return np.stack([W/2+F0*fscale*(V@right)/dep,H/2+shifty-F0*fscale*(V@up)/dep],1),C0,fw
def err(x,mask):
 out=[]
 for P,Q,M in zip(pts,obs,mask):
  uv,*_=proj(x,P);dist,_=cKDTree(uv).query(Q[M]);out.extend(dist)
 return np.array(out)
def obj(x):return np.r_[err(x,train),x[5]*0 if False else (x[5]-1)*18,x[6]*.06,x[0]*.025]
b=([-30,65,-.18,-.18,-.12,.92,-35],[30,285,.18,.18,.12,1.08,35]);x0=[0,95,0,-.04,0,1.,0]
fit=least_squares(obj,x0,bounds=b,loss='soft_l1',f_scale=2.5,max_nfev=250,diff_step=2e-4);x=fit.x;uv,C0,fw=proj(x,pts[0]);te=err(x,train);re=err(x,[~m for m in train]);rep={'image':'https://commons.wikimedia.org/wiki/File:明珠环.jpg','author':'Lt2818','license':'CC BY-SA 4.0','sourceTime':'2023-09-17 14:14:34','cameraSourceFocalMm':35,'previewWidthPx':1000,'mappedCenterXYZ':C.tolist(),'publishedOuterRadiusM':rr[0],'publishedInnerRadiusM':rr[1],'cameraCandidateXYZ':C0.tolist(),'cameraForwardCandidate':fw.tolist(),'cameraHeightAboveDeckM':float(C0[1]-C[1]),'parameters':x.tolist(),'trainingPicks':int(len(te)),'reservedPicks':int(len(re)),'trainMedianPx':float(np.median(te)),'reserveMedianPx':float(np.median(re)),'reserveP90Px':float(np.quantile(re,.9)),'success':bool(fit.success),'limits':'Manually approximated visible edges, silhouette fit only; not unique world pose, no absolute yaw/altitude claim. Ring radius and map geography fixed; camera constrained to near Pearl axis bearing. Use only as structural check; current 2026 details differ.'}
(D/'ring-aerial-fit-1521-public.json').write_text(json.dumps(rep,indent=2))
im=Image.open(R).convert('RGB');im=im.resize((1000,667));d=ImageDraw.Draw(im)
for P,Q,M in zip(pts,obs,train):
 uv,*_=proj(x,P);d.line([tuple(v)for v in uv],fill='#25ef90',width=2)
 for k,(u,v)in enumerate(Q):
  color='#ffb703' if M[k]else '#ff477e';d.ellipse((u-3,v-3,u+3,v+3),outline=color,width=2)
d.rectangle((0,0,1000,30),fill='#151921');d.text((8,8),f'Metric ring fit (green); training (orange), reserved (pink) | reserve median {rep["reserveMedianPx"]:.2f}px',fill='white')
im.save(D/'ring-aerial-fit-1521-private.jpg',quality=92);print(rep,flush=True)
