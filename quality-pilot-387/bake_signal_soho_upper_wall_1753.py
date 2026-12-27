"""Private texture atlas on a single fixed source-constrained Bund SOHO wall.
Training rows 62,64,68 only; physical roof marks are the previous training
fit, not global holdouts. No photo derivatives in public commits."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-bund-soho-context-candidate';O=J/'signal-soho-upper-wall-1753';O.mkdir(exist_ok=True)
audit=json.load(open(A/'aggregate-audit.json'));fit=audit['conditional_fit'];Q=np.asarray(fit['fitted_polygon_xz']);roof=audit['base_grade_m']+fit['height_m'];Cdata=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=Cdata['C'],Cdata['R'];camlist=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));fw=np.array(fit['camera_px']['forward_xyz']);ri=np.cross(fw,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,fw)
e=Q[1]-Q[0];L=np.linalg.norm(e);u=e/L;n=(Q[0]+Q[1])/2-Q.mean(0);n-=u*(u@n);n/=np.linalg.norm(n)
# Bounded upper visible area; use inset near roof and sides and stop well above the occluding lower wing.
width=L-1.10;x0=Q[0]+.55*u;x1=Q[1]-.55*u;top=roof-.55;bottom=roof-43.;W=200;H=180
uu,vv=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);XZ=x0+uu[...,None]*(x1-x0);Y=top+(bottom-top)*vv;P=np.stack([XZ[...,0],Y,XZ[...,1]],-1)
def project(P,i):
 q=P-C[i];dep=q@fw;return np.stack([500+580*(q@ri)/dep,325-580*(q@up)/dep],-1)
roofP=np.array([[Q[1,0],roof,Q[1,1]],[Q[0,0],roof,Q[0,1]]])
rows=[];samples=[]
for i in [62,64,68]:
 marks=np.array(audit['rows'][str(i)]['marked_px']);pred=project(roofP,i)
 # source-specific small similarity alignment using only two source training roof marks
 a=complex(*(pred[1]-pred[0]));b=complex(*(marks[1]-marks[0]));scale=b/a
 xy=project(P,i);zz=(xy[...,0]-pred[0,0])+1j*(xy[...,1]-pred[0,1]);zz=zz*scale+complex(*marks[0]);xy=np.stack([zz.real,zz.imag],-1)
 ray=fw+((xy[...,0]-500)/580)[...,None]*ri-((xy[...,1]-325)/580)[...,None]*up;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];theta=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{camlist[i]['id']}.jpg").convert('RGB'));h,w=im.shape[:2];x=theta/(2*np.pi)*w-.5;y=(.5-el/np.pi)*h-.5
 rgb=np.stack([map_coordinates(im[:,:,j].astype(np.float32),(y,x),order=1,mode='wrap')for j in range(3)],-1);samples.append(rgb)
 rows.append({'trainRow':i,'scale':abs(scale),'angleDeg':np.angle(scale,deg=True),'sourceNativeSize':[w,h],'roofOffsetsPx':(marks-pred).tolist(),'sourceQuadBoundsPx':[xy.min((0,1)).tolist(),xy.max((0,1)).tolist()]})
arr=np.stack(samples);med=np.median(arr,axis=0);de=np.sqrt(((arr-med[None])**2).mean(-1));support=(de<27).sum(0);spread=np.max(de,axis=0)
# Require all three close to median, otherwise retain underlying physical material. Soft feather edges 0.55m
alpha=(support==3).astype(float);alpha*=np.clip(np.minimum.reduce([xx for xx in [(uu*width),(1-uu)*width,(vv*(top-bottom)),(1-vv)*(top-bottom)]])/.55,0,1)
# Smooth tiny cross-support mask holes without inventing additional coverage
from scipy.ndimage import gaussian_filter
alpha*=gaussian_filter(alpha,.7)
rgba=np.concatenate([np.clip(med,0,255),255*alpha[...,None]],-1).astype('uint8');Image.fromarray(rgba).save(O/'soho-upper-wall-private.png');Image.fromarray(med.clip(0,255).astype('uint8')).save(O/'soho-upper-wall-median-private.png')
Pquad=np.array([[x0[0],bottom,x0[1]],[x1[0],bottom,x1[1]],[x1[0],top,x1[1]],[x0[0],top,x0[1]]]);Pquad[:,[0,2]]+=n*.46
r={'limits':'One bounded upper front wall only, three source training photographs sampled at native resolution on fixed physical plane. Per-training-roof similarity correction compensates residual registration, not exact facade depth. All three source colors must agree within 27 encoded RGB RMS levels; weak texels fall back to physical material. Not a complete tower texture, observed upper façade only. No global held-out colors used.','rows':rows,'quadWorldXYZ':Pquad.tolist(),'roofY':roof,'bottomY':bottom,'size':[W,H],'supportedTexels':int((support==3).sum()),'totalTexels':W*H,'medianCrossSourceRMS':float(np.median(de)),'medianRGB':np.median(med,axis=(0,1)).tolist()}
(O/'upper-wall-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
