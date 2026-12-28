"""Source-only native panoramic rectification of the striped annex wall.
Use actual fitted vertical plane, three separate training sources, manual
wall boundaries, and two-view color agreement. Leave unobserved and
inconsistent texels transparent; no source photos or texture on public GitHub."""
import cv2,numpy as np,json,itertools
from pathlib import Path
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');R=J/'signal-near-rail-1967';Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');V=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=V['C'],V['A'],V['K'];G=np.load(R/'northern-striped-annex-plane-tracks-private.npz');M=json.loads((R/'northern-striped-annex-landmark-marks-private.json').read_text());cam=json.loads((J/'west-full-feature-refine-1559/camera-list-1559-private.json').read_text());center=G['centerXZ'];U=-G['along'];N=G['normal'];u0,u1=-6.45,3.08;y0,y1=-3.25,3.70
# Axis in source coordinate system: left-to-right = -along; vertical up.
W,H=768,576;u,v=np.meshgrid(u0+(np.arange(W)+.5)/W*(u1-u0),y1-(np.arange(H)+.5)/H*(y1-y0));XZ=center+u[...,None]*U;P=np.stack([XZ[...,0],v,XZ[...,1]],-1)
polygons={int(i):v for i,v in json.loads((R/'northern-striped-annex-atlas-rois-private.json').read_text()).items()}
colors=[];valids=[]
for i,poly in polygons.items():
 rm=M[str(i)];uv0=np.array(poly)/rm['scale']+np.array(rm['crop'][:2]);mask=np.zeros((1125,1500),np.uint8);cv2.fillPoly(mask,[np.rint(uv0).astype(np.int32)],1)
 d=P-C[i];pr=d@A.T;uv=pr[...,:2]/pr[...,2,None]*K[0,0]+K[:2,2];x,y=uv.transpose(2,0,1);ok=cv2.remap(mask,x.astype(np.float32),y.astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
 direction=d/np.linalg.norm(d,axis=-1,keepdims=True);loc=direction@Q['R'][i];theta=np.arctan2(-loc[...,0],loc[...,2]);e=np.arcsin(np.clip(loc[...,1],-1,1));im=cv2.imread(str(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg"));assert im is not None
 xx=((theta/(2*np.pi)+.5)*im.shape[1]-.5).astype(np.float32);yy=((.5-e/np.pi)*im.shape[0]-.5).astype(np.float32);sample=cv2.remap(im,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype(np.float32)/255.;colors.append(sample);valids.append(ok&(pr[...,2]>1))
colors=np.array(colors);valid=np.array(valids);agreement=np.zeros((H,W),np.uint8);sumc=np.zeros((H,W,3),np.float32)
# Choose best agreeing pair per texel, prefer triple corroboration where possible.
best=np.full((H,W),np.inf,np.float32);out=np.zeros((H,W,3),np.float32)
for i,j in itertools.combinations(range(3),2):
 delta=np.linalg.norm(colors[i]-colors[j],axis=-1);ok=valid[i]&valid[j]&(delta<.16)&(delta<best);best[ok]=delta[ok];out[ok]=(colors[i][ok]+colors[j][ok])*.5;agreement[ok]=2
tri=valid.all(0)&(np.linalg.norm(colors[0]-colors[1],axis=-1)<.16)&(np.linalg.norm(colors[0]-colors[2],axis=-1)<.16)&(np.linalg.norm(colors[1]-colors[2],axis=-1)<.16);out[tri]=np.median(colors[:,tri],axis=0);agreement[tri]=3
# Reject obvious warm-green branches only when unsupported as wall pixels:
# source façade white/red stripes, orange lit windows, not green vegetation.
r,g,b=out.transpose(2,0,1);green=(g>r*1.14)&(g>b*1.2)&(g-b>.065);agreement[green]=0
ok=agreement>=2;alpha=gaussian_filter(ok.astype(np.float32),.8);alpha[~ok]=0
rgba=np.dstack([out,alpha]);cv2.imwrite(str(R/'northern-striped-annex-native-rectified-private.png'),np.rint(rgba[..., [2,1,0,3]]*255).astype(np.uint8));np.savez_compressed(R/'northern-striped-annex-native-atlas-plane-private.npz',centerXZ=center,uDirection=U,normal=N,u0=u0,u1=u1,y0=y0,y1=y1,agreement=agreement)
pub={'limits':'Three separate training native panoramas, 2+ agreeing colors on fitted source wall plane; transparent missing/occlusion areas, no held-out texture. This is source appearance under capture lighting, not measured albedo.','atlasSize':[W,H],'wallWidthM':u1-u0,'wallHeightM':y1-y0,'twoPlusAgreementPixels':int(ok.sum()),'threeAgreementPixels':int(tri.sum()),'coverageFraction':float(ok.mean())}
(R/'northern-striped-annex-native-atlas-public.json').write_text(json.dumps(pub,indent=2));print(pub)
