"""Observed 2026 green copper roof lighting, directly rectified from
the photographed east and north triangular roof facets. The three
visible source corners define a local affine texture approximation; no
global pose or unobserved topology is inferred from this image."""
from pathlib import Path
import cv2,json,numpy as np
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'night-new-960'
D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM'])
a=P('peaceEastRoofSouthCorner');b=P('peaceEastRoofNorthCorner');c=P('peaceLanternBaseRoofPeak');t=b-a;t[1]=0;t/=np.linalg.norm(t);n=np.array([-t[2],0,t[0]]);depth=2*abs(np.dot(c-(a+b)/2,n));bn=b-n*depth
im=np.array(Image.open(d/'dvtor-2026-4.jpg').convert('RGB'));h,w=im.shape[:2];scale=np.array([w/1800,h/1316]);reports={}
for name,A,B,X,pa,pb,pc in [('east',a,b,c,[314,535],[450,520],[438,334]),('north',b,bn,c,[450,520],[550,533],[438,334])]:
 pa,pb,pc=np.asarray(pa),np.asarray(pb),np.asarray(pc)
 U,V=np.meshgrid(np.linspace(0,1,600),np.linspace(1,0,800));uv=(pa+U[...,None]*(pb-pa)+V[...,None]*(pc-(pa+pb)/2))*scale
 domain=(U>=V*.5)&(U<=1-V*.5);alpha=np.minimum(cv2.distanceTransform(domain.astype('u1'),cv2.DIST_L2,3)/4,1.)
 col=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT)
 out=np.dstack([col,(alpha*255).astype('u1')]);out[~domain]=0
 path=d/f'peace-{name}-963-rgba.png';Image.fromarray(out).save(path)
 reports[name]={'southCorner':A.tolist(),'northCorner':B.tolist(),'peak':X.tolist(),'texture':str(path),'sourceTriangle1800':[pa.tolist(),pb.tolist(),pc.tolist()],'supportedResampledTexels':int(domain.sum())}
(d/'peace-roof-963-public.json').write_text(json.dumps({'faces':reports,'limits':'Three manually identified source corners, affine triangle texture approximation. North modeled rear/edge inferred from prior roof center and span. Actual 2026 radiance not absolute illumination; validate in rendered scene.'},indent=2));print({k:v['supportedResampledTexels'] for k,v in reports.items()})
