"""Native-source private atlas on the measured visible front wall of the lower SOHO wing."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-bund-soho-context-candidate';O=J/'signal-soho-wing-1756';ag=json.load(open(A/'aggregate-audit.json'));d=json.load(open(O/'wing-height-fit-public.json'));P=np.array(d['conditional_fit']['fitted_polygon_xz']);roof=d['conditional_fit']['roofY'];cdata=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=cdata['C'],cdata['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));fw=np.array(ag['conditional_fit']['camera_px']['forward_xyz']);ri=np.cross(fw,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,fw)
# Camera-facing edge 3 to 0: outward toward source camera from same mapped footprint.
a,b=P[3],P[0];e=b-a;L=np.linalg.norm(e);u=e/L;n=(a+b)/2-P.mean(0);n-=u*(u@n);n/=np.linalg.norm(n);assert n@(C[62,[0,2]]-(a+b)/2)>0
W,H=240,105;top=roof-.4;bottom=roof-26.;aa=a+.4*u;bb=b-.4*u;uu,vv=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);xz=aa+uu[...,None]*(bb-aa);y=top+(bottom-top)*vv;wp=np.stack([xz[...,0],y,xz[...,1]],-1)
# Conservative visible wing polygons in the actual 260x345 training projections. No sky, tree or historic roof.
polys={62:[(129,216),(208,216),(202,226),(190,235),(175,241),(165,259),(133,261)],64:[(120,212),(202,212),(185,222),(167,229),(157,242),(148,257),(121,260)],68:[(120,207),(187,207),(187,218),(174,227),(161,239),(153,248),(120,250)]}
samples=[];valid=[];rows=[]
for i in [62,64,68]:
 p=wp-C[i];de=p@fw;xy=np.stack([500+580*(p@ri)/de-380,325-580*(p@up)/de],-1);obs=next(x for x in d['rows']if x['i']==i);xy[...,1]+=obs['markLocalXY'][1]-obs['predictedY']
 mask=Image.new('L',(260,345));ImageDraw.Draw(mask).polygon(polys[i],fill=1);mk=binary_erosion(np.asarray(mask)>0,iterations=1)
 x=xy[...,0];y=xy[...,1];val=(x>=0)&(x<259)&(y>=0)&(y<344);val&=map_coordinates(mk.astype(np.uint8),(np.clip(y,0,344),np.clip(x,0,259)),order=0)>0
 ray=fw+((x+380-500)/580)[...,None]*ri-((y-325)/580)[...,None]*up;ray/=np.linalg.norm(ray,axis=-1,keepdims=True);loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];xx=th/(2*np.pi)*ww-.5;yy=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k].astype('f4'),(yy,xx),order=1,mode='wrap')for k in range(3)],-1);samples.append(rgb);valid.append(val);rows.append({'trainRow':i,'validTexels':int(val.sum()),'nativeSize':[ww,hh],'maskPolygonLocal':polys[i]})
S=np.stack(samples);V=np.stack(valid);med=np.nanmedian(np.where(V[...,None],S,np.nan),axis=0);med=np.nan_to_num(med);err=np.sqrt(((S-med[None])**2).mean(-1));sup=(V&(err<28)).sum(0);mask=sup>=2;alpha=mask.astype(float)*gaussian_filter(mask.astype(float),.7);alpha*=np.clip(np.minimum.reduce([uu*L,(1-uu)*L,vv*(top-bottom),(1-vv)*(top-bottom)])/.5,0,1);rgba=np.concatenate([med.clip(0,255),alpha[...,None]*255],-1).astype('uint8');Image.fromarray(rgba).save(O/'wing-front-wall-private.png')
q=np.array([[aa[0],bottom,aa[1]],[bb[0],bottom,bb[1]],[bb[0],top,bb[1]],[aa[0],top,aa[1]]]);q[:,[0,2]]+=n*.40
rep={'limits':'Native training source masks and fixed mapped front plane. At least two corroborating colors within 28 encoded RGB RMS, weak regions fall back to physical materials. No global or local holdout colors. Partial visible upper wall only.','rows':rows,'supportedTexels':int(mask.sum()),'totalTexels':W*H,'worldQuadXYZ':q.tolist(),'frontEdgeIndices':[3,0]}
(O/'wing-atlas-public.json').write_text(json.dumps(rep,indent=2));print(rep)
