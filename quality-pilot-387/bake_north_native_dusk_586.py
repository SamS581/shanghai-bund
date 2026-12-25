"""Metric plane texture baking from original 7680x3840 native training only.
Three independently positioned crop masks exclude trees and side planes.
Direct spherical sampling retains available native detail without crop
downsampling. Multi-view agreement gates actual radiance; no infill."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageOps
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'north-native-dusk-586';out.mkdir(exist_ok=True);D=json.load(open(p/'north-landmarks-575/landmarks-fit-private.json'));P=lambda k:np.array(D[k]['worldM'])
Q={q['key']:q for q in json.load(open(p/'north-landmarks-575b/manifest.json'))['sources']}
poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'}
def bake(name,a,b,offset,v0,v1,polys):
 t=b-a;t[1]=0;L=np.linalg.norm(t);t/=L;n=np.array([-t[2],0,t[0]])
 if n[0]<0:n=-n
 O=a+n*offset;O[1]=0;u0,u1=.25,L-.25;U,V=np.meshgrid(np.linspace(u0,u1,round((u1-u0)*36)),np.linspace(v1,v0,round((v1-v0)*36)));X=O+U[:,:,None]*t+V[:,:,None]*[0,1,0];views=[];weights=[]
 for z,poly in polys.items():
  q=Q[f'view-{z}'];r=poses[q['photo']];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);W,H=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[W,H,W,H];Y=(X-C)@R.T;u=(Y[:,:,0]/Y[:,:,2]*fx+cx-.5).astype('f4');v=(Y[:,:,1]/Y[:,:,2]*fy+cy-.5).astype('f4')
  mask=np.zeros((H,W),'u1');cv2.fillPoly(mask,[np.array(poly,'i4')],255);dist=cv2.distanceTransform(mask,cv2.DIST_L2,3);alpha=cv2.remap(np.clip(dist/5,0,1),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  im=np.array(Image.open(Path('native-route-train')/(r['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];local=(X-C)@np.array(r['rotationCameraToWorld']);norm=np.linalg.norm(local,axis=-1);us=(np.arctan2(local[...,0],-local[...,2])%(2*np.pi))/(2*np.pi)*w-.5;vs=(.5-np.arcsin(np.clip(local[...,1]/norm,-1,1))/np.pi)*h-.5
  rgb=cv2.remap(im,us.astype('f4'),vs.astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)/255.
  views.append(rgb);weights.append(alpha)
 # sample multiview color agreement using pair differences. Average only views
 # corroborated by another; singly seen texels get zero.
 V0=np.stack(views);W0=np.stack(weights);support=np.zeros_like(W0)
 for i in range(len(views)):
  for j in range(i+1,len(views)):
   dif=np.max(abs(V0[i]-V0[j]),axis=-1);w=np.minimum(W0[i],W0[j])*np.exp(-(dif/.14)**2);support[i]=np.maximum(support[i],w);support[j]=np.maximum(support[j],w)
 # Choose a predeclared single sharper source wherever corroborated, rather
 # than averaging shifted ornaments and glowing windows. Fall back only
 # if its support/visibility fails.
 best=np.argmax(support*np.array([1.35,1.12,1.0])[:,None,None],axis=0)
 best=np.where(support[0]>.22,0,best);rgb=np.take_along_axis(V0,best[None,:,:,None],axis=0)[0];alpha=np.clip(support.sum(0)/1.5,0,1);im=np.dstack([np.clip(rgb*255,0,255).astype('u1'),np.round(alpha*255).astype('u1')]);Image.fromarray(im).save(out/(name+'-rgba.png'))
 return dict(name=name,texture=str(out/(name+'-rgba.png')),originWorldM=O.tolist(),axisWorld=t.tolist(),normalWorld=n.tolist(),uBounds=[u0,u1],vBounds=[v0,v1],multiViewSupportedTexels=int((alpha>.15).sum()),totalTexels=int(alpha.size),trainViewCount=len(polys),sourceMaskCropPolygons=polys)
a=P('bankChinaEastRoofSouthCorner');b=P('bankChinaEastRoofNorthCorner');w=P('bankChinaEastCenterTopWindow');t=b-a;t[1]=0;t/=np.linalg.norm(t);n=np.array([-t[2],0,t[0]]);off=float(np.dot(w-a,n))
bank=bake('bank-east-upper-dusk',a,b,off,29,59.25,{-135:[(813,465),(895,475),(898,620),(817,615)],-115:[(915,472),(987,484),(991,645),(914,639)],-95:[(988,491),(1053,501),(1055,655),(990,650)]})
a=P('peaceEastRoofSouthCorner');b=P('peaceEastRoofNorthCorner');peace=bake('peace-east-upper-stone-dusk',a,b,-.35,36,47.7,{-135:[(628,500),(686,510),(696,551),(620,542)],-115:[(748,513),(807,524),(817,567),(741,556)],-95:[(835,523),(879,531),(891,570),(826,562)]})
rep={'bank':bank,'peace':peace,'limits':'Direct native spherical sampling, one predeclared sharp image per supported texel, consistent alternate only where needed, two independent support gate, no hole fill. Depth/ornament not separately measured. Evaluate actual rendered withheld photos; candidate only.'};(out/'bake-report-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
