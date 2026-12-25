"""Native fixed texture for the existing 887 upper tower. Failed plane
optimization is explicitly not used. Use multiple source-only masked views
and apply only near the existing modeled façade orientation. No geometry claim."""
from pathlib import Path
import cv2,json,numpy as np
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387');d=p/'bund-center-neighbor-952'
F=json.load(open(p/'bund-center-871/neighbor-fit-886-public.json'));T=F['tracks'];C=np.array(T['frontCornerUpperGlass']['worldM']);C0=C[[0,2]]
N=np.array([.23,.973]);N/=np.linalg.norm(N);W=np.array([-N[1],N[0]])
P={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
# Exclude source 220 and whole-photo holdouts; geometric masks are conservative.
front={160:[(490,345),(574,337),(575,394),(569,535),(490,521)],175:[(487,345),(574,337),(574,395),(570,536),(487,527)],183:[(486,344),(574,336),(574,395),(570,537),(486,526)],199:[(481,343),(574,334),(574,395),(570,537),(480,530)],235:[(479,342),(574,334),(571,425),(481,435)],245:[(478,342),(574,333),(571,426),(480,431)],260:[(478,342),(573,331),(570,386),(536,393),(514,407),(480,426)],275:[(477,340),(573,332),(570,475),(476,475)],292:[(475,339),(573,330),(570,479),(475,479)]}
side={160:[(578,360),(610,373),(617,412),(613,516),(579,531)],175:[(578,359),(610,372),(617,413),(613,522),(578,536)],183:[(578,358),(610,371),(616,411),(613,525),(577,535)],199:[(578,356),(610,370),(615,411),(612,524),(577,536)]}
report={'cornerXZ':C0.tolist(),'frontAxisXZ':N.tolist(),'sideAxisXZ':W.tolist(),'frontLengthM':18.,'sideLengthM':16.,'planes':{},'failedPlaneUpdateExcluded':True,'primarySourceKey':199,'limits':'Exact current approximate 887 geometry anchor and dimensions, not newly measured planes. Native static radiance where at least two training views agree; unsupported surfaces remain physical. No held-out colors used.'}
for name,axis,L,polys in [('front',N,18.,front),('side',W,16.,side)]:
 width=int(L*40);height=960;bottom,top=51.55,75.55
 u,v=np.meshgrid(np.linspace(0,L,width),np.linspace(top,bottom,height));xz=C0+u[...,None]*axis;X=np.stack([xz[...,0],v,xz[...,1]],-1)
 rgb=[];ok=[]
 for k,poly in polys.items():
  q=P[k];z=poses[q['sourceId']];assert z['role']=='train';rv=X-np.array(q['cameraWorldM']);cc=rv@np.array(q['rotationWorldToCamera']).T;px=cc[...,:2]/np.maximum(cc[...,2:],.01)*q['focalPx']+np.array(q['imageSize'])/2-.5
  mask=np.zeros((q['imageSize'][1],q['imageSize'][0]),'u1');cv2.fillPoly(mask,[np.asarray(poly,'i4')],255);mask=cv2.erode(mask,np.ones((5,5),'u1'));valid=cv2.remap(mask,px[...,0].astype('f4'),px[...,1].astype('f4'),cv2.INTER_NEAREST)>0
  ray=X-np.array(z['cameraLocalM']);dist=np.linalg.norm(ray,axis=-1);r=ray@np.array(z['rotationCameraToWorld']);lon=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);lat=.5-np.arcsin(np.clip(r[...,1]/dist,-1,1))/np.pi
  im=np.asarray(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));h,w=im.shape[:2];col=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP);rgb.append(col);ok.append(valid)
 A=np.stack(rgb).astype('f4');V=np.stack(ok);n=V.sum(0);score=np.zeros(V.shape,'f4');agree=np.zeros(V.shape,'u1')
 for i in range(len(polys)):
  for j in range(len(polys)):
   if i==j:continue
   diff=np.abs(A[i]-A[j]).mean(-1)
   score[i]+=np.minimum(diff,70)*V[j];agree[i]+=(diff<33)&V[j]
  score[i]/=np.maximum(n-1,1);score[i]+=i*.25;score[i,~V[i]]=1e6
 # A coherent primary source preserves actual edges rather than a pixelwise
 # medoid mosaic. For unsupported texels fall back to physical material.
 primary=list(polys).index(199);idx=np.full(n.shape,primary,'i4');out=np.take_along_axis(A,idx[None,...,None],axis=0)[0].astype('u1');co=np.take_along_axis(agree,idx[None],axis=0)[0];valid=(n>=2)&(co>=1)&V[primary];alpha=np.minimum(cv2.distanceTransform(valid.astype('u1'),cv2.DIST_L2,3)*.25,1.)
 out[~valid]=0
 Image.fromarray(np.dstack([out,(alpha*255).astype('u1')])).save(d/f'neighbor-{name}-956-primary.png')
 report['planes'][name]={'extentAlongHeightM':[0,L,bottom,top],'corroboratedPixels':int(valid.sum()),'corroboratedCoverage':float(valid.mean()),'sourceKeys':list(polys)}
(d/'neighbor-atlases-956-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
