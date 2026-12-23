"""Hybrid 360 RGB-D preparation from licensed source panoramas.
Dense static stereo depth is observed; ground/sky priors and monocular
Depth Anything V2 relative estimates are explicitly not measured.
The human/near-object geometry is provisional; no inferred completion
is labeled genuine multi-view reconstruction."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort
from PIL import Image
from scipy.optimize import least_squares
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('dense',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);p.add_argument('--poses',type=Path,default=Path('data/reconstruction/mapillary-2026-refined.json'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(2); opts=ort.SessionOptions();opts.intra_op_num_threads=6
sess=ort.InferenceSession(str(a.model),opts,providers=['CPUExecutionProvider']);print('inputs',[(i.name,i.shape) for i in sess.get_inputs()],flush=True)
poses=json.load(open(a.poses))['poses']
W,H=1024,512;N=518;f=N/2/np.tan(np.radians(53))
u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);az=2*np.pi*u;el=(.5-v)*np.pi
def unit(az,el):
 return np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],axis=-1)
rays=unit(az,el)
xx,yy=np.meshgrid((np.arange(N)+.5-N/2)/f,-(np.arange(N)+.5-N/2)/f)
def project(x):
 az=np.arctan2(x[...,0],-x[...,2])%(2*np.pi);el=np.arcsin(np.clip(x[...,1],-1,1))
 return (az/(2*np.pi)*2048-.5).astype(np.float32),((.5-el/np.pi)*1024-.5).astype(np.float32)
def remap(im,x,y,mode=cv2.INTER_LINEAR):return cv2.remap(im,x.astype(np.float32),y.astype(np.float32),mode,borderMode=cv2.BORDER_WRAP)
rows=[]
for i,pose in enumerate(poses):
 rgb=np.array(Image.open(a.frames/(pose['id']+'.jpg')).convert('RGB'));R=np.array(pose['rotationCameraToWorld']);world=rays@R.T
 # The assumed deck level is 3.4 m; nominal camera altitude 6 m. No
 # independently validated plane height in these panoramas.
 eye=pose['cameraLocalM'][1]-3.4
 ginv=np.maximum(-world[...,1]/eye,1/1800)
 q=np.load(a.dense/f'dense-{i}.npz');md=np.zeros((H,W),np.float32);mask=np.zeros((H,W),bool)
 md[160:270,512:]=q['depth'];mask[160:270,512:]=q['valid']&(q['world'][...,1]>.2)
 # Train on observed depth in architecture masks plus a provisional set
 # of visually plausible downward ground points, not moving foreground.
 color=rgb[::2,::2].astype('float32')/255
 gray=color.mean(-1);sat=(color.max(-1)-color.min(-1))/np.maximum(color.max(-1),.01)
 ground=(world[...,1]<-.61)&(world[...,1]>-.94)&(gray>.22)&(gray<.82)&(sat<.27)
 sky=(world[...,1]>.45)&(color[...,2]>color[...,0]*.88)&(v<.35)
 # Broad, distant east skyline/riverside only; near rail and visitors below.
 east=(world[...,0]>.25)&(world[...,1]>-.012)&(world[...,1]<.40)
 anchors=np.where(mask,1/np.maximum(md,.1),np.where(ground,ginv,np.where(sky|east,1/900,0)))
 weight=np.where(mask,4.,np.where(ground,1.,np.where(sky|east,.7,0)))
 num=np.zeros((H,W));den=np.zeros((H,W));stats=[]
 for k in range(8):
  heading=k*np.pi/4;pitch=-.12;front=unit(np.array(heading),np.array(pitch))
  right=np.array([np.cos(heading),0,np.sin(heading)]);up=np.cross(right,front)
  face=front+xx[...,None]*right+yy[...,None]*up;face/=np.linalg.norm(face,axis=-1,keepdims=True)
  px,py=project(face)
  pic=remap(rgb,px,py);inp=((pic.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None]
  pred=sess.run(None,{sess.get_inputs()[0].name:inp})[0].squeeze()
  ax=px/2;ay=py/2;dot=face@front
  w=remap(weight.astype('float32'),ax,ay,cv2.INTER_NEAREST);target=remap(anchors.astype('float32'),ax,ay,cv2.INTER_NEAREST)/np.maximum(dot,.1)
  select=(w>0)&(np.abs(xx)<1.1)&(np.abs(yy)<1.1)
  x=pred[select][::3];y=target[select][::3];ww=w[select][::3]
  init=np.polyfit(x,y,1);fit=least_squares(lambda ab:(ab[0]*x+ab[1]-y)*np.sqrt(ww),[max(1e-8,init[0]),init[1]],bounds=([1e-8,-np.inf],[np.inf,np.inf]),loss='soft_l1',f_scale=.022)
  aa,bb=fit.x;forward=rays@front
  mx=rays@right/np.maximum(forward,.001)*f+N/2-.5;my=-(rays@up)/np.maximum(forward,.001)*f+N/2-.5
  inside=(forward>0)&(mx>=0)&(mx<N-1)&(my>=0)&(my<N-1)
  pred2=remap(pred,mx,my);inv=np.clip((aa*pred2+bb)*forward,1/1800,1/.4)
  ww2=np.where(inside,np.maximum(0,1-np.maximum(abs(mx-N/2),abs(my-N/2))/(N/2))**1.5,0)
  num+=ww2*inv;den+=ww2
  stats.append({'headingDeg':k*45,'scale':float(aa),'offset':float(bb),'anchorMedianInvM':float(np.median(abs(aa*x+bb-y))),'anchorCount':len(x)})
  print(i,k,stats[-1],flush=True)
 inv=np.divide(num,den,out=np.where(world[...,1]<0,ginv,1/1800).copy(),where=den>1e-8)
 # Constrain the near ground at steep downward angles, excluding areas
 # where neural prediction indicates a closer object. Maintain parallax.
 planeWeight=np.clip((-world[...,1]-.48)/.32,0,1);planeWeight*=np.where(inv>ginv*1.35,0,1)
 inv=inv*(1-planeWeight)+ginv*planeWeight
 # Physical priors for sky and opposite bank above water, not captured geometry.
 inv=np.where(sky,1/1800,inv);inv=np.where(east,1/900,inv)
 # Observed architectural depths replace all corresponding inferred values;
 # a tiny local halo regularizes their transitions without inventing evidence.
 dist,ix=distance_transform_edt(~mask,return_indices=True)
 near=md[tuple(ix)];mix=np.clip(1-dist/3,0,1);inv=(1-mix)*inv+mix/np.maximum(near,.1);inv[mask]=1/md[mask]
 depth=np.clip(1/inv,.4,1800)
 quant=np.rint(np.log(depth/.4)/np.log(1800/.4)*65535).astype(np.uint16)
 depthRGB=np.stack((quant>>8,quant&255,np.where(mask,255,0)),axis=-1).astype(np.uint8)
 Image.fromarray(depthRGB).save(a.out/f'corridor-{i}-depth.webp',lossless=True,method=6)
 Image.fromarray(rgb).save(a.out/f'corridor-{i}-photo.webp',quality=90,method=6)
 colorDepth=cv2.applyColorMap(np.uint8(np.clip(np.log(depth/.4)/np.log(1800/.4)*255,0,255)),cv2.COLORMAP_TURBO)
 cv2.imwrite(str(a.out/f'corridor-{i}-diagnostic.jpg'),colorDepth)
 rows.append({'id':pose['id'],'eyeHeightAssumedM':eye,'observedPixels':int(mask.sum()),'inferredPixels':int((~mask).sum()),'sectorFits':stats,'pose':pose})
 a.report.write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA 4.0; modified RGB-D textures','model':'Depth Anything V2 Small, ONNX export revision 4472b7362082ad9968fee890ca0f1e5aca36b93d','modelSha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'dimensions':[W,H],'depthEncoding':'log RG uint16 distance .4 to 1800 m; blue 255 only at cross-supported architecture','limits':'Static architecture cross-supported by multi-view stereo, remaining depth inferred from monocular output and sky/ground/skyline priors. Estimated vertical datum, no guarantee of correctness of near foreground; only short local capture corridor. No new viewpoint validation outside measured image centers.','views':rows},indent=2)+'\n')
