"""Photo-surface reconstruction using measured stereo plus explicitly
estimated map/neighbor depth for missing static architectural regions.
Preserve measured cells, trace skyline silhouette from owner photo and
mask all foreground. The result is a view-conditioned textured surface,
not a complete volumetric city or independently verified unseen sides."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,median_filter
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('dense',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
meta=json.load(open(a.dense/'metrics.json'));cal=json.load(open('data/reconstruction/owner-skyline-refined.json'))['views'];m=json.load(open('data/bund-osm.json'));east=m['east']
for i,row in enumerate(meta['views']):
 q=np.load(a.dense/f'dense-{i}.npz');depth=q['depth'];valid=q['valid'];mask=q['mask'];H,W=depth.shape;top=int(q['top']);K=q['K'];R=q['R'];C=q['C']
 y,x=np.mgrid[top:top+H,0:W];ray=np.stack([x,y,np.ones_like(x)],-1)@np.linalg.inv(K).T@R
 # Ray/vertical footprint wall intersections. Per-building projected bounds
 # limit the work; heights are map estimates, not claimed measured depth.
 mapDepth=np.full((H,W),np.inf,np.float32)
 for b in east:
  ring=np.array(b['ring'],np.float32);height=float(b['height'])
  if len(ring)<3 or height<2:continue
  # Geographic footprint height and projected bounding box.
  bounds=np.concatenate([np.stack([ring[:,0],np.full(len(ring),yy),ring[:,1]],-1) for yy in [0,height]])
  P=(bounds-C)@R.T
  if (P[:,2]<.1).any():continue
  pp=P[:,:2]/P[:,2:];pp=pp*np.array([K[0,0],K[1,1]])+[K[0,2],K[1,2]-top]
  x0=max(0,int(np.floor(pp[:,0].min()))-2);x1=min(W,int(np.ceil(pp[:,0].max()))+3);y0=max(0,int(np.floor(pp[:,1].min()))-2);y1=min(H,int(np.ceil(pp[:,1].max()))+3)
  if x1<=x0 or y1<=y0:continue
  rr=ray[y0:y1,x0:x1];d=mapDepth[y0:y1,x0:x1];rx,rz=rr[...,0],rr[...,2]
  for v,w in zip(ring,np.roll(ring,-1,axis=0)):
   e=w-v;den=rx*e[1]-rz*e[0];good=np.abs(den)>1e-8;den=np.where(good,den,1)
   A=v-C[[0,2]];t=(A[0]*e[1]-A[1]*e[0])/den;u=(A[0]*rz-A[1]*rx)/den
   heightAt=C[1]+rr[...,1]*t;hit=good&(t>200)&(u>=0)&(u<=1)&(heightAt>=0)&(heightAt<=height)
   np.minimum(d,np.where(hit,t,np.inf),out=d)
 # Nearest observed architecture provides bounded depth fill. Map depth
 # supplies only compatible guesses; missing rays remain marked inferred.
 dist,idx=distance_transform_edt(~valid,return_indices=True);nearest=depth[tuple(idx)]
 have=np.isfinite(mapDepth);compatible=have&(abs(mapDepth-nearest)<np.maximum(90,.12*nearest))
 # Smooth map/nearest disparity blend away from measured cells, never
 # altering measured depths themselves.
 blend=np.clip((dist-2)/18,0,1);safeMap=np.where(have,mapDepth,nearest);z=np.where(compatible,nearest*(1-blend)+safeMap*blend,nearest)
 z=np.where(have&(dist>20),mapDepth,z);z[valid]=depth[valid];z=np.clip(z,250,2500)
 # Protect actual roof contour with foreground/background GrabCut seeds
 # from manual polygon and depth support. All pixels outside conservative
 # dilated silhouette remain transparent (including road people).
 col=q['rgb'];fg=np.zeros(mask.shape,np.uint8);fg[cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0]=cv2.GC_PR_BGD
 fg[mask]=cv2.GC_PR_FGD;fg[cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0]=cv2.GC_FGD
 fg[valid]=cv2.GC_FGD
 try:cv2.grabCut(col,fg,None,np.zeros((1,65),np.float64),np.zeros((1,65),np.float64),3,cv2.GC_INIT_WITH_MASK);sil=(fg==cv2.GC_FGD)|(fg==cv2.GC_PR_FGD)
 except cv2.error:sil=mask.copy()
 sil&=cv2.dilate(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
 sil|=valid
 # Estimate the smooth photographed sky color field from above/outside the
 # traced buildings. Remove near-sky pixels not supported by stereo,
 # including the World Financial Center aperture and roof halos.
 yy,xx=np.mgrid[0:H,0:W];xx=xx/W;yy=yy/H
 Q=np.stack([np.ones_like(xx),xx,yy,xx*xx,yy*yy,xx*yy],-1)
 bgr=col.astype(np.float32)/255
 safe=(~cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool))&(yy<.48)
 A=Q[safe][::6];B=bgr[safe][::6];weight=np.ones(len(A))
 for _ in range(4):
  coeff=np.linalg.lstsq(A*weight[:,None],B*weight[:,None],rcond=None)[0]
  e=np.linalg.norm(A@coeff-B,axis=1);weight=np.minimum(1,.035/np.maximum(e,1e-5))
 err=np.linalg.norm(Q@coeff-bgr,axis=-1)
 skyCandidate=(err<.085)&~valid
 # Only remove regions consistent with sky, not isolated glass windows:
 # connected components must meet outside sky or form a sizeable hole.
 _,lab,st,_=cv2.connectedComponentsWithStats(skyCandidate.astype(np.uint8))
 sky=skyCandidate&(st[lab,cv2.CC_STAT_AREA]>14)
 sil&=~sky;sil|=valid
 # Our manual masks remain a strict limit. No original photo pixels outside.
 conf=np.where(valid,255,np.where(sil,95,0)).astype(np.uint8);pack=np.rint(z*10).astype(np.uint16);pack=np.stack((pack>>8,pack&255,conf),-1).astype(np.uint8)
 Image.fromarray(pack).save(a.out/f'layer-{i}-depth.webp',lossless=True,method=6)
 f=cal[i]['focalPixels']*1.6;K2=np.array([[f,0,640],[0,f,480],[0,0,1.]])
 maps=cv2.initUndistortRectifyMap(K2,np.array([cal[i]['radial'],0,0,0,0]),None,K2,(1280,960),cv2.CV_32FC1)
 source=next((a.prepared/'images').rglob(row['name']+'.jpg'));im=cv2.resize(cv2.imread(str(source)),(1280,960),interpolation=cv2.INTER_AREA);im=cv2.remap(im,*maps,cv2.INTER_LINEAR)[top*2:(top+H)*2]
 alpha=cv2.resize(sil.astype(np.uint8)*255,(W*2,H*2),interpolation=cv2.INTER_LINEAR);c=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);c[alpha==0]=0
 Image.fromarray(np.dstack((c,alpha))).save(a.out/f'layer-{i}-color.webp',quality=93,method=6)
 row.update({'measured':int(valid.sum()),'inferred':int((sil&~valid).sum()),'mapCompatible':int((sil&compatible&~valid).sum()),'silhouettePixels':int(sil.sum()),'worldToCamera':R.tolist(),'cameraLocalM':C.tolist(),'K':K.tolist(),'crop':[0,top,W,top+H],'grid':[W,H]})
 print(row['name'],row['measured'],row['inferred'],row['mapCompatible'],flush=True)
meta['limits']='Cross-supported depth is unchanged. Missing static silhouette depths are bounded neighbor interpolation and mapped building-wall intersections. Textures are only static owner-authorized architecture crops; the layers are not a complete volumetric scene or exact unseen sides.'
a.report.write_text(json.dumps(meta,indent=2)+'\n')
