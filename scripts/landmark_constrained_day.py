"""Owner daylight multi-view photo surfaces: independently supported stereo
and compatible mapped footprint-wall depth. Explicitly inferred completion
for remaining masked architecture, never sky/water/people. Four training
images only, no raw owner images in public repository."""
import argparse,json,struct
from pathlib import Path
import cv2,numpy as np
from scipy.ndimage import distance_transform_edt,median_filter
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('measured',type=Path);p.add_argument('map',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('out',type=Path);p.add_argument('--landmark-proxy',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1);O=np.array(json.load(open(a.farManifest))['worldOriginM']);east=json.load(open(a.map))['east'];views=[v for v in json.load(open(a.dataset/'manifest.json'))['views'] if v['role']=='train'];assert len(views)==4;sources=[]
 for i,v in enumerate(views):
  q=np.load(a.measured/f'depth-{i}.npz');x0,y0,x1,y1=q['roi'];K=q['K'];R=q['R'];C=q['C'];W0,H0=v['size'];W=1100;H=round(H0*W/W0)
  photo=np.array(Image.open(a.dataset/'train/images'/v['name']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS));mask=np.array(Image.open(a.dataset/'train/masks'/(v['name']+'.png')).convert('L').resize((W,H),Image.Resampling.NEAREST))>128
  dep=np.zeros((H,W),np.float32);valid=np.zeros((H,W),bool);votes=np.zeros((H,W),np.uint8);dep[y0:y1,x0:x1]=q['depth'];valid[y0:y1,x0:x1]=q['valid']&(q['agree']>=1);votes[y0:y1,x0:x1]=q['agree'];valid&=mask
  yy,xx=np.meshgrid(np.arange(H,dtype=np.float32),np.arange(W,dtype=np.float32),indexing='ij');ray=np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],-1)@R;mapDepth=np.full((H,W),np.inf,np.float32)
  for b in east:
   ring=np.array(b['ring'],np.float32);height=float(b['height'])
   if len(ring)<3 or height<2:continue
   bounds=np.concatenate([np.stack([ring[:,0],np.full(len(ring),y),ring[:,1]],-1) for y in [0,height]])
   P=(bounds-C)@R.T
   if (P[:,2]<1).any():continue
   pp=P[:,:2]/P[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
   u0=max(0,int(np.floor(pp[:,0].min()))-2);u1=min(W,int(np.ceil(pp[:,0].max()))+3);v0=max(0,int(np.floor(pp[:,1].min()))-2);v1=min(H,int(np.ceil(pp[:,1].max()))+3)
   if u1<=u0 or v1<=v0:continue
   rr=ray[v0:v1,u0:u1];d=mapDepth[v0:v1,u0:u1];rx,rz=rr[...,0],rr[...,2]
   for aa,bb in zip(ring,np.roll(ring,-1,axis=0)):
    e=bb-aa;den=rx*e[1]-rz*e[0];good=abs(den)>1e-8;den=np.where(good,den,1);delta=aa-C[[0,2]];t=(delta[0]*e[1]-delta[1]*e[0])/den;u=(delta[0]*rz-delta[1]*rx)/den;h=C[1]+rr[...,1]*t
    hit=good&(t>220)&(t<2048)&(u>=0)&(u<=1)&(h>=0)&(h<=height);np.minimum(d,np.where(hit,t,np.inf),out=d)
  dist,idx=distance_transform_edt(~valid,return_indices=True);nearest=dep[tuple(idx)];have=np.isfinite(mapDepth);compatible=have&(abs(mapDepth-nearest)<np.maximum(85,.12*nearest));blend=np.clip((dist-2)/30,0,1);filled=nearest.copy();filled[compatible]=(nearest*(1-blend)+np.where(have,mapDepth,nearest)*blend)[compatible];filled[have&(dist>30)]=mapDepth[have&(dist>30)];filled[valid]=dep[valid]
  # Landmark envelopes are geographic estimates, not stereo ground truth.
  # Align only within eroded mapped silhouette, with proximity to actual
  # measured neighboring depth. Keep directly supported pixels untouched.
  proxy=np.load(a.landmark_proxy/f'proxy-{i}.npz');pd=proxy['depth'];pv=proxy['valid'];core=cv2.erode(pv.astype(np.uint8),np.ones((5,5),np.uint8))>0;di,ix=distance_transform_edt(~core,return_indices=True);pp=pd[tuple(ix)];compatibleProxy=(di<9)&mask&~valid&(abs(pp-nearest)<np.maximum(95,.16*nearest));filled[compatibleProxy]=pp[compatibleProxy]
  # Strict traced masks plus sky-color separation; do not infer color from sky.
  fg=np.zeros(mask.shape,np.uint8);fg[mask]=cv2.GC_PR_FGD;fg[cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8))>0]=cv2.GC_FGD;fg[valid]=cv2.GC_FGD
  try:cv2.grabCut(photo,fg,None,np.zeros((1,65),float),np.zeros((1,65),float),3,cv2.GC_INIT_WITH_MASK);sil=((fg==cv2.GC_FGD)|(fg==cv2.GC_PR_FGD))&mask
  except cv2.error:sil=mask.copy()
  xn=xx/W;yn=yy/H;Q=np.stack([np.ones_like(xn),xn,yn,xn*xn,yn*yn,xn*yn],-1);col=photo.astype(np.float32)/255;safe=(~cv2.dilate(mask.astype(np.uint8),np.ones((9,9),np.uint8)).astype(bool))&(yn<.45)
  A=Q[safe][::9];B=col[safe][::9];weight=np.ones(len(A))
  for _ in range(4):
   coef=np.linalg.lstsq(A*weight[:,None],B*weight[:,None],rcond=None)[0];error=np.linalg.norm(A@coef-B,axis=1);weight=np.minimum(1,.035/np.maximum(error,1e-6))
  sky=(np.linalg.norm(Q@coef-col,axis=-1)<.065)&~valid;_,labels,stats,_=cv2.connectedComponentsWithStats(sky.astype(np.uint8));sky&=stats[labels,cv2.CC_STAT_AREA]>30;sil&=~sky;sil|=valid
  # Only bounded completion within 45 image pixels of observed geometry or
  # a compatible mapped building; unsupported distant rays remain absent.
  good=sil&((dist<45)|compatible|valid)&(filled>=220)&(filled<2048)
  sigma=np.where(valid,filled*np.where(votes>=2,.018,.03),filled*.038);alpha=np.where(valid,1.,np.where(good,.88,0.));depth=np.where(good,filled,0)
  Y,X=np.meshgrid(np.arange(0,H,2),np.arange(0,W,2),indexing='ij');Z=depth[Y,X];ok=good[Y,X];xyz=(ray[Y,X]*Z[...,None]+C-O).astype(np.float32);h,w=Z.shape;ids=np.arange(h*w).reshape(h,w);faces=[]
  for comb in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
   tri=np.stack(comb,-1).reshape(-1,3);dd=Z.ravel()[tri];use=ok.ravel()[tri].all(1)&((dd.max(1)-dd.min(1))<np.maximum(14,dd.mean(1)*.055));faces.append(tri[use])
  face=np.concatenate(faces);used=np.unique(face);lut=np.full(h*w,-1,np.int32);lut[used]=np.arange(len(used));face=lut[face].astype('<u4');sid='owner-day-landmark-surface-'+str(i);mesh=sid+'-mesh.bin';color=sid+'-photo.webp';depthFile=sid+'-depth.png'
  with open(a.out/mesh,'wb') as fp:fp.write(struct.pack('<II',len(used),face.size));fp.write(xyz.reshape(-1,3)[used].astype('<f4').tobytes());fp.write(face.tobytes())
  cd=np.uint16(np.clip(depth/2048*65535+.5,0,65535));rgba=np.dstack([np.uint8(cd>>8),np.uint8(cd),np.uint8(np.clip(sigma/128*255+.5,0,255)),np.uint8(alpha*255+.5)]);Image.fromarray(rgba,'RGBA').save(a.out/depthFile,compress_level=3)
  img=Image.open(a.dataset/'train/images'/v['name']).convert('RGBA');amask=Image.fromarray(np.uint8(good)*255).resize(img.size,Image.Resampling.NEAREST);img.putalpha(amask);img.save(a.out/color,quality=95,method=3)
  r={'id':sid,'meshFile':mesh,'colorFile':color,'depthFile':depthFile,'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@(C-O)).tolist(),'intrinsicsNormalized':[float(K[0,0]/W),float(K[1,1]/H),float((K[0,2]+.5)/W),float((K[1,2]+.5)/H)],'vertices':len(used),'triangles':len(face),'measuredPixels':int((good&valid).sum()),'inferredPixels':int((good&~valid).sum()),'validDepthPixels':int(good.sum()),'landmarkConstrainedPixels':int((good&compatibleProxy).sum())};sources.append(r);print({k:r[k] for k in ['id','triangles','measuredPixels','inferredPixels','landmarkConstrainedPixels']},flush=True)
 m={'source':'Owner-authorized private 2025 daylight skyline, four training views','worldOriginM':O.tolist(),'sources':sources,'directionSensitive':True,'maxSourceDistanceM':280,'multiSourceFill':True,'singleViewDistanceM':95,'depthEncoding':{'maxM':2048,'sigmaMaxM':128,'alpha':'measured and explicitly inferred architecture'},'limits':'Actual photographs on cross-supported stereo plus compatible mapped wall and bounded depth interpolation. Estimated vertical datum; not full surveyed 3D. No withheld photograph used. Private assets only.'};(a.out/'manifest.json').write_text(json.dumps(m,indent=2))
if __name__=='__main__':main()
