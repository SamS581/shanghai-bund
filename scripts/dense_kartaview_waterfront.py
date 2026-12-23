"""Conservative calibrated multi-view plane sweep for visible static plaza
surfaces in KartaView sequence 2924414 (2017). CC BY-SA 4.0 derived assets.
Skip masks when they are not part of the same registered component.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np,pycolmap as c
from scipy.ndimage import median_filter
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('alignment',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
cv2.setNumThreads(2);a.out.mkdir(parents=True,exist_ok=True)
models=json.loads(a.alignment.read_text())['models']
selections={
 48:[[(35,520),(330,492),(415,491),(410,545),(320,567),(150,585),(45,580)],[(625,482),(732,474),(749,520),(685,533),(628,532)],[(115,595),(324,579),(330,605),(116,631)]],
 50:[[(30,526),(325,503),(354,537),(351,568),(38,586)],[(440,512),(970,478),(972,523),(794,536),(725,518),(653,526),(533,553),(444,563)]],
 55:[[(415,584),(787,556),(833,615),(361,639)],[(386,645),(837,624),(892,649),(330,671)],[(615,472),(823,458),(841,486),(619,508)]],
 56:[[(20,608),(293,588),(390,610),(400,639),(35,670)]]
}
rows=[]
for cal in models:
 if cal['registered']<3:continue
 r=c.Reconstruction(str(a.sfm/f"sparse/{cal['model']}"));local=cal.get('localAlignment',{});accepted=local.get('accepted',False);scale=local['scaleM'] if accepted else cal['scaleM'];ims={int(im.name[-7:-4]):im for im in r.images.values() if im.has_pose and (not accepted or im.name in local['validNames'])}
 cam=next(iter(r.cameras.values()));W,H=480,360;f,cx,cy,k=cam.params;factor=W/cam.width
 K=np.array([[f*factor,0,cx*factor],[0,f*factor,cy*factor],[0,0,1.]]);inv=np.linalg.inv(K);dist=np.array([k,0,0,0,0]);maps=cv2.initUndistortRectifyMap(K,dist,None,K,(W,H),cv2.CV_32FC1)
 images={}
 for i,im in ims.items():
  b=cv2.imread(str(a.sfm/'images'/im.name));b=cv2.resize(b,(W,H),interpolation=cv2.INTER_AREA);images[i]=cv2.remap(b,*maps,cv2.INTER_LINEAR)
 def pose(i):
  p=ims[i].cam_from_world().matrix();return p[:,:3],p[:,3]*scale
 def norm(x):
  mu=cv2.boxFilter(x,-1,(7,7));ss=cv2.boxFilter(x*x,-1,(7,7));return (x-mu)/np.sqrt(np.maximum(ss-mu*mu,.00006))
 levels=np.geomspace(5,120,150).astype('float32')
 for ref,rings in selections.items():
  if ref not in ims:continue
  img=images[ref];gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('float32')/255;ng=norm(gray)
  m=np.zeros((H,W),np.uint8)
  for ring in rings:cv2.fillPoly(m,[np.rint(np.array(ring)*[W/1000,H/750]).astype('int32')],255)
  mask=cv2.remap(m,*maps,cv2.INTER_NEAREST)>0
  texture=np.sqrt(np.maximum(cv2.boxFilter(gray*gray,-1,(7,7))-cv2.boxFilter(gray,-1,(7,7))**2,0))
  R0,t0=pose(ref);C0=ims[ref].projection_center()*scale;candidates=[]
  for src in ims:
   if src==ref:continue
   R1,t1=pose(src);rot=R1@R0.T;tr=t1-rot@t0;base=np.linalg.norm(tr);angle=np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))
   if 2<base<45 and angle<55:candidates.append((base+angle*.25,src,rot,tr))
  chosen=[]
  for _,src,rot,tr in sorted(candidates):
   C=ims[src].projection_center()*scale
   if any(np.linalg.norm(C-ims[ix].projection_center()*scale)<3 for ix,*_ in chosen):continue
   chosen.append((src,cv2.cvtColor(images[src],cv2.COLOR_BGR2GRAY).astype('float32')/255,rot,tr))
   if len(chosen)==4:break
  print('sweep',ref,'sources',[q[0] for q in chosen],flush=True)
  if len(chosen)<2:continue
  cost=np.empty((len(levels),H,W),'float32');raw=np.ones((H,W),'uint8')
  for j,d in enumerate(levels):
   errors=[]
   for _,src,rot,tr in chosen:
    M=K@(rot+np.outer(tr,[0,0,1])/d)@inv
    w=cv2.warpPerspective(src,M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
    m=cv2.warpPerspective(raw,M,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    e=cv2.boxFilter(np.minimum(abs(norm(w)-ng),2.5),-1,(5,5));errors.append(np.where(m,e,3))
   er=np.sort(np.asarray(errors),axis=0);cost[j]=.4*er[0]+.6*er[1]
  ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],axis=0)[0];second=np.full((H,W),np.inf,'float32')
  for j in range(len(levels)):np.minimum(second,np.where(abs(ix-j)>3,cost[j],np.inf),out=second)
  confidence=np.clip((second-best)/.10,0,1)*np.clip(texture/.025,0,1)*np.clip((.85-best)/.35,0,1)
  depth=levels[ix];med=median_filter(depth,5);valid=mask&(ix>0)&(ix<len(levels)-1)&(confidence>.15)&(abs(depth-med)<np.maximum(.35,.08*med))
  actual=[];sample=[]
  for pt in ims[ref].points2D:
   if not pt.has_point3D():continue
   z=(ims[ref].cam_from_world()*r.points3D[pt.point3D_id].xyz)[2]*scale
   u,v=np.rint(cv2.undistortPoints(np.float32(pt.xy[None,None]*factor),K,dist,P=K).ravel()).astype('int32')
   if 0<=u<W and 0<=v<H and valid[v,u] and z>0:actual.append(z);sample.append(depth[v,u])
  actual=np.asarray(actual);sample=np.asarray(sample);rel=abs(actual-sample)/actual if len(actual) else np.array([])
  row={'model':cal['model'],'ref':ref,'sources':[q[0] for q in chosen],'maskPixels':int(mask.sum()),'supportedPixels':int(valid.sum()),'supportFraction':float(valid.sum()/mask.sum()),'sparseComparisonCount':len(rel),'medianRelativeDepthDifference':float(np.median(rel)) if len(rel) else None,'alignmentAccepted':accepted}
  rows.append(row);print(row,flush=True)
  np.savez_compressed(a.out/f'dense-{ref}.npz',rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB),depth=depth,valid=valid,mask=mask,confidence=confidence,K=K,R=R0,t=t0,scale=scale)
  color=cv2.applyColorMap(np.uint8(np.clip((depth-4)/40,0,1)*255),cv2.COLORMAP_TURBO);color[~valid]=0;cv2.imwrite(str(a.out/f'depth-{ref}.jpg'),color)
  (a.out/'metrics.json').write_text(json.dumps(rows,indent=2))
  del cost
