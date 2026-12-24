"""Dense perspective stereo on the expanded private daytime camera network.
Use seven frozen TRAINING photos only. Multi-focal camera geometry from
one Sim3; normalized grayscale costs handle changing building light colors.
Reject water, boats, sky, ambiguous depths, and non-agreeing independent
reference depth maps. Output private depth/point records, aggregate report."""
import argparse,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import median_filter
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=800);p.add_argument('--levels',type=int,default=150);p.add_argument('--workers',type=int,default=2);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1)
 m=json.load(open(a.dataset/'manifest.json'));views=[v for v in m['views'] if v['role']=='train'];hold={v['photoId'] for v in m['views'] if v['role']=='holdout'};assert len(views)>=4 and not {v['photoId'] for v in views}&hold
 ims=[];K=[];R=[];C=[];masks=[];G=[];roi=[]
 for v in views:
  im=cv2.imread(str(a.dataset/'train/images'/v['name']));h,w=im.shape[:2];scale=a.side/max(w,h);W,H=round(w*scale),round(h*scale);img=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);ims.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
  g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype(np.float32)/255;G.append(g)
  mk=cv2.imread(str(a.dataset/'train/masks'/(v['name']+'.png')),0);mk=cv2.resize(mk,(W,H),interpolation=cv2.INTER_AREA)>254;mask=cv2.erode(mk.astype(np.uint8),np.ones((3,3),np.uint8))>0;masks.append(mask)
  Q=np.array(v['K'],np.float32);Q[0,:]*=W/w;Q[1,:]*=H/h;Q[0,2]+=(W/w-1)*.5;Q[1,2]+=(H/h-1)*.5;K.append(Q);R.append(Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix().astype(np.float32));C.append(np.asarray(v['cameraWorldM'],np.float32));yy,xx=np.nonzero(mask);roi.append((max(0,int(xx.min())-5),max(0,int(yy.min())-5),min(W,int(xx.max())+6),min(H,int(yy.max())+6)))
 K=np.array(K);R=np.array(R);C=np.array(C);levels=np.geomspace(270,2600,a.levels).astype(np.float32)
 def norm(g):
  mu=cv2.boxFilter(g,-1,(9,9));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mu*mu,.0001));return (g-mu)/std,std
 def sweep(i):
  x0,y0,x1,y1=roi[i];w=x1-x0;h=y1-y0;g=G[i][y0:y1,x0:x1];nr,texture=norm(g);k=K[i].copy();k[0,2]-=x0;k[1,2]-=y0;kInv=np.linalg.inv(k)
  dist=np.linalg.norm(C-C[i],axis=1);angle=np.degrees(np.arccos(np.clip(R[:,2]@R[i,2],-1,1)));ix=[j for j in range(len(C)) if j!=i and dist[j]>12 and angle[j]<65];ix=sorted(ix,key=lambda j:abs(np.log(dist[j]/140))+.028*angle[j])[:6];assert len(ix)>=2,(i,ix)
  M=[(j,R[j]@R[i].T,R[j]@(C[i]-C[j])) for j in ix];cost=np.empty((len(levels),h,w),np.float32);validCount=np.empty_like(cost,np.uint8)
  for n,d in enumerate(levels):
   ee=[]
   for j,rot,tr in M:
    H=K[j]@(rot+np.outer(tr,[0,0,1])/d)@kInv;src=cv2.warpPerspective(G[j],H,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP);mask=cv2.warpPerspective(masks[j].astype(np.uint8),H,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
    ng,_=norm(src);er=cv2.boxFilter(np.minimum(abs(ng-nr),2.6),-1,(7,7));ee.append(np.where(mask,er,3.5))
   es=np.sort(np.stack(ee),axis=0);cost[n]=.42*es[0]+.58*es[1];validCount[n]=(es<1.2).sum(0)
  best=cost.argmin(0);v=np.take_along_axis(cost,best[None],0)[0];second=np.min(np.where(abs(np.arange(len(levels))[:,None,None]-best)>3,cost,np.inf),0);num=np.take_along_axis(validCount,best[None],0)[0]
  dep=levels[best];med=median_filter(dep,5);valid=masks[i][y0:y1,x0:x1]&(best>0)&(best<len(levels)-1)&(v<.95)&(second-v>.045)&(texture>.012)&(abs(dep-med)<.13*med)&(num>=2)
  yy,xx=np.meshgrid(np.arange(y0,y1,dtype=np.float32),np.arange(x0,x1,dtype=np.float32),indexing='ij');ray=np.stack([(xx-K[i,0,2])/K[i,0,0],(yy-K[i,1,2])/K[i,1,1],np.ones_like(xx)],-1);world=(ray*dep[...,None])@R[i]+C[i];valid&=(world[...,1]>-6)&(world[...,0]>C[i,0]+160)
  np.savez_compressed(a.out/f'raw-{i}.npz',depth=dep,valid=valid,world=world,roi=np.array(roi[i]),rgb=ims[i][y0:y1,x0:x1],cost=v)
  print('sweep',i,int(valid.sum()),'refs',ix,flush=True);return dep,valid,world
 with ThreadPoolExecutor(max_workers=a.workers) as ex:res=list(ex.map(sweep,range(len(views))))
 records=[];points=[];colors=[];support=[]
 for i,(d,valid,X) in enumerate(res):
  agree=np.zeros(d.shape,np.uint8)
  for j,(other,ok,_) in enumerate(res):
   if i==j:continue
   q=(X-C[j])@R[j].T;z=q[...,2];x0,y0,_,_=roi[j];u=(q[...,0]/np.maximum(z,.01)*K[j,0,0]+K[j,0,2]-x0).astype(np.float32);v=(q[...,1]/np.maximum(z,.01)*K[j,1,1]+K[j,1,2]-y0).astype(np.float32);od=cv2.remap(other,u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT);ov=cv2.remap(ok.astype(np.uint8),u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;agree+=ov&(z>0)&(abs(od-z)<np.maximum(14.,z*.045))
  keep=valid&(agree>=1);n,lab,stats,_=cv2.connectedComponentsWithStats(keep.astype(np.uint8));keep=(lab>0)&(stats[lab,cv2.CC_STAT_AREA]>=7)
  x0,y0,x1,y1=roi[i];rgb=ims[i][y0:y1,x0:x1];points.append(X[keep]);colors.append(rgb[keep]);support.append(agree[keep]);np.savez_compressed(a.out/f'depth-{i}.npz',depth=d,valid=keep,world=X,rgb=rgb,agree=agree,roi=np.array(roi[i]),K=K[i],R=R[i],C=C[i]);pic=cv2.applyColorMap(np.uint8(np.clip((d-270)/(2600-270),0,1)*255),cv2.COLORMAP_TURBO);pic[~keep]=0;cv2.imwrite(str(a.out/f'depth-{i}.jpg'),pic)
  rec={'sourceOrdinal':i,'selectedPixels':int(masks[i].sum()),'supported':int(keep.sum()),'twoIndependentDepthMaps':int((keep&(agree>=2)).sum()),'medianDepthM':float(np.median(d[keep])) if keep.any() else None};records.append(rec);print(rec,flush=True)
 point=np.concatenate(points);rgb=np.concatenate(colors);votes=np.concatenate(support);np.savez_compressed(a.out/'measured-private-day-points.npz',xyz=point.astype(np.float32),rgb=rgb,otherDepthMaps=votes);summary={'trainImages':len(views),'holdoutImages':len(hold),'crossSupported':len(point),'twoOtherDepthMaps':int((votes>=2).sum()),'records':records,'limits':'Owner daylight expanded training camera network with per-image intrinsics; approximate camera elevation and geographic alignment. Cross-depth consistency, not surveyed geometry. Moving water and dynamic sources excluded. Raw owner data stays private.'};(a.out/'report.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
if __name__=='__main__':main()
