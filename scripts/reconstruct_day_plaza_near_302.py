"""Train-only measured near-field stereo on 2025 alternate daylight loop.
Correct metric using independently fitted ground-plane and lamp similarity,
keep far skyline geometry unchanged. Intersect MVS evidence with near-ground
or waterfront furniture volumes; dynamic objects are not selected for use.
"""
import argparse,json,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import median_filter
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('ground',type=Path);p.add_argument('align',type=Path);p.add_argument('fit',type=Path);p.add_argument('lamps',type=Path);p.add_argument('out',type=Path);p.add_argument('--width',type=int,default=640);p.add_argument('--levels',type=int,default=100);p.add_argument('--workers',type=int,default=2);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(1)
m=json.load(open(a.dataset/'manifest.json'));k=np.array(json.load(open(a.ground))['planeYXZ']);j=json.load(open(a.align));la=json.load(open(a.lamps));k2=np.array(la['targetPlane']);s,deg,dx,dz,dy=json.load(open(a.fit))['fitParameters'];anchor=np.array(j['anchorM']);ns=np.array([-k[0],1,-k[1]]);ns/=np.linalg.norm(ns);nt=np.array([-k2[0],1,-k2[1]]);nt/=np.linalg.norm(nt);cr=np.cross(ns,nt);Q=Rotation.from_rotvec(cr/max(np.linalg.norm(cr),1e-9)*np.arctan2(np.linalg.norm(cr),np.dot(ns,nt))).as_matrix();Q=Rotation.from_rotvec(-np.deg2rad(deg)*nt).as_matrix()@Q;A=np.array([anchor[0],anchor@k[:2]+k[2],anchor[1]]);B2=anchor+np.array([dx,dz]);B=np.array([B2[0],B2@k2[:2]+k2[2]+dy,B2[1]])
rows=[v for v in m['views'] if v['provenance']=='public' and v['role']=='train'];hold=[v['photoId'] for v in m['views'] if v['provenance']=='public' and v['role']=='holdout'];assert not set(hold)&{r['photoId'] for r in rows}
C=np.array([(np.array(v['cameraWorldM'])-A)@Q.T*s+B for v in rows],np.float32);R=np.array([Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix()@Q.T for v in rows],np.float32)
W=a.width;H=int(W*3/4);K=np.array([np.array(v['K'])*W/v['size'][0] for v in rows],np.float32);K[:,2,2]=1;K[:,0,2]+=(W/1536-1)*.5;K[:,1,2]+=(H/1152-1)*.5
# Fixed broad static masks, excluding sky and the distant skyline. Moving
# people are not assumed static; final acceptance requires near-ground or
# measured-rail volume and independent depth support from >=2 references.
rgb=[];norm=[];grad=[];masks=[]
for v in rows:
 im=np.array(Image.open(a.dataset/'train/images'/v['name']).convert('RGB').resize((W,H),Image.Resampling.BOX));rgb.append(im);g=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY).astype('f4')/255
 mu=cv2.boxFilter(g,-1,(9,9));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(9,9))-mu*mu,.0001));norm.append(np.clip((g-mu)/np.maximum(std,.025),-3,3));grad.append(np.sqrt(cv2.Sobel(g,-1,1,0)**2+cv2.Sobel(g,-1,0,1)**2))
 mask=np.zeros((H,W),bool);mask[int(.37*H):int(.97*H),int(.04*W):int(.96*W)]=True;masks.append(mask)
dist=np.linalg.norm(C[:,None]-C[None],axis=-1);angle=np.degrees(np.arccos(np.clip(R[:,2]@R[:,2].T,-1,1)));levels=np.geomspace(.65,28,a.levels).astype('f4')
def choose(i,allowed):
 js=[j for j in allowed if j!=i and .16<dist[i,j]<7.5 and angle[i,j]<60]
 return sorted(js,key=lambda j:abs(np.log(max(dist[i,j],.17)/1.4))+.017*angle[i,j])[:5]
refs=[i for i in range(len(rows)) if len(choose(i,range(len(rows))))>=2];print('refs',refs,flush=True)
def sweep(i):
 js=choose(i,range(len(rows)));maps=[];Ki=np.linalg.inv(K[i]);ref=norm[i];gg=grad[i]
 for j in js:
  rel=R[j]@R[i].T;t=R[j]@(C[i]-C[j]);maps.append((j,K[j]@rel@Ki,np.outer(K[j]@t,Ki[2])))
 cost=[];num=[]
 for d in levels:
  pair=[]
  for j,X,Y in maps:
   M=X+Y/d;v=cv2.warpPerspective(norm[j],M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP);g=cv2.warpPerspective(grad[j],M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP);ok=cv2.warpPerspective(np.uint8(masks[j]),M,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
   err=np.minimum(abs(v-ref),2)*.35+np.minimum(abs(g-gg),1)*.20;ct=cv2.boxFilter(ok.astype('f4'),-1,(5,5));e=cv2.boxFilter(err*ok,-1,(5,5))/np.maximum(ct,.001);pair.append(np.where(ct>.85,e,1e3))
  pair=np.sort(np.stack(pair),axis=0);cost.append((pair[0]*.42+pair[1]*.58).astype('f4'));num.append((pair<.18).sum(0).astype('u1'))
 cost=np.stack(cost);num=np.stack(num);best=cost.argmin(0);v=np.take_along_axis(cost,best[None],0)[0];second=np.min(np.where(abs(np.arange(len(levels))[:,None,None]-best)>3,cost,np.inf),0);ct=np.take_along_axis(num,best[None],0)[0];d=levels[best];med=median_filter(d,5)
 valid=masks[i]&(best>0)&(best<len(levels)-1)&(v<.18)&(second-v>.023)&(cv2.boxFilter(gg,-1,(5,5))>.045)&(abs(d-med)<.10*med)&(ct>=2)
 np.savez_compressed(a.out/(rows[i]['photoId']+'-raw.npz'),depth=d,valid=valid);print('swept',i,rows[i]['photoId'],int(valid.sum()),flush=True)
 return i
with ThreadPoolExecutor(max_workers=a.workers) as ex:list(ex.map(sweep,refs))
raw={i:np.load(a.out/(rows[i]['photoId']+'-raw.npz')) for i in refs};yy,xx=np.meshgrid(np.arange(H,dtype='f4'),np.arange(W,dtype='f4'),indexing='ij');lamps=np.unique(np.asarray([p['world'] for v in la['views'] for p in v['projections']]),axis=0);lamps=lamps[lamps[:,2].argsort()];rec=[];pts=[];col=[];vot=[]
for i in refs:
 cur=raw[i];d=cur['depth'];rays=np.stack([(xx-K[i,0,2])/K[i,0,0],(yy-K[i,1,2])/K[i,1,1],np.ones_like(xx)],-1);P=C[i]+(rays*d[...,None])@R[i];votes=np.zeros((H,W),np.uint8)
 for j in choose(i,refs):
  V=(P-C[j])@R[j].T;zz=V[...,2];u=(V[...,0]/np.maximum(zz,.001)*K[j,0,0]+K[j,0,2]).astype('f4');v=(V[...,1]/np.maximum(zz,.001)*K[j,1,1]+K[j,1,2]).astype('f4');q=raw[j];other=cv2.remap(q['depth'],u,v,cv2.INTER_NEAREST);ok=cv2.remap(np.uint8(q['valid']),u,v,cv2.INTER_NEAREST)>0;votes+=ok&(zz>.3)&(abs(other-zz)<np.maximum(.10,.045*zz))
 x,y,z=P.transpose(2,0,1);height=y-(x*k2[0]+z*k2[1]+k2[2]);rail=np.interp(z,lamps[:,2],lamps[:,0]);ground=(abs(height)<.22)&(x<rail+.5);railvolume=(abs(x-rail)<1.25)&(height>.23)&(height<4.8)
 # Two independent depth maps required for non-ground points, one for already
 # constrained pavement. No extrapolation past the existing measured rail.
 g=cur['valid']&(votes>=1)&ground;f=cur['valid']&(votes>=2)&railvolume;good=g|f;_,lab,st,_=cv2.connectedComponentsWithStats(good.astype('u1'));good&=(lab>0)&(st[lab,cv2.CC_STAT_AREA]>=5)
 pts.append(P[good]);col.append(rgb[i][good]);vot.append(votes[good]);np.savez_compressed(a.out/(rows[i]['photoId']+'-depth.npz'),depth=d,valid=good,world=P,rgb=rgb[i],votes=votes,ground=g&good,rail=f&good,K=K[i],R=R[i],C=C[i])
 pic=cv2.applyColorMap(np.uint8(np.clip((np.log(d)-np.log(.65))/(np.log(28)-np.log(.65))*255,0,255)),cv2.COLORMAP_TURBO);pic[~good]=0;cv2.imwrite(str(a.out/(rows[i]['photoId']+'-depth.jpg')),pic);rec.append({'photoId':rows[i]['photoId'],'raw':int(cur['valid'].sum()),'supported':int(good.sum()),'ground':int((g&good).sum()),'railVolume':int((f&good).sum()),'multipleDepthMaps':int((good&(votes>=2)).sum())})
P=np.concatenate(pts);rgb=np.concatenate(col);votes=np.concatenate(vot);np.savez_compressed(a.out/'points.npz',xyz=P,rgb=rgb,votes=votes)
report={'source':'Mapillary filipb 2025 April public daytime; entire holdout images excluded; licensed CC BY-SA4.0','train':len(rows),'holdouts':hold,'references':len(refs),'width':W,'depthLevels':len(levels),'scale':s,'totalSamples':len(P),'ground':sum(v['ground'] for v in rec),'nearRailVolume':sum(v['railVolume'] for v in rec),'views':rec,'limits':'Depth cross-support in training views and provisional geometric volume; not a complete static segmentation. Stationary people at rails and pose errors can survive. Candidate requires independent appearance/geometry validation; no change to selected scene.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='views'},flush=True)
