"""Conservative wide-baseline stereo of the 2015 licensed promenade photo series.
The masks select visible masonry above pedestrians and greenery. Each pixel
must agree with two spatially distinct source cameras; missing surfaces are
left missing. Camera poses are estimated from the same photo set.
"""
from pathlib import Path
import argparse,json
import cv2,numpy as np,pycolmap as c
from scipy.ndimage import median_filter
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('alignment',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
cv2.setNumThreads(2);a.out.mkdir(parents=True,exist_ok=True)
r=c.Reconstruction(str(a.sfm/'sparse/0'));cal=json.load(open(a.alignment));scale=cal['scale'];A=np.array(cal['A']);T=np.array(cal['T']);ims={int(im.name[:3]):im for im in r.images.values()}
cam=next(iter(r.cameras.values()));W,H=640,480;f,cx,cy,k=cam.params;factor=W/cam.width
K=np.array([[f*factor,0,cx*factor],[0,f*factor,cy*factor],[0,0,1.]]);inv=np.linalg.inv(K);dist=np.array([k,0,0,0,0]);maps=cv2.initUndistortRectifyMap(K,dist,None,K,(W,H),cv2.CV_32FC1)
images={}
for i,im in ims.items():
 b=cv2.imread(str(a.sfm/'images'/im.name));b=cv2.resize(b,(W,H),interpolation=cv2.INTER_AREA);images[i]=cv2.remap(b,*maps,cv2.INTER_LINEAR)
def pose(i):
 p=ims[i].cam_from_world().matrix();return p[:,:3],p[:,3]*scale
def norm(x):
 mu=cv2.boxFilter(x,-1,(9,9));ss=cv2.boxFilter(x*x,-1,(9,9));return (x-mu)/np.sqrt(np.maximum(ss-mu*mu,.00006))
def poly(rings):
 m=np.zeros((H,W),np.uint8)
 for ring in rings:cv2.fillPoly(m,[np.rint(np.array(ring)*[W/1100,H/825]).astype('int32')],255)
 return cv2.remap(m,*maps,cv2.INTER_NEAREST)>0
# Original 1100×825 overview coordinate frame; all selections explicitly omit foreground.
selections={
 9:[[(695,269),(746,184),(795,265),(797,82),(995,65),(1039,88),(1040,412),(958,419),(901,440),(832,450),(794,430),(691,422)]],
 10:[[(123,425),(123,295),(201,184),(254,286),(265,166),(450,151),(451,310),(510,305),(511,355),(652,301),(692,317),(692,444),(585,449),(525,431),(398,427),(320,418),(262,430)] ,[(704,264),(831,218),(929,179),(1010,187),(1099,168),(1099,495),(953,474),(805,478),(705,441)]],
 11:[[(100,538),(120,420),(203,345),(218,374),(234,420),(319,396),(330,315),(371,320),(375,367),(432,369),(455,440),(560,410),(610,292),(674,159),(731,264),(729,119),(917,88),(928,410),(1000,329),(1099,282),(1099,420),(964,421),(889,426),(788,445),(684,444),(602,450),(520,451),(429,440),(280,490),(190,503)]],
 13:[[(205,520),(240,390),(320,404),(411,300),(435,332),(437,390),(513,383),(545,304),(589,301),(591,445),(704,415),(802,225),(908,187),(994,252),(1099,294),(1099,525),(1005,498),(890,477),(798,478),(756,500),(702,478),(574,477),(473,497),(351,537)]],
 6:[[(210,491),(241,383),(266,433),(274,508),(468,524),(531,423),(590,417),(616,454),(751,398),(791,452),(857,389),(857,295),(900,190),(947,252),(973,337),(1099,342),(1099,510),(993,506),(916,520),(850,530),(780,544),(672,568),(522,578),(442,568),(344,583),(266,582)]]
}
# World-camera forward depth. Logarithmic sweep is denser than an inverse-depth
# sweep at the distant end, where these urban facades actually occur.
levels=np.geomspace(28.,480.,181).astype('float32');rows=[]
for ref,rings in selections.items():
 if ref not in ims:continue
 img=images[ref];gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).astype('float32')/255;ng=norm(gray)
 mask=poly(rings);texture=np.sqrt(np.maximum(cv2.boxFilter(gray*gray,-1,(9,9))-cv2.boxFilter(gray,-1,(9,9))**2,0))
 R0,t0=pose(ref);C0=ims[ref].projection_center()*scale
 candidates=[]
 for src in ims:
  if src==ref:continue
  R1,t1=pose(src);rot=R1@R0.T;tr=t1-rot@t0;base=np.linalg.norm(tr)
  angle=np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2,-1,1)))
  if 3.5<base<240 and angle<95:candidates.append((base+angle*.4,src,rot,tr))
 chosen=[]
 for _,src,rot,tr in sorted(candidates):
  C=ims[src].projection_center()*scale
  if any(np.linalg.norm(C-ims[ix].projection_center()*scale)<4 for ix,*_ in chosen):continue
  chosen.append((src,cv2.cvtColor(images[src],cv2.COLOR_BGR2GRAY).astype('float32')/255,rot,tr))
  if len(chosen)==5:break
 print('sweep',ref,'sources',[q[0] for q in chosen],flush=True)
 if len(chosen)<2:continue
 cost=np.empty((len(levels),H,W),'float32')
 rawmat=np.ones((H,W),'uint8')
 for j,d in enumerate(levels):
  errors=[]
  for _,src,rot,tr in chosen:
   M=K@(rot+np.outer(tr,[0,0,1])/d)@inv
   w=cv2.warpPerspective(src,M,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
   m=cv2.warpPerspective(rawmat,M,(W,H),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)>0
   e=cv2.boxFilter(np.minimum(abs(norm(w)-ng),2.5),-1,(7,7))
   errors.append(np.where(m,e,3))
  er=np.sort(np.asarray(errors),axis=0);cost[j]=.4*er[0]+.6*er[1]
 ix=cost.argmin(0);best=np.take_along_axis(cost,ix[None],0)[0]
 # Exclude a 3-label neighborhood when calculating uniqueness.
 second=np.full((H,W),np.inf,'float32')
 for j in range(len(levels)):np.minimum(second,np.where(abs(ix-j)>3,cost[j],np.inf),out=second)
 confidence=np.clip((second-best)/.10,0,1)*np.clip(texture/.025,0,1)*np.clip((.84-best)/.35,0,1)
 depth=levels[ix];med=median_filter(depth,5)
 valid=mask&(ix>0)&(ix<len(levels)-1)&(confidence>.15)&(abs(depth-med)<np.maximum(3,.10*med))
 im=ims[ref];actual=[];sample=[]
 for pt in im.points2D:
  if not pt.has_point3D():continue
  z=(im.cam_from_world()*r.points3D[pt.point3D_id].xyz)[2]*scale
  u,v=np.rint(cv2.undistortPoints(np.float32(pt.xy[None,None]*factor),K,dist,P=K).ravel()).astype('int32')
  if 0<=u<W and 0<=v<H and valid[v,u] and z>0:actual.append(z);sample.append(depth[v,u])
 actual=np.asarray(actual);sample=np.asarray(sample);rel=abs(actual-sample)/actual if len(actual) else np.array([])
 row={'ref':ref,'sources':[q[0] for q in chosen],'maskPixels':int(mask.sum()),'supportedPixels':int(valid.sum()),'supportFraction':float(valid.sum()/mask.sum()),'sparseComparisonCount':len(rel),'medianRelativeDepthDifference':float(np.median(rel)) if len(rel) else None}
 print(row,flush=True);rows.append(row)
 np.savez_compressed(a.out/f'dense-{ref}.npz',rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB),depth=depth,valid=valid,mask=mask,confidence=confidence,K=K,R=R0,t=t0,A=A,T=T,scale=scale)
 color=cv2.applyColorMap(np.uint8(np.clip((depth-28)/200,0,1)*255),cv2.COLORMAP_TURBO);color[~valid]=0;cv2.imwrite(str(a.out/f'depth-{ref}.jpg'),color)
 (a.out/'metrics.json').write_text(json.dumps(rows,indent=2))
 del cost
