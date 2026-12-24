"""Extend the private owner-authorized daytime calibration from the already
registered COLMAP component. Four training anchors establish the orientation;
the fifth previous whole-photo holdout is excluded from new matching and texture use (the older SfM solution included it). Refine new camera rotations from
static skyline SIFT matches to the four anchors and validate on reserved ties.
No raw photos, EXIF, names or calibration rows enter GitHub."""
import json,math,cv2,numpy as np
from pathlib import Path
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
cv2.setNumThreads(1)
root=Path('owner-restored/sam-bund-prepared');out=Path('owner-extra-day-277-private');(out/'train/images').mkdir(exist_ok=True,parents=True);(out/'train/masks').mkdir(exist_ok=True,parents=True)
Sf=json.load(open('owner-restored/sam-bund-sfm/private-results.json'))[1];sv={Path(v['name']).stem:v for v in Sf['views']};meta={Path(r['relativeImage']).stem:r for r in json.load(open(root/'private-metadata.json'))}
A=json.load(open('owner-day-native-private-248/manifest.json'));O=np.asarray(A['worldOriginM']);names=json.load(open(out/'anchor-names-private.json'));anchors=[]
P=np.load('day-native-248/old-day.npz')['means'].astype(np.float32);P=P[(P[:,0]>200)&(P[:,1]>-15)]
sift=cv2.SIFT_create(nfeatures=6500);bf=cv2.BFMatcher(cv2.NORM_L2);rotations=[]
for n,q in zip(names,A['views']):
 if q['role']!='train':continue
 R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();Rs=np.array(sv[n]['pose'])[:,:3];rotations.append(R.T@Rs)
 K=np.array(q['K']);C=np.array(q['cameraWorldM'])-O;img=np.asarray(Image.open(Path('owner-day-native-private-248/train/images')/q['name']).convert('RGB'));mask=np.asarray(Image.open(Path('owner-day-native-private-248/train/masks')/(q['name']+'.png')).convert('L'));w,h=q['size'];gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY);kp,des=sift.detectAndCompute(gray,mask);xy=np.array([k.pt for k in kp]);pc=(P-C)@R.T;dep=pc[:,2];good=dep>220;pp=pc[good];points=P[good];uv=pp[:,:2]/pp[:,2,None]*np.array([K[0,0],K[1,1]])+[K[0,2],K[1,2]];valid=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);uv=uv[valid];pp=pp[valid];points=points[valid];dt,idx=cKDTree(uv).query(xy,k=5);depth=pp[idx,2];ok=(dt[:,0]<3.5)&(np.ptp(depth,axis=1)<.12*np.median(depth,axis=1));dd=np.median(depth,axis=1);cam=np.stack([(xy[:,0]-K[0,2])/K[0,0],(xy[:,1]-K[1,2])/K[1,1],np.ones(len(xy))],-1)*dd[:,None];xyz=cam@R+C;anchors.append((n,des,xyz,ok));print('anchor',len(xy),ok.sum(),flush=True)
W=Rotation.from_matrix(rotations).mean().as_matrix();resid=[Rotation.from_matrix(W@r.T).magnitude()*180/np.pi for r in rotations];print('orientation anchor residual',resid,flush=True)
osm=json.load(open('bund-progress/data/bund-osm.json'));lat0,lon0=osm['origin'];lonScale=111320*np.cos(np.radians(lat0));rows=[];summary=[];train=0
for n,v in sv.items():
 if n in names:continue
 q=meta[n];Rs=np.array(v['pose'])[:,:3];B=Rs@W.T;forward=B[2];C=np.array([(q['gpsLon']-lon0)*lonScale,5.25,(lat0-q['gpsLat'])*111125])-O
 if forward[0]<.45 or not(-275<C[2]+O[2]<360):continue
 cam=Sf['cameras'][str(v['camera'])];f,cx,cy,k=cam['params'];w,h=cam['width'],cam['height'];K=np.array([[f,0,cx],[0,f,cy],[0,0,1]],np.float32);im=np.asarray(Image.open(root/'images'/v['name']).convert('RGB'));im=cv2.undistort(im,K,np.array([k,0,0,0,0],np.float32),None,K);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
 kp,des=sift.detectAndCompute(gray,None);xy=np.array([k.pt for k in kp]);pairs=[]
 for ai,(_,desc,X,ok) in enumerate(anchors):
  hits=bf.knnMatch(desc,des,k=2)
  for h1,h2 in hits:
   if ok[h1.queryIdx] and h1.distance<h2.distance*.73:pairs.append((ai,h1.trainIdx,X[h1.queryIdx],h1.distance))
 # Deduplicate target points and enforce initial geometric consistency.
 pairs.sort(key=lambda a:a[3]);unique={}
 for row in pairs:unique.setdefault(row[1],row)
 pairs=list(unique.values())
 if len(pairs)<20:continue
 xyz=np.array([p[2] for p in pairs]);pix=xy[[p[1] for p in pairs]];pc=(xyz-C)@B.T;u=pc[:,:2]/pc[:,2,None]*f+[cx,cy];good=(pc[:,2]>150)&(np.linalg.norm(u-pix,axis=1)<45);xyz=xyz[good];pix=pix[good]
 if len(xyz)<20:continue
 rng=np.random.default_rng(277);perm=rng.permutation(len(xyz));nv=max(6,int(len(perm)*.25));test=perm[:nv];tr=perm[nv:]
 def project(t):
  R=Rotation.from_rotvec(t[:3]).as_matrix()@B;pc=(xyz-C)@R.T;return pc[:,:2]/pc[:,2,None]*f*np.exp(t[3])+[cx,cy]
 def err(t):return np.r_[(project(t)[tr]-pix[tr]).ravel(),t[:3]*100,t[3]*120]
 fit=least_squares(err,np.zeros(4),bounds=([-0.035]*3+[-.055],[.035]*3+[.055]),loss='soft_l1',f_scale=3,max_nfev=100)
 before=np.linalg.norm(project(np.zeros(4))[test]-pix[test],axis=1);after=np.linalg.norm(project(fit.x)[test]-pix[test],axis=1);med=float(np.median(after));support=int((after<8).sum())
 # Whole ties are withheld from adjustment; accept only adequately
 # aligned photos, preserving private names only in private artifact.
 if med>7 or support<max(5,len(test)*.55):print('reject',len(xyz),round(med,2),flush=True);continue
 R=Rotation.from_rotvec(fit.x[:3]).as_matrix()@B;K[0,0]*=np.exp(fit.x[3]);K[1,1]=K[0,0];pc=(P-C)@R.T;dep=pc[:,2];u=np.rint(pc[:,0]/np.maximum(dep,.01)*K[0,0]+cx).astype(int);v=np.rint(pc[:,1]/np.maximum(dep,.01)*K[1,1]+cy).astype(int);good=(dep>200)&(u>=0)&(u<w)&(v>=0)&(v<h)
 # Existing far-field geometry acts as a support gate, not a survey. Only
 # the elevated, fixed skyline is eligible; exclude skyline base occluders
 # and sky-colored connected regions using original photo appearance.
 seed=np.zeros((h,w),np.uint8);seed[v[good],u[good]]=1;supportMask=cv2.dilate(seed,np.ones((13,13),np.uint8))>0;xx,yy=np.meshgrid((np.arange(w,dtype=np.float32)-cx)/K[0,0],(np.arange(h,dtype=np.float32)-cy)/K[1,1]);ray=np.stack([xx,yy,np.ones_like(xx)],-1)@R;elev=ray[...,1]/np.linalg.norm(ray,axis=-1);eligible=supportMask&(elev>.006)
 # Fit smooth training-view sky color well above the geometric skyline.
 sky=(elev>.42)&~supportMask;rgb=im.astype(np.float32)/255
 if sky.sum()>500:
  S=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);s=S[sky][::20];color=rgb[sky][::20];keep=np.ones(len(s),bool)
  for _ in range(4):
   coef=np.linalg.lstsq(s[keep],color[keep],rcond=None)[0];rr=np.abs(s@coef-color).mean(-1);keep=rr<max(.02,np.quantile(rr,.85))
  pred=np.clip(S@coef,0,1);delta=np.abs(rgb-pred).mean(-1);eligible&=delta>max(.045,np.quantile(rr[keep],.95)*2)
 eligible=cv2.morphologyEx(np.uint8(eligible),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0
 if eligible.sum()<2500:continue
 train+=1;name=f'owner-extra-day-{train:02d}.jpg';Image.fromarray(im).save(out/'train/images'/name,quality=95);Image.fromarray(np.uint8(eligible)*255).save(out/'train/masks'/(Path(name).stem+'.png'));quat=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
 rows.append({'name':name,'photoId':f'owner-extra-{train:02d}','role':'train','provenance':'owner','cameraWorldM':(C+O).tolist(),'quatWXYZ':quat.tolist(),'translation':(-R@C).tolist(),'size':[w,h],'K':K.tolist(),'opaquePixels':int(eligible.sum())});summary.append({'tieCount':len(xyz),'withheldTies':len(test),'priorMedianPx':float(np.median(before)),'refinedMedianPx':med,'sourceMaskPixels':int(eligible.sum())});print('accepted',train,len(xyz),round(med,2),int(eligible.sum()),flush=True)
json.dump({'worldOriginM':O.tolist(),'views':rows,'source':'Owner-authorized, training-only additional registered photographs. Private assets/calibration.'},open(out/'manifest.json','w'),indent=2)
json.dump({'newTrainingViews':len(rows),'anchorOrientationResidualDegrees':resid,'acceptedTieStats':summary,'limits':'New owner photo poses fixed at approximate GPS centers and refined from training-only ties. Fifth prior whole-photo holdout excluded from new matching and texture use; the previously solved SfM component did include it, so public whole-photo holdouts are the independent evaluation for this refinement. Source silhouette support is geometry-guided, not semantic survey.'},open(out/'report.json','w'),indent=2);print('accepted total',train,flush=True)
