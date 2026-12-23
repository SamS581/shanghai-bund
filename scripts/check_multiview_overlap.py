"""Test whether three CC0 same-day skyline photographs share matchable features.
This is a feature-correspondence screen only, not a reconstructed 3D scene.
Requires OpenCV, Pillow and NumPy. Input files from the source links in docs.
"""
import sys,itertools,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageOps
names=['The_Bund,_Shanghai,_1.jpg','The_Bund,_Shanghai,_3.jpg','The_Bund,_Shanghai,_6.jpg']
root=Path(sys.argv[1]);out=Path(sys.argv[2] if len(sys.argv)>2 else 'test-results/overlap');out.mkdir(parents=True,exist_ok=True)
sift=cv2.SIFT_create(nfeatures=8000);bf=cv2.BFMatcher(cv2.NORM_L2)
images={}
for name in names:
 src=Image.open(root/name);f35=src.getexif().get_ifd(34665).get(41989);im=ImageOps.exif_transpose(src).convert('RGB');im.thumbnail((1600,1600));rgb=np.array(im);g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);kp,des=sift.detectAndCompute(g,None);f=float(f35)*np.hypot(*rgb.shape[:2])/np.hypot(36,24);images[name]=(rgb,kp,des,f)
 print(name,rgb.shape[:2],len(kp),flush=True)
def ratio(a,b):
 pairs=bf.knnMatch(a,b,k=2);return {m.queryIdx:m.trainIdx for m,n in pairs if m.distance<.75*n.distance}
stats=[]
for a,b in itertools.combinations(names,2):
 ia,ka,da,fa=images[a];ib,kb,db,fb=images[b];ab=ratio(da,db);ba=ratio(db,da);matches=[cv2.DMatch(i,j,0) for i,j in ab.items() if ba.get(j)==i]
 pts=np.float32([ka[m.queryIdx].pt for m in matches]);qts=np.float32([kb[m.trainIdx].pt for m in matches])
 if len(matches)<8:continue
 F,mask=cv2.findFundamentalMat(pts,qts,cv2.FM_RANSAC,1.5,.999)
 H,hmask=cv2.findHomography(pts,qts,cv2.RANSAC,2.5)
 fmask=mask.ravel().astype(bool) if mask is not None else np.zeros(len(matches),bool)
 hmask=hmask.ravel().astype(bool) if hmask is not None else np.zeros(len(matches),bool)
 # 4x4 coverage is spatial evidence, not a depth/pose estimate.
 def coverage(p,im):return len({(min(3,int(x/im.shape[1]*4)),min(3,int(y/im.shape[0]*4))) for x,y in p})
 row=dict(pair=[a,b],mutual_ratio_matches=len(matches),fundamental_inliers=int(fmask.sum()),homography_inliers=int(hmask.sum()),fundamental_coverage=[coverage(pts[fmask],ia),coverage(qts[fmask],ib)])
 # Approximate EXIF equivalent focal lengths, assuming central principal points
 # and no residual distortion. Crop/rescaling metadata can invalidate these
 # intrinsics; this is a diagnostic, not calibrated metrically aligned SfM.
 pnorm=(pts-np.array([ia.shape[1],ia.shape[0]])/2)/fa
 qnorm=(qts-np.array([ib.shape[1],ib.shape[0]])/2)/fb
 E,emask=cv2.findEssentialMat(pnorm,qnorm,np.eye(3),method=cv2.RANSAC,prob=.999,threshold=1.5/min(fa,fb))
 if E is not None:
  best=None
  for candidate in E.reshape(-1,3,3):
   k,R,t,good=cv2.recoverPose(candidate,pnorm,qnorm,np.eye(3),mask=emask.copy())
   if best is None or k>best[0]:best=(k,R,t,good)
  k,R,t,good=best;keep=good.ravel().astype(bool)
  if keep.any():
   rays=np.column_stack([pnorm[keep],np.ones(k)]);rays2=np.column_stack([qnorm[keep],np.ones(k)])@R
   rays/=np.linalg.norm(rays,axis=1,keepdims=True);rays2/=np.linalg.norm(rays2,axis=1,keepdims=True)
   angles=np.degrees(np.arccos(np.clip(np.sum(rays*rays2,axis=1),-1,1)))
   row.update(approx_positive_depth_inliers=int(k),approx_median_ray_angle_deg=round(float(np.median(angles)),3))
   # Export a sparse, unscaled 2-view triangulation for inspection only.
   P=np.c_[np.eye(3),np.zeros(3)];Q=np.c_[R,t]
   points=cv2.triangulatePoints(P,Q,pnorm[keep].T,qnorm[keep].T)
   xyz=(points[:3]/points[3]).T;xyz2=xyz@R.T+t.ravel()
   keep3=(angles>.5)&np.isfinite(xyz).all(axis=1)&(xyz[:,2]>0)&(xyz2[:,2]>0)
   pixels=np.round(pts[keep]).astype(int)
   colors=ia[np.clip(pixels[:,1],0,ia.shape[0]-1),np.clip(pixels[:,0],0,ia.shape[1]-1)]
   pairname=a[-5]+'-'+b[-5]
   with (out/(pairname+'.ply')).open('w') as file:
    file.write('ply\nformat ascii 1.0\ncomment unscaled diagnostic points in camera-1 coordinates; not a survey\nelement vertex '+str(int(keep3.sum()))+'\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
    for p,c in zip(xyz[keep3],colors[keep3]):file.write(' '.join([f'{v:.6f}' for v in p]+[str(int(v)) for v in c])+'\n')
   row['sparse_points_with_ray_angle_over_half_degree']=int(keep3.sum())
   if keep3.any():
    pred1=xyz[keep3,:2]/xyz[keep3,2,None]
    pred2=xyz2[keep3,:2]/xyz2[keep3,2,None]
    errors=np.r_[np.linalg.norm((pred1-pnorm[keep][keep3])*fa,axis=1),np.linalg.norm((pred2-qnorm[keep][keep3])*fb,axis=1)]
    row['reprojection_median_px']=round(float(np.median(errors)),3)
    row['reprojection_p90_px']=round(float(np.percentile(errors,90)),3)
 stats.append(row);print(row,flush=True)
 # Draw up to 100 of the strongest mutual matches with epipolar support.
 selected=[m for m,k in zip(matches,fmask) if k][::max(1,int(fmask.sum())//100)]
 vis=cv2.drawMatches(cv2.cvtColor(ia,cv2.COLOR_RGB2BGR),ka,cv2.cvtColor(ib,cv2.COLOR_RGB2BGR),kb,selected,None,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
 cv2.imwrite(str(out/(a[-5]+'-'+b[-5]+'.jpg')),vis)
(out/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
