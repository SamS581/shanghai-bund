import numpy as np,cv2,json
from pathlib import Path
a=Path('stereo-input/dvtor-2026/day.jpg')
b=Path('stereo-input/skyline-multiview/july1.jpg')
names=[a,b];images=[];keys=[];des=[];sift=cv2.SIFT_create(nfeatures=12000,contrastThreshold=.012)
for path in names:
 im=cv2.imread(str(path));s=1800/max(im.shape[:2]);im=cv2.resize(im,None,fx=s,fy=s,interpolation=cv2.INTER_AREA);g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 # Exclude most water and sky, retain broad city silhouette.
 mask=np.zeros(g.shape,np.uint8);mask[int(.09*g.shape[0]):int(.83*g.shape[0]),:]=255
 k,d=sift.detectAndCompute(g,mask);images.append(im);keys.append(k);des.append(d);print(path,im.shape,len(k),flush=True)
matcher=cv2.BFMatcher()
out=[]
for i,j in [(0,1)]:
 ab=matcher.knnMatch(des[i],des[j],2);ba=matcher.knnMatch(des[j],des[i],2)
 forward={m.queryIdx:m.trainIdx for m,n in ab if m.distance<.78*n.distance}
 back={m.queryIdx:m.trainIdx for m,n in ba if m.distance<.78*n.distance}
 pairs=[(p,q) for p,q in forward.items() if back.get(q)==p]
 pp=np.array([keys[i][p].pt for p,q in pairs],np.float32);qq=np.array([keys[j][q].pt for p,q in pairs],np.float32)
 F,mask=cv2.findFundamentalMat(pp,qq,cv2.USAC_MAGSAC,1.5,.999,10000);good=mask.ravel().astype(bool);H,hm=cv2.findHomography(pp,qq,cv2.USAC_MAGSAC,2)
 print(i,j,'pairs',len(pairs),'fund inliers',good.sum(),'hom inliers',hm.sum(),flush=True)
 out.append(dict(i=i,j=j,shape0=list(images[i].shape[:2]),shape1=list(images[j].shape[:2]),n=len(pairs),fund_inliers=int(good.sum()),homography_inliers=int(hm.sum()),F=F.tolist(),p=pp[good].tolist(),q=qq[good].tolist()))
Path('stereo-input/skyline-2026-matches.json').write_text(json.dumps(out))
