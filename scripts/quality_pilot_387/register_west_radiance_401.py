"""Register actual training dusk projected texture to the sharper existing
native atlas using robust image features. Reject ambiguous/implausible
homographies before integrating; preserve original geometry UVs."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image
cv2.setNumThreads(2);root=Path('quality-pilot-387');out=root/'registered-west-401';out.mkdir(exist_ok=True)
names={('178407325',1):'hsbc-facade.webp',('178407325',5):'hsbc-crown.webp',('178408810',4):'telegraph-facade.webp',('178408820',4):'merchants-facade.webp'}
results=[]
for (id,j),name in names.items():
 p=root/'assets/native-facades'/name
 if not p.is_file():p=Path('bund-repo/public/facades')/name
 if not p.is_file():continue
 native=np.asarray(Image.open(p).convert('RGB'));obs=np.asarray(Image.open(root/'native-west-395'/f'{id}-{j}-dusk.png').convert('RGBA'));H,W=obs.shape[:2];ref=cv2.resize(native,(W,H),interpolation=cv2.INTER_AREA)
 clahe=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8));gray=lambda a:clahe.apply(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY))
 sf=cv2.SIFT_create(nfeatures=5000,contrastThreshold=.015);k1,d1=sf.detectAndCompute(gray(obs[:,:,:3]),np.uint8(obs[...,3]>220)*255);k2,d2=sf.detectAndCompute(gray(ref),None);bf=cv2.BFMatcher()
 if d1 is None or d2 is None:continue
 a=bf.knnMatch(d1,d2,k=2);b=bf.knnMatch(d2,d1,k=2);back={m.queryIdx:m.trainIdx for m,n in b if m.distance<.8*n.distance};matches=[m for m,n in a if m.distance<.8*n.distance and back.get(m.trainIdx)==m.queryIdx]
 rec={'id':id,'part':j,'matches':len(matches)}
 if len(matches)<12:results.append({**rec,'accepted':False,'reason':'too few reciprocal'});continue
 x=np.float32([k1[m.queryIdx].pt for m in matches]);y=np.float32([k2[m.trainIdx].pt for m in matches]);M,inlier=cv2.findHomography(x,y,cv2.USAC_MAGSAC,3.5)
 if M is None:results.append({**rec,'accepted':False,'reason':'no consensus'});continue
 keep=inlier.ravel()>0;pred=cv2.perspectiveTransform(x[None],M)[0];err=np.linalg.norm(pred-y,axis=1);inlierCount=int(keep.sum());spans=np.ptp(x[keep],axis=0)/[W,H] if keep.any() else [0,0];corn=np.float32([[0,0],[W,0],[W,H],[0,H]]);mapped=cv2.perspectiveTransform(corn[None],M)[0];bounds=np.max(np.abs((mapped-corn)/[W,H]));accepted=inlierCount>=16 and min(spans)>.28 and bounds<.27 and np.median(err[keep])<2.5
 rec.update({'inliers':inlierCount,'inlierMedianPx':float(np.median(err[keep])) if keep.any() else None,'inlierSpan':list(spans),'maximumNormalizedCornerShift':float(bounds),'accepted':bool(accepted),'homography':M.tolist()})
 results.append(rec)
 if accepted:
  Hh,Ww=native.shape[:2];S=np.diag([Ww/W,Hh/H,1.]);warped=cv2.warpPerspective(obs,S@M,(Ww,Hh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT);Image.fromarray(warped).save(out/f'{id}-{j}-registered.png',compress_level=4)
 print(rec,flush=True)
(out/'report.json').write_text(json.dumps({'results':results,'limits':'Cross-source registration from existing licensed native texture and actual frozen train dusk projection; no benchmark image used. Accepted only if inlier spread and corner displacement plausible.'},indent=2))
