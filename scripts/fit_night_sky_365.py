"""Train-only urban sky haze radiance model from owner photos, not a generated
sky/photo billboard. Conservative above-architecture pixels, median across
views, smoothly blend to previous sky outside supported angular domain.
Whole-photo holdouts excluded from fit and used only to measure sky region."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt,gaussian_filter
cv2.setNumThreads(1);root=Path('private-night-train');hr=Path('private-night-holdout');out=Path('night-sky-fit-365');out.mkdir(exist_ok=True);E=Rotation.from_rotvec(json.load(open('night-structure-355/camera-correction-private.json'))['rotvec']).as_matrix();views=json.load(open(root/'manifest.json'))['views'];prior=np.array(Image.open('release354/Full-scene/night-sky.png').convert('RGB'),dtype='f4')/255
# 2 degree angular bins, east azimuth is around 90 degrees, latitude north-up.
H,W=90,180;maps=[];reports=[]
def data(q,root,role):
 name=q['name'];im=np.array(Image.open(root/role/'images'/name).convert('RGB'),dtype='f4')/255;mk=np.array(Image.open(root/role/'masks'/(name+'.png')))>0;hh,ww=mk.shape;top=np.argmax(mk,axis=0);has=mk.any(0);# columns lacking an architecture mask are NOT valid sky evidence
 top=np.minimum(top,np.quantile(top[has],.8)) if has.any() else top;Y,X=np.mgrid[0:hh:4,0:ww:4];safe=has[X]&(Y<top[X]-28)&(Y>8)&(X>8)&(X<ww-8);# reject highlights/bright cloud edge motion but preserve low freq gradient
 rgb=im[Y,X];safe&=(rgb.max(2)<.65)&(rgb.max(2)-rgb.min(2)<.30);K=np.array(q['K']);R=E@Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();ray=np.stack([(X-K[0,2])/K[0,0],(Y-K[1,2])/K[1,1],np.ones_like(X)],-1)@R;ray/=np.linalg.norm(ray,axis=2,keepdims=True);az=(np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi)+1)%1;el=np.arcsin(np.clip(ray[...,1],-1,1))/np.pi+.5;safe&=(el>.505);return rgb,az,el,safe
for q in views:
 assert q['role']=='train';rgb,az,el,safe=data(q,root,'train');x=np.floor(az[safe]*W).astype(int)%W;y=np.clip(np.floor((1-el[safe])*H).astype(int),0,H-1);k=y*W+x;A=np.full((H*W,3),np.nan,'f4');ids=np.unique(k)
 for n in ids:
  sel=k==n
  if sel.sum()>=4:A[n]=np.median(rgb[safe][sel],axis=0)
 maps.append(A.reshape(H,W,3));reports.append({'skySamples':int(safe.sum()),'supportedBins':int(np.isfinite(A[:,0]).sum())})
A=np.stack(maps);support=np.sum(np.isfinite(A[...,0]),axis=0);import warnings
with warnings.catch_warnings():warnings.simplefilter('ignore');med=np.nanmedian(A,axis=0)
valid=support>=2;assert valid.any();# smooth only observed cells with support-normalized Gaussian
weight=np.where(valid,np.minimum(support,4),0).astype('f4');sm=np.stack([gaussian_filter(np.nan_to_num(med[...,c])*weight,1.2,mode=('nearest','wrap'))/np.maximum(gaussian_filter(weight,1.2,mode=('nearest','wrap')),1e-5) for c in range(3)],axis=2);dist,ix=distance_transform_edt(~valid,return_indices=True);actual=sm[ix[0],ix[1]];blend=np.clip(1-dist/12,0,1);blend=blend*blend*(3-2*blend);# complete angular sky texture at previous size, no hard seams
hh,ww=prior.shape[:2];act=cv2.resize(actual,(ww,hh),interpolation=cv2.INTER_LINEAR);w=cv2.resize(blend,(ww,hh),interpolation=cv2.INTER_LINEAR)[...,None];new=prior*(1-w)+act*w;new=np.clip(new,0,1).astype('f4');Image.fromarray(np.uint8(new*255+.5)).save(out/'night-sky-haze-365.png');rows=[]
for q in json.load(open(hr/'manifest.json'))['views']:
 assert q['role']=='holdout';rgb,az,el,safe=data(q,hr,'holdout');ux=(az*ww-.5).astype('f4');uy=((1-el)*hh-.5).astype('f4');a=cv2.remap(prior,ux,uy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);b=cv2.remap(new,ux,uy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);support2=cv2.remap(w[...,0],ux,uy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);fixed=safe&(support2>.65);rows.append({'skySamples':int(safe.sum()),'fixedSupportedSamples':int(fixed.sum()),'baselineMAE':float(abs(a[fixed]-rgb[fixed]).mean()),'candidateMAE':float(abs(b[fixed]-rgb[fixed]).mean()),'wholeSkyBaselineMAE':float(abs(a[safe]-rgb[safe]).mean()),'wholeSkyCandidateMAE':float(abs(b[safe]-rgb[safe]).mean())})
report={'trainingViews':len(views),'trainingSkySamples':sum(x['skySamples'] for x in reports),'angularBinsTwoOrMoreSources':int(valid.sum()),'supportedAzElDeg':[float(np.min(np.where(valid)[1])*2),float(np.max(np.where(valid)[1])*2),float(90-np.max(np.where(valid)[0])*2),float(90-np.min(np.where(valid)[0])*2)],'holdouts':rows,'limits':'Only low-frequency image-radiance sky haze where corroborated by owner training frames; smoothly blends to prior outside supported angular directions. Not a complete sky measurement or physical exposure calibration.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
