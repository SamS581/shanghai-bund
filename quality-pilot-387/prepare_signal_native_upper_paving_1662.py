"""Native 12.5 mm upper-walk texture candidate. Preserve sharpest
agreeing actual source pixel rather than mean-smearing overlapping
photos. Independent texture-fit check cameras withheld; no whole-photo
holdout claim. Source derivatives kept private."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np,json,cv2,warnings
from pathlib import Path
from PIL import Image
from collections import OrderedDict
warnings.filterwarnings('ignore',message='All-NaN slice encountered');cv2.setNumThreads(1)
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';O=J/'signal-native-upper-paving-1662';O.mkdir(exist_ok=True);F=J/'west-full-feature-refine-1559';A=np.load(F/'west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cams=json.load(open(F/'camera-list-1559-private.json'));M=J/'west-full-masks-1564';files={f.stem:f for d in (J/'original-panoramas-1497',J/'original-panoramas-1504')for f in d.glob('*.jpg')}
D=J/'west-full-ground-hires-1573';a=np.load(D/'full-west-ground-mesh-private.npz');sta=a['stations'];lat=a['lateral'];V=a['V'].reshape(len(sta),len(lat),3);V[:,:,1]+=.035
old=np.array(Image.open(D/'full-west-dusk-candidate-fill-private.png').convert('RGBA'))
s0,s1=225.,265.;u0,u1=-5.,2.35;pitch=.0125;W=int(np.ceil((u1-u0)/pitch));H=int(np.ceil((s1-s0)/pitch));u=u0+(np.arange(W)+.5)*(u1-u0)/W;ss=s0+(np.arange(H)+.5)*(s1-s0)/H
train=[54,55,56,57,58,59,60,61,63,64,65,66,67,69,70,71,72,73,74];held=[62,68];cache=OrderedDict()
def source(i):
 if i in cache:cache.move_to_end(i);return cache[i]
 im=cv2.imread(str(files[cams[i]['id']]),cv2.IMREAD_COLOR);ll=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0)>0;mask=cv2.erode((np.isin(ll,[0,1])&m).astype('u1'),np.ones((3,3),'u1'),iterations=1);cache[i]=(im,mask)
 if len(cache)>4:cache.popitem(last=False)
 return im,mask
def surface(sq):
 is0=np.clip(np.searchsorted(sta,sq)-1,0,len(sta)-2);iu=np.clip(np.searchsorted(lat,u)-1,0,len(lat)-2);t=(sq-sta[is0])/(sta[is0+1]-sta[is0]);v=(u-lat[iu])/(lat[iu+1]-lat[iu]);a=V[is0[:,None],iu[None,:]]*(1-v)[None,:,None]+V[is0[:,None],iu[None,:]+1]*v[None,:,None];b=V[is0[:,None]+1,iu[None,:]]*(1-v)[None,:,None]+V[is0[:,None]+1,iu[None,:]+1]*v[None,:,None];return a*(1-t)[:,None,None]+b*t[:,None,None]
def sample(q,i):
 im,mask=source(i);d=q-C[i];v=d@R[i];dist=np.linalg.norm(v,axis=-1);az=np.mod(np.arctan2(v[...,0],-v[...,2]),2*np.pi)/(2*np.pi);el=.5-np.arcsin(np.clip(v[...,1]/np.maximum(dist,1e-8),-1,1))/np.pi
 def rem(img,mode):return cv2.remap(img,(az*img.shape[1]-.5).astype('f4'),(el*img.shape[0]-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
 cl=rem(im,cv2.INTER_LINEAR)[...,::-1].astype('f4')/255.;valid=(rem(mask,cv2.INTER_NEAREST)>0)&(d[...,1]<-1.9)&(dist<14)&((-d[...,1]/dist)>.28);cl[~valid]=np.nan;return cl,dist,valid
atlas=np.zeros((H,W,4),'u1');provenance=np.full((H,W),-1,'i2');rows=[]
for j in range(0,H,240):
 k=min(j+240,H);sq=ss[j:k];q=surface(sq);center=q[q.shape[0]//2,W//2];indices=sorted(train,key=lambda i:np.linalg.norm(C[i]-center))[:6];cols=[];ds=[];masks=[]
 for i in indices:
  cl,d,mm=sample(q,i);cols.append(cl);ds.append(d);masks.append(mm)
 stack=np.array(cols);dist=np.array(ds);valid=np.array(masks);med=np.nanmedian(stack,0);err=np.nanmean(abs(stack-med[None]),axis=-1);agree=valid&np.isfinite(err)&(err<.105);support=agree.sum(0)>=2
 score=np.where(agree,dist+err*8,1e9);best=np.argmin(score,axis=0);rgb=np.take_along_axis(stack,best[None,...,None],axis=0)[0];rgb=np.nan_to_num(rgb);base=np.broadcast_to(np.stack([(u+8)/16,np.zeros_like(u)],1)[None],(k-j,W,2)).copy();base[...,1]=(sq/sta[-1])[:,None];baseRGB=cv2.remap(old[...,:3],(base[...,0]*old.shape[1]-.5).astype('f4'),(base[...,1]*old.shape[0]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f4')/255.
 # Evaluate only fixed agreeing texture texels eligible in a separate
 # material-fit check source, no new alignment or source selection.
 checks=[]
 for i in held:
  if np.linalg.norm(C[i]-center)>15:continue
  ref,_,eligible=sample(q,i);m=support&eligible;n=int(m.sum())
  if n>100:checks.append({'cameraIndex':i,'fixedTexels':n,'oldRGBMAE':float(np.mean(abs(baseRGB[m]-ref[m]))),'newRGBMAE':float(np.mean(abs(rgb[m]-ref[m])))})
 selected=bool(checks and sum(r['newRGBMAE']*r['fixedTexels']for r in checks)<sum(r['oldRGBMAE']*r['fixedTexels']for r in checks))
 # Selection retains only blocks with separate texture-fit improvement.
 # Unselected raw native mosaic stored separately for inspection.
 atlas[j:k,:,:3]=np.uint8(np.clip(rgb,0,1)*255);atlas[j:k,:,3]=np.uint8(support)*255;provenance[j:k]=np.where(support,np.array(indices)[best],-1)
 rows.append({'stationRangeM':[float(sq[0]),float(sq[-1])],'trainingCameras':indices,'crossSupportedTexels':int(support.sum()),'selectedInValidatedCandidate':selected,'reservedMaterialFitChecks':checks})
 print(j,k,int(support.sum()),selected,checks,flush=True)
Image.fromarray(atlas).save(O/'native-upper-mosaic-all-private.png');chosen=atlas.copy();j=0
for r in rows:
 k=min(j+240,H)
 if not r['selectedInValidatedCandidate']:chosen[j:k,:,3]=0
 j=k
Image.fromarray(chosen).save(O/'native-upper-mosaic-selected-private.png');np.savez_compressed(O/'native-upper-provenance-private.npz',sourceCamera=provenance);rep={'stationRangeM':[s0,s1],'lateralRangeM':[u0,u1],'texelPitchM':pitch,'dimensions':[W,H],'trainingCameras':train,'materialFitReservedCameras':held,'crossSupportedTexels':int((atlas[...,3]>0).sum()),'selectedSupportedTexels':int((chosen[...,3]>0).sum()),'blocks':rows,'limits':'Native color chosen from one agreeing calibrated source for sharpness. Cross-supported not surveyed geometry; pose/grade errors and source occlusions remain. Selection compares separate training-camera photos, not globally withheld originals; old baseline used full training network. No photorealism claim.'};(O/'native-upper-mosaic-public.json').write_text(json.dumps(rep,indent=2))
