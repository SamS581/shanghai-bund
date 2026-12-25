"""Full-route preparation of original TRAIN-only local distant appearance
sources. No heldout photo, synthetic color, or camera-dependent baked render.
Each calibrated far-only image has separately inferred depth proxy, lamp
occlusion and observed sky mask; water is observed radiance, not a static
texture measurement. For future tested local interpolation only."""
import json,math,cv2,numpy as np,sys,time
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
import importlib.util
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'skyline-route-525';out.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('source',p/'prepare_skyline_sweep_502.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2])
# Prioritize the four nearest TRAIN cameras for predeclared test stations,
# then finish the remaining route. Ordering affects processing time only.
priority=[]
for z in [-40.70,229.18,92.93,142.73,29.97,69.38]:
 for q in sorted(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))[:4]:
  if q['id'] not in {x['id'] for x in priority}:priority.append(q)
poses=priority+[q for q in poses if q['id'] not in {x['id'] for x in priority}]

F=np.load(p/'skyline-anchor-fusion-512/fused-world-samples-private.npz');P=F['points']
anchors=json.load(open(p/'rail-lamp-anchors-497.json'));W,H=2048,1024;f=W/(2*math.tan(math.radians(95)/2));cy=H*.77
Y,X=np.mgrid[:H,:W];xx=(X/W-.5).astype('f4');yy=(Y/H-.5).astype('f4');Bfull=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1)
def save_rgba(A,alpha,file):
 Image.fromarray(np.dstack([A,np.uint8(alpha)])).save(file,'WEBP',quality=97,method=3,exact=True)
rows=[];start=time.time()
if (out/'manifest-private.json').exists():rows=json.load(open(out/'manifest-private.json'))['sources']
done={q['sourceId'] for q in rows}
for q in poses:
 k=q['id'];C=np.asarray(q['cameraLocalM']);files=[out/(k+s) for s in ('-city.webp','-water.webp','-confidence.png','-depth-private.npz')]
 if k in done and all(f.exists() and f.stat().st_size>100 for f in files):continue
 A,L=mod.prepare(q,W,H);rgb=A.astype('f4')
 # Conservative distant building prior only. Exclude semantic poles, signs,
 # fence, vehicles and people, then repair native edges against actual sky.
 m=np.isin(L,[2,3,8,9])&(Y<cy+17);coarse=cv2.resize(m.astype('u1'),(W//2,H//2),interpolation=cv2.INTER_NEAREST)>0;small=cv2.resize(A,(W//2,H//2),interpolation=cv2.INTER_AREA)
 mask=np.zeros((H//2,W//2),'u1');band=cv2.dilate(coarse.astype('u1'),np.ones((9,9),'u1'))>0;sure=cv2.erode(coarse.astype('u1'),np.ones((5,5),'u1'))>0
 mask[band]=cv2.GC_PR_BGD;mask[coarse]=cv2.GC_PR_FGD;mask[sure]=cv2.GC_FGD;mask[int(cy/2+12):]=cv2.GC_BGD
 bg=np.zeros((1,65),np.float64);fg=bg.copy();cv2.grabCut(small,mask,None,bg,fg,2,cv2.GC_INIT_WITH_MASK);alpha=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]);native=cv2.resize(alpha.astype('f4'),(W,H),interpolation=cv2.INTER_LINEAR)>.45
 sel=(Y<.64*H)&(L==10)&(~cv2.dilate(native.astype('u1'),np.ones((13,13),'u1')).astype(bool))&(Y%8==0)&(X%8==0)
 B=Bfull[sel];c=rgb[sel];keep=np.ones(len(c),bool)
 if len(c)>200:
  for _ in range(3):
   w=np.linalg.lstsq(B[keep],c[keep],rcond=None)[0];e=np.linalg.norm(B@w-c,axis=1);keep=e<np.percentile(e,85)
  diff=np.mean(np.abs(rgb-Bfull@w),axis=-1)
  near=cv2.dilate(native.astype('u1'),np.ones((13,13),'u1'))>0
  native[Y<.75*H]&=diff[Y<.75*H]>7;native|=near&(diff>22)&(Y<.75*H)
 else:diff=np.full((H,W),100,'f4')
 # Predict near lamp x positions from independently measured/anchored solid
 # lamp poles, then confirm actual bright core in source image. No arbitrary
 # mask for unobserved lamps. Prediction y is intentionally tolerant.
 expected=[]
 for a in anchors:
  lo,hi=np.array(a['lo']),np.array(a['hi']);mid=(lo+hi)/2;V=np.array([mid[0],hi[2]+.25,-mid[1]])-C
  if V[0]<1:continue
  u=f*V[2]/V[0]+W/2;v=cy-f*V[1]/V[0]
  if -30<u<W+30 and 450<v<950:expected.append((u,v))
 bright=((A.min(-1)>232)&(A.max(-1)>247)&(Y>500)&(Y<850)).astype('u1');n,lab,st,cent=cv2.connectedComponentsWithStats(bright,8);occ=np.zeros((H,W),'u1');found=0
 for j in range(1,n):
  x,y,ww,hh,area=st[j];cx,cy0=cent[j]
  if area<170 or ww<8 or hh<8:continue
  if not any(abs(cx-u)<65 and abs(cy0-v)<160 for u,v in expected):continue
  cv2.ellipse(occ,(int(cx),int(cy0)),(max(25,int(ww*.7+18)),max(35,int(hh*.65+25))),0,0,360,255,-1);found+=1
 # Known nearby semantic poles, persons and vehicles excluded conservatively.
 nearOcc=cv2.dilate(np.isin(L,[4,5,6,7,11,12,13,14,15,16,17,18]).astype('u1'),np.ones((7,7),'u1'))>0
 # Avoid clearing entire far skyline by restricting semantic exclusions to
 # bottom 38% (where actual near occluders intersect city).
 occ[(Y>H*.62)&nearOcc]=255
 native &= occ==0;alpha=cv2.GaussianBlur(np.uint8(native)*255,(3,3),.55);save_rgba(A,alpha,files[0])
 sky=(diff<7)&(Y<.75*H)&(~native)&(occ==0)
 # confidence channels: sky, near occlusion, city source alpha.
 Image.fromarray(np.dstack([np.uint8(sky)*255,occ,alpha])).save(files[2],compress_level=4)
 water=(L==0)&(Y>int(cy)+16)&(Y<int(H*.995))&(occ==0);water=cv2.erode(water.astype('u1'),np.ones((7,7),'u1'));n,lab,st,_=cv2.connectedComponentsWithStats(water,8);ok=np.zeros(n,bool);ok[1:]=st[1:,4]>1000;water=ok[lab];save_rgba(A,cv2.GaussianBlur(np.uint8(water)*255,(7,7),1.4),files[1])
 # Source-local world-X proxy derived ONLY from existing cross-supported 3D
 # cloud; depth fill isn't a reconstruction of missing surfaces.
 d=P-C;u=f*d[:,2]/d[:,0]+W/2-.5;v=cy-f*d[:,1]/d[:,0]-.5;ix=np.rint(u/2).astype('i4');iy=np.rint(v/2).astype('i4');ok=(d[:,0]>360)&(ix>=0)&(ix<W//2)&(iy>=0)&(iy<H//2);ids=np.flatnonzero(ok);mask2=cv2.resize(native.astype('u1'),(W//2,H//2),interpolation=cv2.INTER_NEAREST)>0
 ids=ids[mask2[iy[ids],ix[ids]]];zbuf=np.full((H//2,W//2),np.inf,'f4');np.minimum.at(zbuf,(iy[ids],ix[ids]),P[ids,0]);known=np.isfinite(zbuf)
 if known.any():
  dist,nn=distance_transform_edt(~known,return_indices=True);Z=zbuf[tuple(nn)];Z=cv2.GaussianBlur(cv2.medianBlur(np.clip(Z,390,1900).astype('f4'),5),(0,0),2)
 else:Z=np.full(zbuf.shape,900,'f4')
 # Store only half-resolution 0.25 m quantized smooth proxy plus support.
 np.savez_compressed(files[3],worldXQuarterM=np.uint16(np.rint(Z*4)),support=known)
 row={'sourceId':k,'role':'train','C':C.tolist(),'nativeSize':[W,H],'cityPixels':int(native.sum()),'waterPixels':int(water.sum()),'nearLampMasks':found,'depthSupportPixels':int(known.sum())}
 rows=[x for x in rows if x['sourceId']!=k];rows.append(row);rows.sort(key=lambda q:q['C'][2]);(out/'manifest-private.json').write_text(json.dumps({'sources':rows,'limits':'All source photos TRAIN. Source view-dependent, far-only radiance proxy; interpolated missing geometry, incomplete alternate lighting and occlusions. Must validate actual walking views.'},indent=2));print(len(rows),len(poses),k,'lamp',found,'seconds',round(time.time()-start,1),flush=True)
