"""Correct false conflict between low-res semantic panorama labels and
native connected sky before fitting north context mass candidates.
Frozen street roof 1223 is preserved. Five source viewpoints fit, two
distinct training checks gate selection, original whole photo reserves
used only after selection. Remote-sensing height estimates weak priors."""
from pathlib import Path
import json, numpy as np,cv2
from scipy.ndimage import minimum_filter,maximum_filter,uniform_filter
from PIL import Image,ImageDraw
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0].replace('height-trial.in','native-trim-1239.in').replace('height-trial.out','native-trim-1239.out'),'1200 shared training/raster','exec'))
# Start from validated dusk street roof. Preserve its source-fit coordinates.
street=json.load(open(d/'street-roof-1218-private.json'));current.update({int(k):v for k,v in street.items()});baseline=dict(current);originalMaps=dict(maps);maskRows=[]
for q in Q:
 k=q['name'];im=np.array(Image.open(base/(k+'-private.png')).convert('RGB'),'f4')/255;H,W=im.shape[:2];Y,X=np.mgrid[:H,:W];x=(X-W/2)/(W*.5);y=Y/H;sky,bld=maps[k]
 mean=uniform_filter(im,size=(7,7,1));sd=np.sqrt(np.maximum(uniform_filter(im*im,size=(7,7,1))-mean*mean,0)).mean(2);F=np.stack([np.ones_like(x),x,y,x*y,x*x,y*y],-1);valid=(minimum_filter(sky.astype('u1'),size=13)>0)&(y<.67)&(sd<.018);v=F[valid];rgb=im[valid];assert len(rgb)>1500
 coef=np.linalg.lstsq(v[::4],rgb[::4],rcond=None)[0]
 for _ in range(3):
  e=np.abs(v@coef-rgb).mean(1);ok=e<max(.009,np.percentile(e,70)*2.0);coef=np.linalg.lstsq(v[ok][::3],rgb[ok][::3],rcond=None)[0]
 pred=F@coef;err=np.abs(pred-im).mean(2);fiterr=np.abs(v@coef-rgb).mean(1);th=max(.012,min(.025,float(np.percentile(fiterr,90)*2.5)));native=(err<th)&(sd<.012)&(y<.67);native=minimum_filter(native.astype('u1'),size=3)>0
 # Connected to unmistakable open native sky: use class-10 sky as seeds,
 # top crop boundary and conservative small closing, not arbitrary blue walls.
 m=cv2.morphologyEx((native|sky).astype('u1'),cv2.MORPH_CLOSE,np.ones((3,3),'u1'));n,L,stats,cc=cv2.connectedComponentsWithStats(m,connectivity=8);seed=np.unique(L[:max(4,int(H*.05))]);seed=seed[seed>0];conn=np.isin(L,seed);native=conn&native;newSky=sky|native;newBld=bld&~(maximum_filter(native.astype('u1'),size=3)>0);maps[k]=(newSky,newBld);maskRows.append({'case':k,'role':q['role'],'originalSky':int(sky.sum()),'addedConnectedNativeSky':int((native&~sky).sum()),'semanticBuildingSkyConflict':int((native&bld).sum()),'skyFitMAE':float(fiterr.mean())})
 # Save fixed diagnostics for actual-render region scoring, not scene textures.
 if q['role']=='train':np.savez_compressed(d/(k+'-native1236-mask.npz'),sky=newSky,building=newBld)
FIT=[q for q in train if q['name'] in fitkeys];CHECK=[q for q in train if q['name'] in checkkeys]
# Conservative held-out-independent source mesh trimming on localized faces.
ids=[90,101,110]
def subdivide(V,F,step):
 out=[]
 for face in F:
  vv=V[np.array(face)]
  for j in range(1,len(vv)-1):
   a,b,c=vv[0],vv[j],vv[j+1];m=max(np.linalg.norm(a-b),np.linalg.norm(b-c),np.linalg.norm(c-a));n=max(1,int(np.ceil(m/step)))
   # Uniform barycentric tessellation on triangle; no vertex interpolation beyond original plane.
   for u in range(n):
    for v in range(n-u):
     f=lambda x,y:a+(b-a)*(x/n)+(c-a)*(y/n)
     out.append([f(u,v),f(u+1,v),f(u,v+1)])
     if u+v<n-1:out.append([f(u+1,v),f(u+1,v+1),f(u,v+1)])
 return np.asarray(out,dtype='f4')
def votes(T,views):
 # Require sky at triangle centroid AND all three vertices (several
 # independent source rays), not just a center sample.
 points=np.concatenate([T,T.mean(1,keepdims=True)],axis=1);S=np.zeros(len(T),'i2');B=S.copy();N=S.copy()
 for q in views:
  R=np.asarray(q['R']);C=np.asarray(q['C']);F=q['F'];h,w=q['shape'];r=(points-C)@R.T;X=np.rint(r[...,0]/np.maximum(r[...,2],.1)*F+w/2-.5).astype(int);Y=np.rint(r[...,1]/np.maximum(r[...,2],.1)*F+h/2-.5).astype(int);OK=(r[...,2]>2)&(X>=0)&(X<w)&(Y>=0)&(Y<h);X=np.clip(X,0,w-1);Y=np.clip(Y,0,h-1);sm,bm=maps[q['name']];S+=np.all(OK&sm[Y,X],axis=1);B+=np.any(OK&bm[Y,X],axis=1);N+=np.all(OK,axis=1)
 return S,B,N
def rebuild(q,T,mask):
 pts=T[~mask].reshape(-1,3);V,ix=np.unique(np.round(pts,4),axis=0,return_inverse=True);F=ix.reshape(-1,3);return {'object':q['object'],'V':V.tolist(),'F':F.tolist(),'method':'source-supported fixed surface trimming; no viewer dependency'}
A=raster(current,train);sel={};res=[]
for i in ids:
 q=current.get(i,D[i]);V=np.asarray(q['V']);T=subdivide(V,q['F'],2.8);S,B,N=votes(T,FIT);area=.5*np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1)
 candidates=[]
 for threshold in [2,3,4]:
  for max_building in [0,1]:
   rm=(S>=threshold)&(B<=max_building)&(S>=.4*np.maximum(N,1))
   # Never remove bottom floor and below-ground surfaces.
   rm&=T[...,1].min(1)>max(9,V[:,1].min()+8)
   if not rm.any():continue
   c=rebuild(q,T,rm);Bv=raster({**current,i:c},train);rr=score(Bv,A,i,train);f=aggregate(rr,fitkeys);ch=aggregate(rr,checkkeys);obj=f['falseSkyRemoved']-2*max(f['buildingOverlapLost'],0)
   good=f['falseSkyRemoved']>40 and ch['falseSkyRemoved']>20 and f['buildingOverlapLost']<max(25,.01*f['priorBuildingOverlap'],f['falseSkyRemoved']/5) and ch['buildingOverlapLost']<max(25,.015*ch['priorBuildingOverlap'],ch['falseSkyRemoved']/5)
   candidates.append({'skyVotes':threshold,'maxBuildingVotes':max_building,'removedTriangles':int(rm.sum()),'removedSurfaceM2':float(area[rm].sum()),'fit':f,'check':ch,'objective':obj,'qualifies':bool(good),'geometry':c})
 best=max([a for a in candidates if a['qualifies']],key=lambda a:a['objective'],default=None)
 if best:
  current[i]=best['geometry'];sel[i]=best['geometry'];A=raster(current,train)
 res.append({'id':i,'trianglesBefore':len(T),'candidates':[{k:v for k,v in c.items() if k!='geometry'} for c in candidates],'selected':bool(best)})
 print('1239',i,'selected',None if best is None else {k:v for k,v in best.items() if k!='geometry'},flush=True)
A=raster(baseline,Q);B=raster(current,Q);metrics=[];proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof);j=0
for q in Q:
 k=q['name'];s,b=maps[k];a1=A[k];a2=B[k];M=np.isin(a1,list(sel))|np.isin(a2,list(sel));metrics.append({'case':k,'role':q['role'],'priorFalseSky':int((s&M&(a1>=0)).sum()),'candidateFalseSky':int((s&M&(a2>=0)).sum()),'priorTotalBuildingOverlap':int((b&(a1>=0)).sum()),'candidateTotalBuildingOverlap':int((b&(a2>=0)).sum())})
 if q['role']=='holdout':
  im=np.array(Image.open(base/(k+'-private.png')).convert('RGB'))
  for n,imID in enumerate([None,a1,a2]):
   v=im.copy()
   if imID is not None:
    m=s&(imID>=0)&M;v[m]=np.uint8(.25*v[m]+.75*np.array([255,30,60]));lost=b&(imID<0)&M;v[lost]=np.uint8(.25*v[lost]+.75*np.array([0,230,255]))
   cell=Image.fromarray(v);cell.thumbnail((500,330));proof.paste(cell,(n*500,j*350));dr.text((n*500+3,j*350+330),k+' | '+['source','prior occupied sky','trimmed candidate'][n],fill='white')
  j+=1
(d/'native-surface-trim-1239-private.json').write_text(json.dumps({str(k):v for k,v in sel.items()}));(d/'native-surface-trim-1239-public.json').write_text(json.dumps({'results':res,'selectedObjects':list(sel),'wholePhotoEvaluation':metrics,'limits':'Fixed world mesh surface trimming from corrected native connected-sky training votes, not a direct survey or actual rendered comparison. Two distinct training check positions; whole-photo reserves used only after selection.'},indent=2));proof.save(d/'native-surface-trim-1239-proof-private.jpg',quality=93);print('1239 FINAL',list(sel),metrics,flush=True)
