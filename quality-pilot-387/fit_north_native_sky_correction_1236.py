"""Correct false conflict between low-res semantic panorama labels and
native connected sky before fitting north context mass candidates.
Frozen street roof 1223 is preserved. Five source viewpoints fit, two
distinct training checks gate selection, original whole photo reserves
used only after selection. Remote-sensing height estimates weak priors."""
from pathlib import Path
import json, numpy as np,cv2
from scipy.ndimage import minimum_filter,maximum_filter,uniform_filter
from PIL import Image,ImageDraw
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0].replace('height-trial.in','native-height-1236.in').replace('height-trial.out','native-height-1236.out'),'1200 shared training/raster','exec'))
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
# GloBFP direct tall heights rejected; old 2020 footprint/relative low-mass
# data motivates candidate range only. Parent 90 includes distinct tower 86.
ids=[90,101,110]
glo={r['sceneIndex']:r for r in json.load(open(d/'globfp-1208-public.json'))['rows'] if r['sceneIndex'] is not None};result=[];selected={};allCandidates={}
for i in ids:
 orig=current.get(i,D[i]);V=np.asarray(orig['V']);baseY=float(V[:,1].min());top=float(V[:,1].max());est=glo[i]['best']['heightM'];H=[top]
 H+=list(np.arange(max(12,baseY+est*.6),top-1,6))
 H += [baseY+est,baseY+est*1.25,baseY+est*1.6,baseY+est*2.0]
 if i==90:H+=[18,28,38,45,55,65,75]
 A=raster(current,train);ops=[]
 for h in sorted(set(round(float(v),1) for v in H if 10<v<top-2)):
  v=V.copy();v[:,1]=np.where(v[:,1]>baseY+.5,baseY+(v[:,1]-baseY)*(h-baseY)/(top-baseY),v[:,1]);c={'object':orig['object'],'V':v.tolist(),'F':orig['F'],'method':'Native connected-sky evidence + older independent height candidates; constrained current footprint'}
  B=raster({**current,i:c},train);rr=score(B,A,i,train);f=aggregate(rr,fitkeys);ch=aggregate(rr,checkkeys);obj=f['falseSkyRemoved']-2.5*max(0,f['buildingOverlapLost'])
  # Require true building occupancy retention or strong 4:1 benefit over any
  # lost non-sky evidence AND confirm on separate source check positions.
  def good(s,amount):return s['falseSkyRemoved']>amount and s['buildingOverlapLost']<max(25,.025*s['priorBuildingOverlap'],s['falseSkyRemoved']/4.0)
  ok=good(f,100) and good(ch,40) and obj>0
  ops.append({'heightM':h,'fit':f,'check':ch,'objective':obj,'qualified':bool(ok),'geom':c})
 chosen=max([a for a in ops if a['qualified']],key=lambda a:a['objective'],default=None)
 if chosen:current[i]=chosen['geom'];selected[i]=chosen['geom'];print('1236 selected',i,chosen['heightM'],chosen['fit'],chosen['check'],flush=True)
 result.append({'id':i,'object':orig['object'],'priorRoofY':top,'weak2020HeightM':est,'selectedRoofY':chosen['heightM'] if chosen else None,'trials':[ {k:v for k,v in a.items() if k!='geom'} for a in ops]})
# Independent whole-photo reserve occupancy after candidate selection.
A=raster(baseline,Q);B=raster(current,Q);metrics=[];proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof);j=0
for q in Q:
 k=q['name'];sky,bld=maps[k];aa,bb=A[k],B[k];M=np.isin(aa,list(selected))|np.isin(bb,list(selected));prior=aa>=0;new=bb>=0;metrics.append({'case':k,'role':q['role'],'priorNativeSkyOccupied':int((sky&M&prior).sum()),'candidateNativeSkyOccupied':int((sky&M&new).sum()),'priorGlobalBuildingOverlap':int((bld&prior).sum()),'candidateGlobalBuildingOverlap':int((bld&new).sum())})
 if q['role']=='holdout':
  im=np.array(Image.open(base/(k+'-private.png')).convert('RGB'))
  for i,rr in enumerate([None,aa,bb]):
   x=im.copy()
   if rr is not None:
    m=sky&M&(rr>=0);x[m]=np.uint8(.25*x[m]+.75*np.array([255,30,50]));lost=bld&M&(rr<0);x[lost]=np.uint8(.25*x[lost]+.75*np.array([20,230,230]))
   pic=Image.fromarray(x);pic.thumbnail((500,330));proof.paste(pic,(i*500,j*350));dr.text((i*500+3,j*350+330),k+' | '+['source','prior','native-sky fit'][i],fill='white')
  j+=1
(d/'native-roof-1236-private.json').write_text(json.dumps({str(k):v for k,v in selected.items()}));(d/'native-roof-1236-public.json').write_text(json.dumps({'skyLabelAudit':maskRows,'trials':result,'selectedObjects':list(selected),'wholePhotoGeometryComparison':metrics,'limits':'Connected native sky diagnostic is conservative but not direct geometry survey. Five training fit, two distinct source checks, whole photos evaluated afterward. Actual rendered validation required.'},indent=2));proof.save(d/'native-roof-1236-proof-private.jpg',quality=94);print('1236 FINAL',list(selected),metrics,flush=True)
