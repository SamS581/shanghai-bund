"""Carve approximate stepped mass envelopes, not uniform roof lowering.
Trace 5 training camera sky silhouettes through the mapped footprint;
preserve locally supported stereo heights. Try conservative thresholds,
choose only where two separate training checks maintain building overlap.
Final whole-photo reserves are unmodified geometry diagnostics."""
from pathlib import Path
import numpy as np,json,cv2
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
p0=Path('quality-pilot-387');src=(p0/'fit_white_panel_heights_1200.py').read_text();exec(compile(src.split('trials=[];selected={}')[0],'1200 shared training and raster','exec'))
FIT=[q for q in train if q['name'] in fitkeys];trials=[];selected={};step=4.
def build_geometry(q,i,xx,zz,valid,H,baseY):
 V=[];F=[];lookup={}
 def face(points):
  arr=[]
  for x,y,z in points:
   key=(round(float(x),5),round(float(y),5),round(float(z),5))
   if key not in lookup:lookup[key]=len(V);V.append(list(key))
   arr.append(lookup[key])
  F.append(arr)
 for a,b in np.argwhere(valid):
  x=xx[b];z=zz[a];h=float(H[a,b]);x0=x-step/2;x1=x+step/2;z0=z-step/2;z1=z+step/2
  face([(x0,h,z0),(x0,h,z1),(x1,h,z1),(x1,h,z0)])
  for da,db,edge in [(-1,0,[(x0,z0),(x1,z0)]),(1,0,[(x1,z1),(x0,z1)]),(0,-1,[(x0,z1),(x0,z0)]),(0,1,[(x1,z0),(x1,z1)])]:
   aa=a+da;bb=b+db;h2=float(H[aa,bb]) if 0<=aa<len(zz) and 0<=bb<len(xx) and valid[aa,bb] else baseY
   if h2>=h-.1:continue
   (u0,v0),(u1,v1)=edge;face([(u0,h2,v0),(u0,h,v0),(u1,h,v1),(u1,h2,v1)])
 return {'object':q['object'],'V':V,'F':F,'method':'4m stepped column visual hull from training-only sky votes and local supported stereo height'}
for i in [25,110,101,90]:
 orig=D[i];v=np.asarray(orig['V']);top=float(v[:,1].max());baseY=float(v[:,1].min());poly=cv2.convexHull(v[:,[0,2]].astype('f4')).reshape(-1,2);xx=np.arange(v[:,0].min()+step/2,v[:,0].max(),step);zz=np.arange(v[:,2].min()+step/2,v[:,2].max(),step);X,Z=np.meshgrid(xx,zz);valid=np.array([cv2.pointPolygonTest(poly,tuple(map(float,a)),False)>=0 for a in np.stack([X,Z],-1).reshape(-1,2)]).reshape(X.shape)
 if valid.sum()<10:continue
 yy=np.arange(baseY+step,top+step*.5,step);P3=np.stack(np.broadcast_arrays(X[...,None],yy,Z[...,None]),-1);skyVotes=np.zeros(P3.shape[:-1],np.uint8);eligible=np.zeros_like(skyVotes);support=np.full(X.shape,baseY,'f4')
 # Local high point support with generous horizontal radius to preserve measured
 # facade surfaces, including points near exact footprint edge.
 inside=np.array([cv2.pointPolygonTest(poly,tuple(map(float,a)),True)>=-2 for a in P[:,[0,2]]]);C=P[inside]
 if len(C):
  tree=cKDTree(C[:,[0,2]])
  for a,b in np.argwhere(valid):
   near=tree.query_ball_point([X[a,b],Z[a,b]],step*1.7)
   if len(near)>=2:support[a,b]=min(top,float(np.percentile(C[near,1],95))+2.)
 for q in FIT:
  R=np.asarray(q['R']);c=np.asarray(q['C']);f=q['F'];hh,ww=q['shape'];v0=(P3-c)@R.T;xx0=np.rint(v0[...,0]/np.maximum(v0[...,2],.1)*f+ww/2).astype(int);yy0=np.rint(v0[...,1]/np.maximum(v0[...,2],.1)*f+hh/2).astype(int);ok=(v0[...,2]>2)&(xx0>=0)&(xx0<ww)&(yy0>=0)&(yy0<hh)&valid[...,None];sky=maps[q['name']][0];votes=sky[np.clip(yy0,0,hh-1),np.clip(xx0,0,ww-1)]&ok;skyVotes+=votes;eligible+=ok
 A=raster(current,train);cand=[]
 for th in (2,3,4):
  for protection in (True,False):
   # protect strong stereo local evidence always; secondary setting changes
   # margin only, never drop a supported surface below its local height.
   conflict=(skyVotes>=th)&(skyVotes>=.38*np.maximum(eligible,1))
   conflict=conflict&(yy[None,None,:]>support[...,None]+(step if protection else 0.))
   # First two adjacent conflicting sky layers define the roof cap. Restraint
   # against isolated classification errors. Do not change lower podium base.
   double=conflict[...,:-1]&conflict[...,1:];hit=np.any(double,axis=-1);idx=np.argmax(double,axis=-1);H=np.where(hit,yy[np.maximum(idx-1,0)],top).astype('f4');H=np.maximum(H,support);H=np.clip(H,baseY+3,top);Hmed=median_filter(H,size=3);H=np.maximum(support,np.where(valid,np.minimum(H+step,Hmed),H));H=np.clip(H,baseY+3,top)
   if np.mean((top-H)[valid])<1.:continue
   c=build_geometry(orig,i,X[0],Z[:,0],valid,H,baseY);B=raster({**current,i:c},train);rows=score(B,A,i,train);f=aggregate(rows,fitkeys);ch=aggregate(rows,checkkeys);obj=f['falseSkyRemoved']-3*max(0,f['buildingOverlapLost']);qual=(f['falseSkyRemoved']>100 and ch['falseSkyRemoved']>40 and f['buildingOverlapLost']<=max(30,.02*f['priorBuildingOverlap']) and ch['buildingOverlapLost']<=max(30,.025*ch['priorBuildingOverlap']))
   cand.append({'skyVoteThreshold':th,'protectedExtraStep':protection,'meanRoofReductionM':float(np.mean((top-H)[valid])),'meshFaces':len(c['F']),'fit':f,'check':ch,'objective':obj,'qualified':bool(qual),'geom':c})
 best=max([x for x in cand if x['qualified']],key=lambda x:x['objective'],default=None)
 if best:
  selected[i]=best['geom'];current[i]=best['geom'];print('1202 select',i,best['skyVoteThreshold'],best['fit'],best['check'],flush=True)
 trials.append({'id':i,'object':orig['object'],'footprintCells':int(valid.sum()),'localStereoSupportedCells':int((support[valid]>baseY+step).sum()),'trials':[{k:v for k,v in c.items() if k!='geom'} for c in cand],'selected':bool(best)})
A=raster({int(k):v for k,v in G.items()},Q);B=raster(current,Q);ids=list(selected);metrics=[];proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof);j=0
for q in Q:
 key=q['name'];sky,building=maps[key];prev=A[key];now=B[key];M=np.isin(prev,ids)|np.isin(now,ids);metrics.append({'case':key,'role':q['role'],'priorFalseSkyTarget':int((sky&M&(prev>=0)).sum()),'candidateFalseSkyTarget':int((sky&M&(now>=0)).sum()),'priorTotalBuildingOverlap':int((building&(prev>=0)).sum()),'candidateTotalBuildingOverlap':int((building&(now>=0)).sum())})
 if q['role']=='holdout':
  im=np.asarray(Image.open(base/(key+'-private.png')).convert('RGB'))
  for k,a in enumerate([None,prev,now]):
   x=im.copy()
   if a is not None:
    m=sky&(a>=0)&M;x[m]=np.uint8(.25*x[m]+.75*np.array([255,30,60]));lost=building&(a<0)&M;x[lost]=np.uint8(.25*x[lost]+.75*np.array([20,200,240]))
   cell=Image.fromarray(x);cell.thumbnail((500,330));proof.paste(cell,(500*k,350*j));dr.text((500*k+3,350*j+330),key+' | '+['source','prior','stepped visual hull'][k],fill='white')
  j+=1
(d/'hull-1202-private.json').write_text(json.dumps({str(k):v for k,v in selected.items()},indent=2));(d/'hull-1202-public.json').write_text(json.dumps({'trials':trials,'independentGeometryComparison':metrics,'selectedObjects':ids,'limits':'Approximate four-metre stepped mass, semantic multiview sky carving, local stereo protection, training-only fit. Unobserved object geometry not a survey. Actual render and mode compatibility pending.'},indent=2));proof.save(d/'hull-1202-proof-private.jpg',quality=93);print('1202 complete',ids,metrics,flush=True)
