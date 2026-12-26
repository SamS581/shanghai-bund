"""Training-only test of false sky occupancy on several mapped north
context volumes identified diagnostically in 1199. Uniform-height
candidates constrained by supported stereo in mapped footprint plus
semantic skyline across distinct source cameras. Existing joint 1091
geometry retained. Do not use the three whole-photo reserves for fitting."""
from pathlib import Path
import json,struct,subprocess,numpy as np,cv2
from scipy.ndimage import minimum_filter
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');base=p/'north-context-1016';d=base/'white-panels-1199';D=json.load(open(base/'actual-north-context-1029-private.json'));G=json.load(open(base/'joint-bank-1091/geometry-1091-private.json'));current={int(k):v for k,v in G.items()};P=np.load(p/'north-city-native-1023/world-points-1023-private.npz')['points'];Q=json.load(open(base/'views-1016-private.json'));poses=json.load(open('capture/poses.json'))['poses']
# Fit only 5 distinct source positions; two other training positions act
# as model-selection checks, not independent whole-photo reserves.
fitkeys={'train--189','train--142','train--21','train-59','train-250'};checkkeys={'train--91','train-150'};train=[q for q in Q if q['role']=='train'];maps={}
for q in Q:
 H,W=q['shape'];F=q['F'];yy,xx=np.mgrid[:H,:W];r=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1)@np.asarray(q['R']);r/=np.linalg.norm(r,axis=-1,keepdims=True);pose=min([a for a in poses if a['role']==q['role']],key=lambda a:np.linalg.norm(np.array(a['cameraLocalM'])-q['C']));assert np.linalg.norm(np.array(pose['cameraLocalM'])-q['C'])<.1;r=r@np.asarray(pose['rotationCameraToWorld']);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1.);v=.5-np.arcsin(np.clip(r[...,1],-1,1))/np.pi
 L=np.asarray(Image.open(Path('capture')/q['role']/(pose['id']+'-labels.png')));lh,lw=L.shape;lab=L[np.clip((v*lh).astype(int),0,lh-1),(u*lw).astype(int)%lw];sky=minimum_filter((lab==10).astype('u1'),size=5)>0;build=minimum_filter((lab==2).astype('u1'),size=3)>0;maps[q['name']]=(sky,build)
def raster(geom,views):
 T=[]
 for i,original in enumerate(D):
  q=geom.get(i,original);V=np.asarray(q['V'],dtype='f4')
  for f in q['F']:
   for k in range(1,len(f)-1):T.append((V[[f[0],f[k],f[k+1]]],i))
 fi=d/'height-trial.in';fo=d/'height-trial.out'
 with fi.open('wb') as f:
  f.write(struct.pack('<ii',len(T),len(views)))
  for V,i in T:f.write(V.astype('<f4').tobytes()+struct.pack('<i',i))
  for q in views:
   H,W=q['shape'];f.write(np.asarray(q['C'],dtype='<f4').tobytes()+np.asarray(q['R'],dtype='<f4').tobytes()+struct.pack('<iiffff',W,H,q['F'],q['F'],W/2,H/2))
 subprocess.run(['/tmp/raster-calibrated-1107',str(fi),str(fo)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);raw=fo.read_bytes();off=0;out={}
 for q in views:
  H,W=q['shape'];N=H*W;out[q['name']]=np.frombuffer(raw,dtype='<i4',count=N,offset=off).reshape(H,W).copy();off+=8*N
 return out
def score(B,A,i,views):
 rows=[]
 for q in views:
  k=q['name'];sky,build=maps[k];prev=A[k];now=B[k];M=(prev==i)|(now==i);sf0=int((sky&M&(prev>=0)).sum());sf1=int((sky&M&(now>=0)).sum());bt0=int((build&M&(prev>=0)).sum());bt1=int((build&M&(now>=0)).sum());rows.append({'case':k,'role':q['role'],'priorFalseSky':sf0,'newFalseSky':sf1,'priorBuildingOverlap':bt0,'newBuildingOverlap':bt1,'falseSkyRemoved':sf0-sf1,'buildingOverlapLost':bt0-bt1})
 return rows
def aggregate(rows,keys):
 return {k:sum(r[k] for r in rows if r['case'] in keys) for k in ['priorFalseSky','newFalseSky','priorBuildingOverlap','newBuildingOverlap','falseSkyRemoved','buildingOverlapLost']}
trials=[];selected={}
for i in [25,110,101,90]:
 orig=D[i];V=np.asarray(orig['V']);top=float(V[:,1].max());poly=cv2.convexHull(V[:,[0,2]].astype('f4')).reshape(-1,2);inside=np.array([cv2.pointPolygonTest(poly,tuple(map(float,x)),False)>=0 for x in P[:,[0,2]]]);Y=P[inside,1];q90=float(np.percentile(Y,90)) if len(Y) else top;q95=float(np.percentile(Y,95)) if len(Y) else top;q99=float(np.percentile(Y,99)) if len(Y) else top
 # Preserve most corroborated high points when enough are available.
 # If stereo suggests higher rather than lower, do not lower target.
 floor=max(8.,q90-2.0);ha=[top]
 if top>floor+2:ha+=list(np.arange(max(floor,top-65),top-1,5))
 if 25==i and len(Y)<8:ha+= [q95+2,q99+2]
 A=raster(current,train);cand=[]
 for h in sorted(set(round(float(x),2) for x in ha)):
  if abs(h-top)<.5:continue
  v=V.copy();v[v[:,1]>0,1]=h;c={'object':orig['object'],'V':v.tolist(),'F':orig['F'],'method':'Training semantic silhouette and supported within-footprint roof heights'}
  geom={**current,i:c};B=raster(geom,train);rr=score(B,A,i,train);f=aggregate(rr,fitkeys);ch=aggregate(rr,checkkeys)
  # Require net true building coverage retained, consistent false-sky improvement
  # on separated training check cameras. Prioritize fewer false sky pixels while
  # penalizing any lost real building pixels at least 3×.
  obj=f['falseSkyRemoved']-3*max(0,f['buildingOverlapLost']);qualified=(f['falseSkyRemoved']>100 and ch['falseSkyRemoved']>50 and f['buildingOverlapLost']<=max(30,.015*f['priorBuildingOverlap']) and ch['buildingOverlapLost']<=max(30,.02*ch['priorBuildingOverlap']) and h>=floor-.01)
  cand.append({'heightM':h,'fit':f,'check':ch,'objective':obj,'qualified':bool(qualified),'geom':c})
 best=max([c for c in cand if c['qualified']],key=lambda c:c['objective'],default=None)
 if best:current[i]=best['geom'];selected[i]=best['geom'];print('1200 select',i,best['heightM'],best['fit'],best['check'],flush=True)
 trials.append({'object':orig['object'],'id':i,'stereoPointCount':len(Y),'heightP90P95P99M':[q90,q95,q99],'priorTopM':top,'minimumHeightPriorM':floor,'selectedTopM':best['heightM'] if best else None,'trials':[{k:v for k,v in c.items() if k!='geom'} for c in cand]})
# Final geometry tested against frozen original whole-photo reserves, no selection based on them.
A=raster({int(k):v for k,v in G.items()},Q);B=raster(current,Q);targetids=list(selected);result=[];proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof);j=0
for q in Q:
 key=q['name'];sky,building=maps[key];prev=A[key];now=B[key];M=np.isin(prev,targetids)|np.isin(now,targetids);a=int((sky&M&(prev>=0)).sum());b=int((sky&M&(now>=0)).sum());u=int((building&(prev>=0)).sum());v=int((building&(now>=0)).sum());result.append({'case':key,'role':q['role'],'priorFalseSkyTarget':a,'candidateFalseSkyTarget':b,'priorTotalBuildingOverlap':u,'candidateTotalBuildingOverlap':v})
 if q['role']=='holdout':
  im=np.asarray(Image.open(base/(key+'-private.png')).convert('RGB'))
  for k,id in enumerate([None,prev,now]):
   im2=im.copy()
   if id is not None:
    mask=sky&(id>=0)&M;im2[mask]=np.uint8(.25*im2[mask]+.75*np.array([255,30,60]));lost=building&(id<0)&M;im2[lost]=np.uint8(.25*im2[lost]+.75*np.array([20,200,240]))
   cell=Image.fromarray(im2);cell.thumbnail((500,330));proof.paste(cell,(500*k,350*j));dr.text((500*k+3,350*j+330),key+' | '+['source','prior false sky','candidate false sky'][k],fill='white')
  j+=1
(d/'height-1200-private.json').write_text(json.dumps({str(k):v for k,v in selected.items()},indent=2));(d/'height-1200-public.json').write_text(json.dumps({'trials':trials,'independentGeometryComparison':result,'selectedObjects':list(selected),'limits':'Training-only semantic sky and building silhouettes, stereo roof constraints. Two distinct source checks during fit; frozen whole-photo reserves used only after selection for geometry diagnostic. No actual rendered validation yet, estimated uniform roof heights.'},indent=2));proof.save(d/'height-1200-proof-private.jpg',quality=94);print('1200 complete',selected.keys(),result,flush=True)
