"""Calibrated TRAIN-only wall plane sweep on corrected source-visible quads.

The previous broad stereo anchor depth cannot justify individual meter-scale
facade shifts. Test local plane-normal displacements using native color/texture
agreement across wide-baseline views, with two disjoint interleaved camera
groups. For each pair, compare only texels valid at EVERY tested displacement;
this prevents a shift being rewarded for dropping hard or occluded pixels.
No heldout photos are read. A qualified normal offset is a geometry proposal
only; exact source visibility and independent silhouettes must be rebuilt.
"""
import json,numpy as np,cv2
from pathlib import Path
from north_multiview_gate_1121 import valid_source_taps
p=Path('quality-pilot-387');s=p/'north-context-1016';d=s/'joint-bank-1091';o=d/'wall-photo-sweep-1126';o.mkdir(exist_ok=True);cv2.setNumThreads(1)
old=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='train'];dense=json.load(open(d/'dense-training-1117/views-1117-private.json'));V=sorted(old+dense,key=lambda q:q['C'][2])
# Twelve distinct source cameras spread across capture. Alternate station
# indices to form two groups with similar wide longitudinal baselines.
indices=np.unique(np.rint(np.linspace(0,len(V)-1,12)).astype(int));V=[V[k] for k in indices]
from PIL import Image
for q in V:
 legacy=q['name'] in {v['name'] for v in old};root=d/('native-projector-1101' if legacy else 'dense-training-1117')
 f=root/(q['name']+('-1101-rgba-private.png' if legacy else '-rgba-private.png'));vf=root/(q['name']+('-1101-visibility-private.npz' if legacy else '-visibility-private.npz'))
 a=np.asarray(Image.open(f).convert('RGBA'),'u1');q['a']=a[...,3].copy();gray=cv2.cvtColor(a[...,:3],cv2.COLOR_RGB2GRAY).astype('f4')/255.;mu=cv2.GaussianBlur(gray,(0,0),2.1);sd=np.sqrt(np.maximum(cv2.GaussianBlur(gray*gray,(0,0),2.1)-mu*mu,0)+.0015)
 q['feature']=np.stack([gray,np.clip((gray-mu)/sd,-3,3),sd],-1);D=np.load(vf);q['id']=D['ids'];q['radial']=D['radial'].astype('f4');q['C']=np.asarray(q['C'],'f4');q['R']=np.asarray(q['R'],'f4')
G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));faces=json.load(open(d/'facade-atlas-1118/report-1118-private.json'))['faces'];offsets=np.arange(-6.,6.1,1.,dtype='f4');zero=int(np.argmin(abs(offsets)));rows=[]
for q in faces:
 i=q['objectId'];P=np.asarray(q['cornersWorld'],'f4');L,h=q['sizeM'];v0=np.asarray(C.get(str(i),G[i])['V']).mean(0);N=np.cross(P[1]-P[0],P[3]-P[0]);N/=np.linalg.norm(N);N*=1 if np.dot(P.mean(0)-v0,N)>0 else -1
 # Subsample metric face interior but cover many independent window bays.
 Wt=min(72,max(14,int(L*1.4)));Ht=min(100,max(18,int(h*1.4)));u,v=np.meshgrid(np.linspace(.10,.90,Wt,dtype='f4'),np.linspace(.10,.90,Ht,dtype='f4'));pos=(1-v[...,None])*(P[0]+u[...,None]*(P[1]-P[0]))+v[...,None]*(P[3]+u[...,None]*(P[2]-P[3]));features=[];allvalid=[]
 for cam in V:
  H,W=cam['shape'];F=float(cam['F']);fr=[];vi=[]
  for dz in offsets:
   world=pos+N*dz;r=(world-cam['C'])@cam['R'].T;z=r[...,2];uv=r[...,:2]/np.maximum(z[...,None],.001)*F+[W/2,H/2];dist=np.linalg.norm(r,axis=-1);facing=np.sum((cam['C']-world)*N,axis=-1)/np.maximum(dist,.001)
   # Depth map is of old modeled wall. At a trial plane, evaluate the four
   # exact source taps against the OLD (undisplaced) center distance plus
   # a bounded normal-trial tolerance, not an invented new depth map.
   r0=(pos-cam['C'])@cam['R'].T;dist0=np.linalg.norm(r0,axis=-1);tap=valid_source_taps(uv,cam['id'],cam['radial'],cam['a'],i,dist0,minimum_alpha=.32)
   sample=cv2.remap(cam['feature'],uv[...,0].astype('f4')-.5,uv[...,1].astype('f4')-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);fr.append(sample);vi.append(tap&(facing>.20)&(z>100))
  features.append(np.stack(fr));allvalid.append(np.stack(vi).all(0))
 A=np.stack(features);M=np.stack(allvalid);groups=[]
 for parity in (0,1):
  ids=list(range(parity,len(V),2));paircost=[];counts=[];bin_union=np.zeros((Ht,Wt),bool)
  for j,a in enumerate(ids):
   for b in ids[j+1:]:
    if abs(float(V[a]['C'][2]-V[b]['C'][2]))<65:continue
    m=M[a]&M[b]&((A[a,zero,:,:,2]>.045)|(A[b,zero,:,:,2]>.045))
    if m.sum()<45:continue
    # Source normalized high frequency detail + bounded local RGB gray.
    diff=np.abs(A[a]-A[b]);err=.72*np.minimum(diff[...,1],2.3)+.28*np.minimum(3*diff[...,0],2.3);paircost.append(np.mean(err[:,m],axis=1));counts.append(int(m.sum()));bin_union|=m
  if paircost:
   cost=np.mean(paircost,axis=0);best=int(np.argmin(cost));reduction=1-float(cost[best]/max(cost[zero],1e-9));ambiguity=min([float(cost[k]-cost[best]) for k in range(len(offsets)) if abs(k-best)>=3],default=0.)
   br=int(np.unique(np.clip((u[bin_union]*4).astype(int),0,3)+4*np.clip((v[bin_union]*4).astype(int),0,3)).size)
   groups.append({'group':parity,'sourcePairs':len(paircost),'pairTexels':sum(counts),'spatialBins':br,'cost':cost.tolist(),'bestOffsetM':float(offsets[best]),'zeroCost':float(cost[zero]),'bestCost':float(cost[best]),'fractionReduction':reduction,'ambiguityMargin':ambiguity,'boundary':best in (0,len(offsets)-1)})
  else:groups.append({'group':parity,'sourcePairs':0,'pairTexels':0,'spatialBins':0})
 good=all(g['sourcePairs']>=3 and g['pairTexels']>=700 and g['spatialBins']>=5 for g in groups)
 qualifies=False;cross=[];offset=0.
 if good:
  shift=[g['bestOffsetM'] for g in groups];offset=float(np.mean(shift))
  for a,b in [(0,1),(1,0)]:
   k=int(np.argmin(abs(offsets-shift[a])));g=groups[b];cross.append(1-float(g['cost'][k]/max(g['zeroCost'],1e-9)))
  qualifies=bool(1.0<=abs(offset)<=5.5 and abs(shift[0]-shift[1])<=1.5 and np.sign(shift[0])==np.sign(shift[1]) and all(not g['boundary'] and g['fractionReduction']>.07 and g['ambiguityMargin']>.008 for g in groups) and min(cross)>.04)
  if qualifies:print('qualified',i,q['face'],offset,cross,flush=True)
 rows.append({'objectId':i,'face':q['face'],'normalWorld':N.tolist(),'groups':groups,'enoughCommonCoverage':good,'crossGroupReduction':cross,'candidateOffsetM':offset,'qualified':qualifies})
 print('face',i,q['face'],good,round(offset,2),qualifies,flush=True)
pub={'facesTested':len(rows),'trainingCameras':len(V),'twoGroupCoverageFaces':sum(q['enoughCommonCoverage'] for q in rows),'qualifiedOffsetFaces':sum(q['qualified'] for q in rows),'qualifiedOffsets':[{'objectId':q['objectId'],'face':q['face'],'offsetM':q['candidateOffsetM'],'crossGroupReduction':q['crossGroupReduction']} for q in rows if q['qualified']],'limits':'Native training photo wall-plane offset, common visibility over every trial, disjoint wide-baseline camera groups. Not an independent holdout evaluation, no geometry changed.'}
(o/'report-1126-public.json').write_text(json.dumps(pub,indent=2));(o/'report-1126-private.json').write_text(json.dumps({'rows':rows,'offsetsM':offsets.tolist(),'sources':[q['name'] for q in V],'limits':pub['limits']},indent=2));print(pub,flush=True)
