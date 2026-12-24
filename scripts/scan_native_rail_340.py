"""Multi-view native photometric scan for coherent handrail geometry.
Train-only detector from CP339. Candidate curve chosen with bounded
smoothness and multi-view evidence; no complete holdout used."""
import json,sys
from pathlib import Path
import numpy as np,joblib
from scipy.ndimage import median_filter
from learn_native_rail_evidence_339 import ground,route,load_photo,features,poses
lo,hi=(float(v) for v in sys.argv[1:3]) if len(sys.argv)>2 else (175,278)
out=Path(f'native-rail-scan-340-{lo:g}-{hi:g}');out.mkdir(exist_ok=True)
M=joblib.load('native-rail-evidence-339/detector.joblib')
C=np.array(sorted([q['pose']['cameraLocalM'] for q in route['views']],key=lambda p:p[2]))
def center(z):return np.interp(z,C[:,2],C[:,0])
def edge(z):
 for k,ok in [('railNorthExtension',lambda n:z<n[-1]['zM']),('railExtension',lambda n:z>12)]:
  ns=route.get(k,{}).get('nodes')
  if ns and ok(ns):return center(z)+max(3.5,np.interp(z,[q['zM'] for q in ns],[q['offsetM'] for q in ns]))
 n=route['rail']['xAtZMinus64']+route['rail']['dxDz']*(z+64);o=11.8+(z+63.9)*.045;t=np.clip((-z-58)/14,0,1);w=t*t*(3-2*t);return (1-w)*o+w*n
Z=np.arange(lo,hi+.001,.3);base=np.array([edge(z) for z in Z]);offs=np.arange(-2.0,2.001,.10);heights=np.array([1.0,1.10,1.22,1.34]);shape=(len(Z),len(offs),len(heights));score=np.zeros(shape,'f4');count=score.copy();support=score.copy();squared=score.copy();rows=[]
for q in sorted(poses.values(),key=lambda p:p['cameraLocalM'][2]):
 if q['role']!='train':continue
 c=np.array(q['cameraLocalM']);ii=np.flatnonzero((abs(Z-c[2])<12)&(base-c[0]>1.5))
 if len(ii)<5:continue
 I,lab=load_photo(q);z,x,h=np.broadcast_arrays(Z[ii,None,None],base[ii,None,None]+offs[None,:,None],heights[None,None,:]);P=np.stack([x,ground(x,z)+h,z],axis=-1).reshape(-1,3)
 distance=np.linalg.norm(P-c,axis=1);valid=(distance<15)&(distance>2.2)&(P[:,0]-c[0]>1.3)&(P[:,0]>center(P[:,2])+3.25)
 X,mask=features(P,q,I,lab);valid&=mask;p=M.predict_proba(X)[:,1]
 p=p.reshape(z.shape);v=valid.reshape(z.shape);weighted=p*v;score[ii]+=weighted;count[ii]+=v;support[ii]+=(p>=.65)&v;squared[ii]+=p*p*v
 rows.append({'referenceZ':float(c[2]),'gridCandidates':int(valid.sum()),'positiveCandidates':int(((p>=.65)&v).sum())})
 print('train',round(c[2],2),'candidate',int(valid.sum()),'strong',int(((p>=.65)&v).sum()),flush=True)
mean=score/np.maximum(count,1);agree=support/np.maximum(count,1);valid=(count>=2)&(support>=2)
raw=.65*mean+.35*agree;raw[~valid]*=.48
# Mild relative-to-prior regularization; no unmeasured aggressive excursion.
raw-=.025*(offs[None,:,None]/2)**2;raw=np.where(count>=2,raw,-.08*(offs[None,:,None]/2)**2)
raw=np.where(base[:,None,None]+offs[None,:,None]>=center(Z)[:,None,None]+3.25,raw,-10)
def solve(h):
 value=raw[:,:,h];D=np.abs(offs[:,None]-offs[None,:]);T=-.075*(D/.3)**2;T[D>.51]=-1e6
 cost=value[0].copy();back=[]
 for k in range(1,len(Z)):
  tr=cost[:,None]+T;ix=tr.argmax(0);back.append(ix);cost=value[k]+tr[ix,np.arange(len(offs))]
 j=int(np.argmax(cost));path=[j]
 for x in back[::-1]:j=int(x[j]);path.append(j)
 return float(cost.max()/len(Z)),np.array(path[::-1])
opts=[solve(i) for i in range(len(heights))];hid=int(np.argmax([t[0] for t in opts]));_,path=opts[hid];idx=np.arange(len(Z));pr=int(np.argmin(abs(offs)));ph=int(np.argmin(abs(heights-1.035)))
chosen=base+offs[path];confidence=(count[idx,path,hid]>=3)&(support[idx,path,hid]>=2)&(mean[idx,path,hid]>.43)
report={'trainViews':len(rows),'heightM':float(heights[hid]),'heightScores':[{ 'h':float(h), 'score':o[0]} for h,o in zip(heights,opts)],'gridZ':len(Z),'gridOffsets':len(offs),'strongRouteCells':int(confidence.sum()),'routeCellCount':len(Z),'meanClassifierAtChosen':float(np.mean(mean[idx,path,hid])),'meanClassifierAtPrior':float(np.mean(mean[:,pr,ph])),'meanSupportingViewsChosen':float(np.mean(support[idx,path,hid])),'meanSupportingViewsPrior':float(np.mean(support[:,pr,ph])),'medianAbsOffsetM':float(np.median(abs(offs[path]))),'limits':'Automated training-only photometric path hypothesis, one common height, smoothness, near-ground and lateral bounds. Independent whole-photo holdouts must approve local segments. Classification likelihood is not physical accuracy.'}
points=[{'z':float(z0),'x':float(x0),'support':int(s0),'validViews':int(c0),'score':float(sc),'confident':bool(co),'priorX':float(b0)} for z0,x0,s0,c0,sc,co,b0 in zip(Z,chosen,support[idx,path,hid],count[idx,path,hid],mean[idx,path,hid],confidence,base)]
(out/'curve.json').write_text(json.dumps({'heightM':float(heights[hid]),'points':points},indent=2));(out/'report.json').write_text(json.dumps(report,indent=2));np.savez_compressed(out/'evidence.npz',Z=Z,base=base,offsets=offs,heights=heights,score=score,count=count,support=support,mean=mean,raw=raw,path=path)
print(json.dumps(report,indent=2))
