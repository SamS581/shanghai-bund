"""Quantify stereo-supported facade-plane residuals before changing geometry.

Associate cross-supported training stereo points with their exact source-view
corrected model object ID. Then choose the closest front-facing wall quad of
that object, within its physical horizontal/vertical interior. Camera-balanced
robust offsets, four independent anchor maps, rotate each anchor as a
training-only validation fold. No heldout camera colors or scene renders read.
"""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387');s=p/'north-context-1016';d=s/'joint-bank-1091';out=d/'wall-plane-audit-1125';out.mkdir(exist_ok=True)
G=json.load(open(s/'actual-north-context-1029-private.json'));C=json.load(open(d/'geometry-1091-private.json'));faces=json.load(open(d/'facade-atlas-1118/report-1118-private.json'))['faces'];V=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='train'];H,W=V[0]['shape']
F=[]
for q in faces:
 P=np.asarray(q['cornersWorld'],'f8');U=P[1]-P[0];L=np.linalg.norm(U);U/=L;T=P[3]-P[0];h=np.linalg.norm(T);T/=h;N=np.cross(U,T);N/=np.linalg.norm(N);obj=C.get(str(q['objectId']),G[q['objectId']]);cent=np.asarray(obj['V']).mean(0)
 if np.dot(P.mean(0)-cent,N)<0:N=-N
 F.append((q,P[0],U,T,N,L,h))
buckets={j:[] for j in range(len(F))}
with open(d/'candidate.out','rb') as stream:
 for q in V:
  ids=np.frombuffer(stream.read(W*H*4),np.int32).reshape(H,W);depth=np.frombuffer(stream.read(W*H*4),np.float32).reshape(H,W)
  m=p/'north-city-native-1023'/(q['name']+'-depth-private.npz')
  if not m.exists():continue
  D=np.load(m);assert D['crossSupported'].shape==(H,W);C0=np.asarray(D['C'],'f8');R=np.asarray(D['R'],'f8');f=float(D['F'])
  assert np.linalg.norm(C0-np.asarray(q['C']))<.01
  yy,xx=np.where(D['crossSupported']&np.isfinite(D['depth']));Z=D['depth'][yy,xx]
  pts=C0+np.stack([(xx+.5-W/2)/f,(yy+.5-H/2)/f,np.ones_like(xx)],axis=1)@R*Z[:,None]
  objid=ids[yy,xx];modZ=depth[yy,xx];best=np.full(len(pts),np.inf);idx=np.full(len(pts),-1,'i4');off=np.zeros(len(pts));uu=np.zeros(len(pts));vv=np.zeros(len(pts))
  for j,(face,O,U,T,N,L,h) in enumerate(F):
   # Stereo noise grows strongly at 1km; reject distant disagreement, near
   # ambiguous edges, and surfaces not visible in the modeled source view.
   t=pts-O;u=t@U;v=t@T;delta=t@N;fac=(C0-pts)@N/np.linalg.norm(C0-pts,axis=1)
   ok=(objid==face['objectId'])&(u>.08*L)&(u<.92*L)&(v>.08*h)&(v<.92*h)&(fac>.22)&(np.abs(Z-modZ)<np.maximum(8,.025*modZ))&(np.abs(delta)<14)&(np.abs(delta)<best)
   best[ok]=np.abs(delta[ok]);idx[ok]=j;off[ok]=delta[ok];uu[ok]=u[ok]/L;vv[ok]=v[ok]/h
  for j in np.unique(idx[idx>=0]):
   ok=idx==j;vals=off[ok];bins=np.unique(np.clip((uu[ok]*4).astype(int),0,3)+4*np.clip((vv[ok]*4).astype(int),0,3))
   buckets[j].append({'camera':q['name'],'sourceStationM':float(C0[2]),'values':vals,'coverageBins':len(bins)})
rows=[]
for j,(face,O,U,T,N,L,h) in enumerate(F):
 A=buckets[j];summ=[]
 for q in A:
  v=q['values'];mid=float(np.median(v));mad=float(np.median(np.abs(v-mid)));summ.append({'source':q['camera'],'cameraStationM':q['sourceStationM'],'points':len(v),'spatialBins':q['coverageBins'],'medianOffsetM':mid,'MAD':mad})
 valid=[(q,z) for q,z in zip(A,summ) if z['points']>=20 and z['spatialBins']>=4 and z['MAD']<=8.]
 meds=np.array([z['medianOffsetM'] for q,z in valid]);offset=float(np.median(meds)) if len(meds) else 0.;spread=float(np.ptp(meds)) if len(meds)>1 else 0.
 folds=[]
 for k,(q,z) in enumerate(valid):
  other=np.delete(meds,k);fit=float(np.median(other)) if len(other) else 0.;v=q['values'];b=float(np.median(np.abs(v)));a=float(np.median(np.abs(v-fit)));folds.append({'source':q['camera'],'trainingOtherAnchors':len(other),'fitOffsetM':fit,'beforeMedianAbsoluteM':b,'afterMedianAbsoluteM':a,'reductionM':b-a})
 # Offset sign and magnitude must agree across >=3 widely separated anchor
 # maps, and each rotated training fold must independently improve.
 sameSign=(len(meds)>0 and np.all(meds*np.sign(offset)>.4))
 qualifies=bool(len(meds)>=3 and .8<=abs(offset)<=8. and spread<=5.8 and sameSign and all(q['reductionM']>.35 for q in folds))
 if qualifies:print('wall candidate',face['objectId'],face['face'],round(offset,2),'camera medians',np.round(meds,2),'fold',np.round([q['reductionM'] for q in folds],2),flush=True)
 rows.append({'objectId':face['objectId'],'face':face['face'],'sizeM':face['sizeM'],'normalWorld':N.tolist(),'anchorResults':summ,'validAnchors':len(valid),'cameraBalancedOffsetM':offset,'anchorMedianSpreadM':spread,'folds':folds,'qualifiedOffset':qualifies})
(out/'report-1125-private.json').write_text(json.dumps({'rows':rows,'limits':'Actual cross-supported native TRAIN stereo anchors. Camera-balanced wall-plane residuals; no holdout source read. A qualified offset is evidence for a modeled plane correction, not yet geometry or render validation.'},indent=2))
pub={'facesAudited':len(rows),'facesWith3AnchorMaps':sum(q['validAnchors']>=3 for q in rows),'qualifiedOffsetFaces':sum(q['qualifiedOffset'] for q in rows),'qualifiedObjects':len(set(q['objectId'] for q in rows if q['qualifiedOffset'])),'qualifiedOffsetsM':[{'objectId':q['objectId'],'face':q['face'],'offsetM':q['cameraBalancedOffsetM'],'minFoldReductionM':min(f['reductionM'] for f in q['folds'])} for q in rows if q['qualifiedOffset']],'limits':'Training-only stereo residual audit; source object ID matching, front-facing wall interior, >=3 anchor maps, median sign/variance agreement and each camera-fold reduction. Not yet changed geometry.'}
(out/'report-1125-public.json').write_text(json.dumps(pub,indent=2));print(pub,flush=True)
