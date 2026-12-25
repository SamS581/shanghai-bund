"""Bake fixed world-space native facade atlases for the most visible north
context objects; remove projected foreground via semantic, occlusion, stereo
and independent training-image consistency. Unsupported areas stay physical.
No held-out colors used. Actual candidate render required."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt,minimum_filter
p=Path(__file__).resolve().parent;d=p/'north-context-1016';g=d/'geometry-audit-1061';out=g/'clean-facades-1076';out.mkdir(exist_ok=True)
G=json.load(open(d/'actual-north-context-1029-private.json'));audit=json.load(open(g/'geometry-audit-1061-private.json'))
V=[q for q in json.load(open(d/'views-1016-private.json')) if q['role']=='train']; P=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];H,W=V[0]['shape'];F=V[0]['F']
# Exact previously exported geometry z-buffers. Eroded building labels exclude
# sky, pedestrians, trees, rail and light posts. Reject low-depth occluders.
for q in V:
 q.update(dict(np.load(g/(q['name']+'-raster-1061-private.npz'))));q['photo']=np.asarray(Image.open(d/(q['name']+'-private.png')).convert('RGB')).astype('f4')/255.
 dep=p/'north-city-native-1023'/(q['name']+'-depth-private.npz')
 if dep.exists():
  D=np.load(dep);valid=D['crossSupported'];dist,loc=distance_transform_edt(~valid,return_indices=True);q['stereoDist']=dist.astype('f4');q['stereoDepth']=D['depth'][tuple(loc)]
 else:q['stereoDist']=np.full((H,W),1e9,'f4');q['stereoDepth']=np.zeros((H,W),'f4')
 # Strong glare and low-saturation blown highlights can be actual lights;
 # reject only very large bright blobs with no building label support nearby.
 q['photo']=q['photo'].astype('f4')
rows=[];tested=0
for r in sorted(audit,key=lambda x:x['visiblePixels'],reverse=True)[:38]:
 i=r['id'];o=G[i];pts=np.asarray(o['V']);center=pts.mean(0)
 if 'solid north context' not in o['object']:continue
 for fi,f in enumerate(o['F']):
  a=pts[f];h=np.ptp(a[:,1]);
  if len(f)!=4 or h<4 or len(set(np.round(a[:,1],2)))!=2:continue
  lo=a[np.argsort(a[:,1])[:2]];O,T=lo[0],lo[1]-lo[0];L=np.linalg.norm(T)
  if L<1:continue
  T/=L;U=np.array([0.,1.,0.]);normal=np.cross(T,U)
  if np.dot(a.mean(0)-center,normal)<0:normal=-normal
  if max(np.dot((np.asarray(q['C'])-a.mean(0))/np.linalg.norm(np.asarray(q['C'])-a.mean(0)),normal) for q in V)<.20:continue
  # Native source pixels per surface, not arbitrary texture oversampling.
  Wt=min(340,max(24,int(L*3.2)));Ht=min(512,max(48,int(h*3.2)));xx,yy=np.meshgrid((np.arange(Wt)+.5)/Wt,(np.arange(Ht)+.5)/Ht);pos=O+xx[...,None]*L*T+yy[...,None]*h*U
  A=[];good0=[];depthGood=[];depthBad=[];geometric=[];weights=[]
  for q in V:
   R=(pos-q['C'])@np.asarray(q['R']).T;dep=R[...,2];uv=R[...,:2]/np.maximum(dep[...,None],.001)*F+[W/2,H/2];x=np.rint(uv[...,0]-.5).astype(int);y=np.rint(uv[...,1]-.5).astype(int);inside=(x>=0)&(x<W)&(y>=0)&(y<H)&(dep>80);x=np.clip(x,0,W-1);y=np.clip(y,0,H-1)
   ray=np.asarray(q['C'])-pos;facing=np.sum(ray*normal,axis=-1)/np.linalg.norm(ray,axis=-1);vis=inside&(facing>.20)&(q['ids'][y,x]==i)&(np.abs(q['depth'][y,x]-dep)<3.)
   label=q['building'][y,x];near=q['stereoDist'][y,x]<5.5;sd=q['stereoDepth'][y,x];tol=np.maximum(12.,.055*dep);db=near&(sd<dep-tol);dg=near&(np.abs(sd-dep)<tol)
   c=cv2.remap(q['photo'],uv[...,0].astype('f4')-.5,uv[...,1].astype('f4')-.5,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
   A.append(c);good0.append(vis&label&~db);depthGood.append(dg&vis&label);depthBad.append(db&vis);geometric.append(vis);weights.append(np.where(vis&label&~db,facing/np.maximum(dep/600,.001)**2,0.))
  A=np.stack(A);good0=np.stack(good0);D=np.stack(depthGood);B=np.stack(depthBad);Gm=np.stack(geometric);weights=np.stack(weights);visN=Gm.any(0);N=int(visN.sum());tested+=1
  if N<300:continue
  # Color candidate must agree with independent images; robust medians avoid
  # double-exposure glow. Prefer a single primary for every face, not averaged
  # textures. Independent stereo support OR 3 camera agreement with no measured
  # foreground contradiction; second category clearly marked appearance-only.
  med=np.ma.median(np.ma.array(A,mask=np.broadcast_to(~good0[...,None],A.shape)),axis=0).filled(0)
  dist=np.mean(np.abs(A-med[None]),axis=-1);good=good0&(dist<.105);support=good.sum(0);direct=(good&D).any(0);strict=(support>=2)&direct;appearance=(support>=3)&~B.any(0);valid=strict|appearance
  primary=int(np.argmax((good&valid[None]).sum((1,2))));keep=good[primary]&valid;count=int(keep.sum());coverage=count/max(N,1);qualified=coverage>=.35 and count>=500
  rec={'object':o['object'],'objectId':i,'face':fi,'originM':O.tolist(),'axisU':T.tolist(),'axisV':U.tolist(),'normalWorld':normal.tolist(),'sizeM':[float(L),float(h)],'shape':[Ht,Wt],'visibleTexels':N,'supportTexels':count,'strictDepthTexels':int((keep&strict).sum()),'appearanceOnlyTexels':int((keep&~strict).sum()),'visibleCoverage':coverage,'primaryTraining':V[primary]['name'],'qualified':qualified}
  if qualified:
   # Do not inpaint unsupported regions. Small alpha transition wall-only.
   alpha=np.minimum(cv2.distanceTransform(keep.astype('u1'),cv2.DIST_L2,3)/2.5,1.);rgba=np.concatenate([A[primary],alpha[...,None]],-1);name=f'{i:03d}-face-{fi}-rgba-private.png';Image.fromarray(np.uint8(np.clip(rgba[::-1]*255,0,255))).save(out/name);rec['texture']=name
  rows.append(rec);print(i,fi,count,N,round(coverage,3),qualified,flush=True)
summary={'testedFaces':tested,'qualifiedFaces':sum(x['qualified'] for x in rows),'qualifiedObjects':len(set(x['object'] for x in rows if x['qualified'])),'qualifiedTexels':sum(x['supportTexels'] for x in rows if x['qualified']),'strictDepthTexels':sum(x['strictDepthTexels'] for x in rows if x['qualified']),'appearanceOnlyTexels':sum(x['appearanceOnlyTexels'] for x in rows if x['qualified']),'faces':rows,'limits':'Frozen exported geometry and seven training images. Native primary with semantic/occlusion and two+ view color agreement, optional direct stereo depth or three consistent source views; latter is appearance-only, not measured surfaces. Unsupported surface remains physical. No held-out colors. Actual comparison required.'}
(out/'report-1076-private.json').write_text(json.dumps(summary,indent=2));(out/'report-1076-public.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='faces'},indent=2));print({k:v for k,v in summary.items() if k!='faces'},flush=True)
