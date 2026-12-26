"""Source-calibrated facade candidate. Source images/masks private.
Map outlines are preserved separately. Pose and shift not surveyed.
Photometry source dusk appearance, not neutral PBR.
Run from repo root with python3 numpy scipy and opencv."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,numpy as np,cv2,xml.etree.ElementTree as ET,warnings,math
cv2.setNumThreads(1)
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
P=Path(__file__).resolve().parent.parent;O=Path(__file__).resolve().parent
F=P/'west-full-feature-refine-1559';A=np.load(F/'west-full-corrected-1559-private.npz');C=A['C'];R=A['R'];cam=json.load(open(F/'camera-list-1559-private.json')); M=P/'west-full-masks-1564'
files={f.stem:f for fo in [P/'original-panoramas-1497',P/'original-panoramas-1504']for f in fo.glob('*.jpg')}
root=ET.parse(P/'map/journey-corridor.osm').getroot();o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84'];ns={n.get('id'):[(float(n.get('lon'))-o['lon'])*o['metersPerDegLon'],(o['lat']-float(n.get('lat')))*o['metersPerDegLat']]for n in root.findall('node')}
poly={q:np.array([ns[n.get('ref')]for n in root.find("way[@id='%s']"%q).findall('nd')])[:-1]for q in ['178410323','178410325']}
def unit(v):return v/np.linalg.norm(v)
axis=unit(poly['178410323'][3]-poly['178410323'][2]);normal=np.array([-axis[1],axis[0]])
# Manual geometry-only comparison, not used as texture samples:
manual=json.load(open(O/'manual-tracks-private.json'))['fits']
# Tangential offset inferred from paired cornice endpoints. Shared normal fit below.
tangent=float(np.median([np.dot(np.array(manual['asia_front_south_cornice']['xyz'])[[0,2]]-poly['178410323'][2],axis),np.dot(np.array(manual['asia_front_north_cornice']['xyz'])[[0,2]]-poly['178410323'][3],axis)]))
# Freeze source subsets before photometric alignment. Whole reserve cameras not used in bake or offset fitting.
train=[28,30,32,34,36,38,42,44,46,50,52,54,58,62,66,68,70,72,74,76,78,80]
validation=[40,48,56,60,64,69,75]
clubtrain=[9,10,11,13,14,15,17,18,19,21,22]+train
clubvalidation=[12,16,20]+validation
assert not set(train)&set(validation)
tower=json.load(open(P/'gutzlaff-signal-physical-candidate/gutzlaff-signal-public.json'))
tower_axis=np.array(tower['axisXZ']);tower_box=np.array(tower['mapFootprintXZ']);grade=-5.5602907484100275
def face_grid(p0,p1,y0,y1,pitch):
 length=np.linalg.norm(p1-p0);w=max(8,int(np.ceil(length/pitch)));h=max(8,int(np.ceil((y1-y0)/pitch)));u=(np.arange(w)+.5)/w;v=(np.arange(h)+.5)/h;pt=p0[None,None,:]+u[None,:,None]*(p1-p0)[None,None,:];q=np.empty((h,w,3),'f4');q[...,0]=pt[...,0];q[...,2]=pt[...,1];q[...,1]=y1-v[:,None]*(y1-y0);return q,length
def image(i,reduced=4):
 im=cv2.imread(str(files[cam[i]['id']]),cv2.IMREAD_REDUCED_COLOR_4 if reduced==4 else cv2.IMREAD_REDUCED_COLOR_2)
 assert im is not None
 l=cv2.imread(str(M/f'camera-{i:02d}-labels.png'),0);m=cv2.imread(str(M/f'camera-{i:02d}-static.png'),0)>0
 # Only building / rigid wall semantic; not trees, people, vehicles, sidewalk, sky.
 mask=((l==2)|(l==3))&m
 mask=cv2.erode(mask.astype('u1'),np.ones((3,3),'u1'),iterations=1)
 return im,mask
def proj(q,c,r,h,w):
 v=(q-c)@r;d=np.linalg.norm(v,axis=-1);x=(np.mod(np.arctan2(v[...,0],-v[...,2]),2*np.pi)*w/(2*np.pi)-.5).astype('f4');y=((.5-np.arcsin(np.clip(v[...,1]/np.maximum(d,1e-8),-1,1))/np.pi)*h-.5).astype('f4')
 return x,y
def blocked_tower(q,c):
 v=q[..., [0,2]]-c[[0,2]];w=tower_axis-c[[0,2]];den=(v*v).sum(-1);t=np.clip((v*w).sum(-1)/np.maximum(den,1e-8),0,1);pt=c[[0,2]]+t[...,None]*v;yy=c[1]+t*(q[...,1]-c[1]);d=np.linalg.norm(pt-tower_axis,axis=-1)
 # Shaft/crown silhouette expanded conservatively; tower base map oriented bounding box.
 a=tower_box[1]-tower_box[0];b=tower_box[3]-tower_box[0];ua=unit(a);ub=unit(b);w0=q[..., [0,2]]-c[[0,2]];mid=tower_box.mean(0);t0=np.clip(((mid-c[[0,2]])*w0).sum(-1)/np.maximum(den,1e-8),0,1);pt0=c[[0,2]]+t0[...,None]*w0;dd=pt0-mid;yy0=c[1]+t0*(q[...,1]-c[1])
 base=(abs((dd*ua).sum(-1))<np.linalg.norm(a)/2+1.0)&(abs((dd*ub).sum(-1))<np.linalg.norm(b)/2+1.0)&(yy0<grade+10)&(yy0>grade-.5)&(t0>.001)&(t0<.999)
 shaft=(d<2.65)&(yy>grade+6)&(yy<grade+50)&(t>.001)&(t<.999)
 return base|shaft
def sample(q,i,face0,face1,im_m=None,reduced=4):
 mid=(face0+face1)/2; d=unit(face1-face0);n=np.array([-d[1],d[0]])
 # incidence angle with positive-facing exterior; min 0.22 cosine
 v=C[i][[0,2]]-mid;cos=float(np.dot(unit(v),n));dist=np.linalg.norm(v)
 if cos<.22:return None
 im,mask=image(i,reduced) if im_m is None else im_m
 h,w=im.shape[:2];x,y=proj(q,C[i],R[i],h,w);cl=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f4')[...,::-1]/255.
 mh,mw=mask.shape;x1,y1=proj(q,C[i],R[i],mh,mw);valid=cv2.remap(mask,x1,y1,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)>0
 valid&=~blocked_tower(q,C[i]);cl[~valid]=np.nan
 return cl,cos,float(dist)
def consensus(stack):
 S=np.array(stack); med=np.nanmedian(S,axis=0);e=np.mean(abs(S-med[None]),axis=-1);valid=np.isfinite(e);agree=valid&(e<.095)
 cnt=agree.sum(0);obs=np.isfinite(S[...,0]).sum(0)
 # score: median-centered per-view deviations, weighted to prevent coverage dropping
 dev=np.nansum(np.where(agree,e,np.nan),axis=0)/np.maximum(cnt,1)
 return med,cnt,dev,obs
def fit_data(ids,p0,p1,shift_n,cache,club=False):
 shift=tangent*axis+shift_n*normal
 # central upper facade, predeclared 13-23m Y; excludes roof silhouettes and many street obstructions.
 q,L=face_grid(p0+shift,p1+shift,8.5 if club else 12.,17.0 if club else 23.,.32)
 q=q[:,int(q.shape[1]*.18):int(q.shape[1]*.86)]
 stack=[]
 for i in ids:
  a=sample(q,i,p0+shift,p1+shift,cache[i])
  if a is not None:stack.append(a[0])
 if len(stack)<3:return {'error':1.,'support':0.,'median':1.,'meanObservation':0.}
 _,cnt,dev,obs=consensus(stack);ok=cnt>=3
 # Include fixed-denominator coverage penalty; errors in [0,1] normalized RGB.
 v=float((np.where(ok,dev,.16)).mean());return {'error':v,'support':float(ok.mean()),'median':float(np.median(dev[ok]))if ok.any()else 1.,'meanObservation':float(obs[ok].mean())if ok.any()else 0.}
print('tangent shift',tangent,flush=True)
cache={i:image(i,4) for i in clubtrain+clubvalidation}
fitrows=[];fit={}
for bid,edge in [('178410323',2),('178410325',4)]:
 p0,p1=poly[bid][edge],poly[bid][(edge+1)%len(poly[bid])]
 # Same shared normal; one building may differ in alignment.
 club=bid=='178410325';tt=clubtrain if club else train;vv=clubvalidation if club else validation;trial=[]
 for z in (np.arange(0.,5.001,.5) if club else np.arange(-5.,7.001,.5)):
  v=fit_data(tt,p0,p1,float(z),cache,club);trial.append({'normalShiftM':float(z),'fit':v})
 best=min(trial,key=lambda r:r['fit']['error'])
 # Freeze selected offset from training only, compare unseen refined appearance camera subset.
 base0=fit_data(vv,p0,p1,0.,cache,club);hold=fit_data(vv,p0,p1,best['normalShiftM'],cache,club)
 # retain normal offset only if validation objective better; this is candidate selection not independent test
 bound=float(best['normalShiftM']) in [trial[0]['normalShiftM'],trial[-1]['normalShiftM']];z=best['normalShiftM'] if not bound and hold['error']<=base0['error']*1.01 and hold['support']>.10 else (fit['178410323'] if club else 0.)
 fit[bid]=float(z);fitrows.append({'way':bid,'edge':edge,'trial':trial,'normalFitM':best['normalShiftM'],'selectedNormalM':float(z),'boundaryFitRejected':bound,'fitDomain':'Geometry prior0–5m from observed turret, conservative shared registration fallback'if club else '[-5,7]m','validationAtZeroNormal':base0,'validationAtFitNormal':hold,'validationUsedForCandidateSelection':True})
 print(bid,best,base0,hold,'selected',z,flush=True)
del cache
# Bake train-only, independent whole pose-prior source photos ensure no color leakage.
# 0.105m atlas resolution; actual source angular sampling at range ~100m is ~.08m full resolution.
faces=[];atlas_out={};shifted={}
for bid in poly:
 shift=tangent*axis+fit[bid]*normal;pp=poly[bid]+shift;shifted[bid]=pp
 Y=24.45 if bid=='178410323' else 16.9 # Asia cornice triangulated; Club wall cornice inferred below observed turret
 for k,(p0,p1) in enumerate(zip(pp,np.roll(pp,-1,axis=0))):
  q,L=face_grid(p0,p1,grade,Y,.105);colors=[];meta=[]
  # Never project on neighbor-facing Club polygons; actual source shows Asia and trees occluding them.
  active=((bid=='178410323' and k in [1,2]) or (bid=='178410325' and k==4))
  for i in (clubtrain if bid=='178410325' else train) if active else []:
   v=sample(q,i,p0,p1,reduced=2)
   if v is None:continue
   colors.append(v[0]);meta.append((i,v[1],v[2]))
  if len(colors)<3:
   faces.append({'way':bid,'edge':k,'startXZ':p0.tolist(),'endXZ':p1.tolist(),'topY':Y,'bottomY':grade,'supportedTexels':0,'supportedAreaM2':0.,'atlas':None});continue
  S=np.array(colors);med,cnt,dev,obs=consensus(S)
  agree=np.nanmean(abs(S-med[None]),axis=-1)<.095; # NaNs fail
  # Require corroborating cameras spanning at least 9m, not sequence-adjacent duplicate rays.
  pos=np.stack([C[m[0]][[0,2]]for m in meta]);station=pos@axis;supportSpan=np.nanmax(np.where(agree,station[:,None,None],np.nan),axis=0)-np.nanmin(np.where(agree,station[:,None,None],np.nan),axis=0)
  ok=(cnt>=3)&(dev<.055)&(supportSpan>=9.)
  # Select sharpest actual corroborated source color using frontality, range, and robust-consensus residual.
  weight=np.array([x[1]**2/max(x[2],1) for x in meta]);er=np.nanmean(abs(S-med[None]),axis=-1)
  score=np.where(agree,er*3.0-.08*(weight/weight.max())[:,None,None],1e3)
  pick=score.argmin(0);yy,xx=np.indices(ok.shape);nearest=S[pick,yy,xx];# blend 65% robust median, 35% best supported source to retain detail
  pix=np.where(ok[...,None],.65*med+.35*nearest,0.)
  rgba=np.concatenate([np.clip(np.nan_to_num(pix)*255,0,255).astype('u1'),np.where(ok,255,0).astype('u1')[...,None]],axis=-1)
  name=f'{bid}-edge-{k:02d}-dusk-private.png';cv2.imwrite(str(O/name),rgba[..., [2,1,0,3]])
  cname=f'{bid}-edge-{k:02d}-contributors-private.png';cv2.imwrite(str(O/cname),np.where(ok,cnt,0).astype('u1'))
  h,w=ok.shape;area=L*(Y-grade)/(h*w)
  rows={'way':bid,'edge':k,'startXZ':p0.tolist(),'endXZ':p1.tolist(),'topY':Y,'bottomY':grade,'atlas':name,'supportMap':cname,'widthTexels':w,'heightTexels':h,'supportedTexels':int(ok.sum()),'supportedAreaM2':float(ok.sum()*area),'faceAreaM2':L*(Y-grade),'trainSupportViews':len(meta),'medianCorroborationSpanM':float(np.median(supportSpan[ok]))if ok.any()else 0.}
  # Validation camera separate from bake, but candidate offset validation is NOT independent.
  checks=[]
  for i in (clubvalidation if bid=='178410325' else validation):
   a=sample(q,i,p0,p1,reduced=2)
   if a is None:continue
   v=a[0];good=ok&np.isfinite(v[...,0]); 
   if good.sum()<50:continue
   er=np.mean(abs(pix-v),axis=-1);nearest0=np.mean(abs(nearest-v),axis=-1)
   checks.append({'viewIndex':i,'samples':int(good.sum()),'consensusRGBMAE':float(er[good].mean()),'oneSupportedSourceRGBMAE':float(nearest0[good].mean())})
  rows['appearanceCameraReserve']=checks
  faces.append(rows);atlas_out[(bid,k)]=rgba
  print('baked',bid,k,rows['supportedAreaM2'],rows['faceAreaM2'],flush=True)
# Whole withheld source photos: use registered provider pose, exclude obvious green/blue sky-like obstruction via fixed upper-wall domain only.
# No semantic labels available for whole reserves; report ungated support with pose mismatch explicitly.
allpose=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
holds=[q for q in allpose if q['role']=='appearance-reserve' and q['id']in files and 413<q['candidateCameraLocalM'][2]<555 and q['candidateCameraLocalM'][0]<220]
whole=[]
for r in faces:
 if r.get('atlas')is None or not r['supportedTexels']:continue
 q,L=face_grid(np.array(r['startXZ']),np.array(r['endXZ']),r['bottomY'],r['topY'],.105);rgba=atlas_out[(r['way'],r['edge'])]
 # upper wall above Y=11 m; no tuning on whole photos.
 vals=[]
 p0,p1=np.array(r['startXZ']),np.array(r['endXZ']);d=unit(p1-p0);n=np.array([-d[1],d[0]])
 for h0 in holds:
  c=np.array(h0['candidateCameraLocalM']);rot=np.array(h0['rotationCameraToWorld']);v=c[[0,2]]-(p0+p1)/2
  if np.dot(unit(v),n)<.25:continue
  im=cv2.imread(str(files[h0['id']]),cv2.IMREAD_REDUCED_COLOR_2)
  if im is None:continue
  h,w=im.shape[:2];x,y=proj(q,c,rot,h,w);ref=cv2.remap(im,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1].astype('f4')/255.
  ok=(rgba[...,3]>0)&(q[...,1]>=11)&~blocked_tower(q,c)
  # no heldout source masks: occlusion remains, and no texture cherry-pick.
  if ok.sum()<100:continue
  er=np.mean(abs(rgba[...,:3].astype('f4')/255.-ref),axis=-1)
  vals.append({'cameraId':h0['id'],'samples':int(ok.sum()),'RGBMAE':float(er[ok].mean())})
 whole.append({'way':r['way'],'edge':r['edge'],'views':vals})
# public numerical aggregate only - no camera IDs or exact private source pixels in report.
for f0 in whole:
 vals=f0['views']; f0['views']=[{k:v for k,v in row.items()if k!='cameraId'}for row in vals]
public={'title':'West Bund Asia Building & Shanghai Club mapped/photo-supported facade candidate','gradeYInferred':grade,'axisTangentXZ':axis.tolist(),'outwardNormalXZ':normal.tolist(),'sharedTangentialOffsetM':tangent,'buildings':[{'way':bid,'originalMappedFootprintXZ':poly[bid].tolist(),'candidateFootprintXZ':shifted[bid].tolist(),'normalOffsetM':fit[bid],'corniceTopY':24.45 if bid=='178410323'else 16.9,'corniceStatus':'Training triangulated front cornice'if bid=='178410323'else 'Illustrative wall cornice below observed dome'}for bid in poly],'fitResults':fitrows,'faces':faces,'wholeAppearanceReserveFixedUpperWall':whole,'totalSupportedTexels':sum(r['supportedTexels']for r in faces),'totalSupportedAreaM2':sum(r['supportedAreaM2']for r in faces),'trainBakeViews':len(train),'refinedValidationViews':len(validation),'wholeReservedPhotographsWithAvailableSource':len(holds),'limits':'Mapped translated footprint candidate, not measured survey; regularized source camera positions and source dusk appearance not albedo. Lower walls often unobserved/occluded; transparency marks unsupported samples, not physical holes. Refined validation used for shift selection, true whole reserved registered poses evaluated without static masks at upper wall, includes occlusions/pose errors. No actual render or exact roof/back architecture claim.'}
(O/'facades-public.json').write_text(json.dumps(public,indent=2));print('TOTAL',public['totalSupportedAreaM2'],public['totalSupportedTexels'],flush=True)
