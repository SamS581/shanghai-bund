"""Propose continuous, visual-only endpoint ground and rail. Calibrated
training western edge picks, measured existing end grades and rail crest,
OSM bank shape, south source shade anchors. Reject any claim of new
navigation or exact survey geometry. Capture-only color atlas has separate
alpha where at least two terrain-labeled training views agree."""
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from scipy.ndimage import gaussian_filter
p=Path(__file__).resolve().parent;out=p/'endpoint-surface-1052';out.mkdir(exist_ok=True)
d=p/'endpoint-native-1044';E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
M=json.load(open(p/'endpoint-map-1039/endpoint-map-1039-public.json'))
Pav=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
V={q['name']:q for q in json.load(open(d/'views-1044-private.json'))}
crest=np.array(json.load(open(p/'rail-crest-current-549-private.json')))
anchors=json.load(open(d/'manual-shade-tracks-1048-public.json'))['southAnchors']
obs={
'north-train--198.47':[(130,690),(240,570),(315,495),(420,444)],
'north-train--189.02':[(100,670),(230,575),(340,505),(420,463)],
'north-train--183.22':[(135,700),(250,585),(350,500),(440,462)],
'north-train--170.26':[(205,620),(315,540),(400,480)],
'south-train-294.03':[(1390,525),(1220,500),(1070,480),(900,454)],
'south-train-285.22':[(1380,540),(1170,514),(1000,489),(820,457)],
'south-train-274.96':[(1360,610),(1170,557),(980,515),(820,477)],
'south-train-262.10':[(1380,650),(1150,590),(1000,538),(820,478)]}
def ground(x,z):
 zz=np.clip(z,E[0,0],E[-1,0]);a,b,c=Pav['planeYXZ'];y=a*x+b*zz+c
 for q in Pav['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((zz-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*zz+c)*t
 return y
def project(W,q):
 a=(W-np.array(q['C']))@np.array(q['R']).T
 return a[...,:2]/np.maximum(a[...,2,None],.01)*q['F']+[700,425],a[...,2]
def invert(pts,q):
 C=np.array(q['C']);ray=np.c_[(np.array(pts)-[700,425])/q['F'],np.ones(len(pts))]@np.array(q['R']);t=(ground(C[0],C[2])-C[1])/ray[:,1]
 for _ in range(8):
  W=C+t[:,None]*ray;t=(ground(W[:,0],W[:,2])-C[1])/ray[:,1]
 return C+t[:,None]*ray
def smoothstep(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
report=[];plans={};allobs=[]
for direction,sign,e,ce in [('north',-1,E[0],crest[0]),('south',1,E[-1],crest[-1])]:
 z0=e[0];x0=e[1];st=sorted([q for q in M['visualOnlyStations'] if q['direction']==direction],key=lambda q:q['stationM']);mz=np.array([q['stationM'] for q in st]);mb=np.array([q['mappedWaterEdgeX'] for q in st]);mp=np.array([q['mappedPedestrianX'] for q in st])
 zfar=mz.min() if sign<0 else mz.max();D=abs(zfar-z0);dist=np.r_[np.arange(0,D,1.),D];z=z0+sign*dist
 # Map lateral shift from prior terminal crest, then optional south identified
 # shade anchors provide two approximate rail centers, not exact posts.
 bank=np.interp(z,mz,mb);off0=float(ce[1]-bank[0])
 if sign>0:
  od=[0,anchors[0]['worldM'][2]-z0,anchors[1]['worldM'][2]-z0,75,D];ov=[off0,anchors[0]['distanceEastOfMappedBankM'],anchors[1]['distanceEastOfMappedBankM'],2.65,2.65]
  off=np.interp(dist,od,ov)
 else:off=np.full_like(dist,off0)
 east=bank+off;east[0]=ce[1]
 # Robust fit approximate west edge in near corridor from visible ground
 # picks; crowd/occlusion uncertainty is higher in southern plaza.
 pts=[]
 for k,uv in obs.items():
  if V[k]['heading']!=direction:continue
  W=invert(uv,V[k]);allobs.append({'case':k,'trainingPx':uv,'worldGroundM':W.tolist()})
  pts.extend(W)
 pts=np.array(pts);r=(pts[:,2]-z0)*sign;sel=(r>=0)&(r<=70)&(pts[:,0]<np.interp(pts[:,2],mz,mb)+off0-1)
 r=r[sel];x=pts[:,0][sel]
 fit=least_squares(lambda a:a[0]+a[1]*r-x,[x0-5,.15 if sign<0 else .4],loss='soft_l1',f_scale=1.3,bounds=([-100,-.25],[200,1.0]))
 near=fit.x[0]+fit.x[1]*dist
 widthNear=np.clip(east-near,8.,24.)
 # Far extent follows mapped setback only; approximate width, no exact
 # measured path. Blend over 45–95 m; ensure no sudden dramatic widening.
 farWidth=np.clip(2*np.interp(z,mz,mb-mp)+ (0 if sign<0 else 0.5),10.,22.)
 w=widthNear*(1-smoothstep((dist-45)/50))+farWidth*smoothstep((dist-45)/50)
 west=east-w;seamWest=float(fit.x[0]);west[0]=seamWest
 # First point is adjusted by Blender to actual deck mesh seam once loaded.
 y=ground((east+west)/2,z);plan=np.c_[z,west,east,y]
 plans[direction]={'stationsM':plan.tolist(),'seamRouteCenterM':x0,'seamCrestM':ce.tolist(),'fit':fit.x.tolist(),'lengthM':D,'estimatedWidthRangeM':[float(w.min()),float(w.max())]}
 # Atlas: UV x across width, y forward. Stop if very far with poor support.
 NN=256;MM=int(np.ceil(D/.15));u=(np.arange(NN)+.5)/NN;v=(np.arange(MM)+.5)/MM
 z2=z0+sign*v*D;west2=np.interp(v*D,dist,west);east2=np.interp(v*D,dist,east)
 X=west2[:,None]+(east2-west2)[:,None]*u[None,:];Z=np.broadcast_to(z2[:,None],X.shape);Y=ground(X,Z);W=np.stack([X,Y,Z],-1)
 rgb=[];grades=[]
 for q in V.values():
  if q['heading']!=direction or q['role']!='train':continue
  uv,depth=project(W,q);xmap=uv[...,0].astype('f4');ymap=uv[...,1].astype('f4')
  image=np.asarray(Image.open(d/(q['name']+'-private.jpg')).convert('RGB'))
  L=np.asarray(Image.open(d/(q['name']+'-labels-private.png')))
  land=np.isin(L,[0,1]).astype('u1');land=cv2.erode(land,np.ones((5,5),'u1'))
  keep=cv2.remap(land,xmap,ymap,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
  keep&=(depth>6)&(depth<100)&(ymap>=420)&(ymap<849)&(xmap>=1)&(xmap<1399)
  # Conservative gate: roadlike colors (avoid bright warm blobs, sky-like
  # blues, overexposed skin). Source-only semantics and paired color.
  A=cv2.remap(image,xmap,ymap,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255.
  keep&=(A.max(2)-A.min(2)<.19)&(A.mean(2)>.17)&(A.mean(2)<.82)
  rgb.append(A);grades.append(keep)
 A=np.stack(rgb);G=np.stack(grades);count=G.sum(0)
 with np.errstate(invalid='ignore'):
  med=np.ma.median(np.ma.array(A,mask=np.broadcast_to(~G[...,None],A.shape)),axis=0).filled(0)
 agree=(np.max(np.abs(A-med[None]),axis=-1)<.095)&G
 n=agree.sum(0)
 C=np.sum(A*agree[...,None],axis=0)/np.maximum(n[...,None],1)
 # Binary alpha softened at observation support edges, no synthetic fill.
 valid=(n>=2)&(X>west2[:,None]+.45)&(X<east2[:,None]-.55)
 alpha=np.where(valid,np.minimum(1,gaussian_filter(valid.astype('f4'),.75)*1.7),0.)
 rgba=(np.concatenate([C,alpha[...,None]],-1)*255).clip(0,255).astype('u1')
 Image.fromarray(rgba).save(out/(direction+'-training-ortho-rgba-private.png'))
 np.savez_compressed(out/(direction+'-atlas-support-private.npz'),counts=n.astype('u1'),widthM=east2-west2,z=z2)
 coverage=float(valid.mean());area=float(np.sum(valid*(east2-west2)[:,None]/NN*(D/MM)))
 report.append({'direction':direction,'visualLengthM':D,'widthRangeM':plans[direction]['estimatedWidthRangeM'],'westTrainingPicks':int(sel.sum()),'medianApproximateWestResidualM':float(np.median(np.abs(fit.fun))),'supportedSurfaceM2':area,'atlasCoverage':coverage,'atlasResolution':[NN,MM]})
 print(direction,report[-1],flush=True)
# Project only candidate geometry onto frozen reserve views, not used for fit.
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',20)
proof=Image.new('RGB',(1400,3*450),'#222');ev=[]
for i,q in enumerate([v for v in V.values() if v['role']=='holdout']):
 t=np.array(plans[q['heading']]['stationsM']);z=t[:,0];w=t[:,1];e=t[:,2];y=t[:,3];im=Image.open(d/(q['name']+'-private.jpg'));dr=ImageDraw.Draw(im)
 for x,col,offset in [(w,'#57cc77',0),(e,'#00d8ff',0),(e,'#ff65c3',1.1)]:
  a,depth=project(np.c_[x,y+offset,z],q);ok=(depth>3)&(a[:,0]>=-100)&(a[:,0]<=1500)&(a[:,1]>=-100)&(a[:,1]<950)
  for j in range(1,len(a)):
   if ok[j] and ok[j-1]:dr.line([tuple(a[j-1]),tuple(a[j])],fill=col,width=4)
 dr.text((8,8),q['name']+' | green west / cyan deck / pink rail',font=font,fill='white',stroke_width=2,stroke_fill='black');proof.paste(im.resize((700,425)),((i%2)*700,(i//2)*450))
proof.save(out/'reserve-projection-1052-private.jpg',quality=94)
(out/'plan-1052-private.json').write_text(json.dumps({'plans':plans,'trainingEdgePicks':allobs},indent=2))
(out/'plan-1052-public.json').write_text(json.dumps({'directions':report,'mapAttribution':M['mapAttribution'],'limits':'Visual-only approximate exterior extension, kept separate from route envelope. Apparent western base edges inverted using captured-end grade, robust fit; no exact grade/width beyond captures. Source atlas contains pixels with at least two static-classified agreeing training observations, no reserve fitting. Uncovered region is visually estimated. Actual scene seam adjustment and independent actual renderer comparison pending.'},indent=2))
