"""Seven calibrated TRAIN photographs projected onto the corrected north bank.
Use exact corrected subset visibility, foreground/sky/vegetation exclusion,
manual training-only lamp glow masks, physical monument occlusion, independent
multi-view consistency and measured stereo where present. No holdout colors.
Source pixels remain original, no inpainting or invented architecture."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,minimum_filter
p=Path(__file__).resolve().parent;s=p/'north-context-1016';d=s/'joint-bank-1091';out=d/'native-projector-1101';out.mkdir(exist_ok=True)
G=json.load(open(s/'actual-north-context-1029-private.json'));V=[q for q in json.load(open(s/'views-1016-private.json')) if q['role']=='train'];assert len(V)==7
H,W=V[0]['shape'];F=V[0]['F'];yy,xx=np.mgrid[:H,:W];r0=np.stack([(xx+.5-W/2)/F,(yy+.5-H/2)/F,np.ones_like(xx)],-1).astype('f4')
# Conservative, TRAIN-only foreground lamp/glow ellipses, image coordinates.
lamps={'train--189':[(250,475,130,35),(448,472,36,35),(590,470,41,37),(806,465,76,59)],'train--142':[(37,468,55,42),(145,470,80,28),(454,464,42,39),(729,464,67,58)],'train--91':[(35,455,70,30),(215,451,55,32),(322,451,35,33),(445,447,42,37),(646,448,54,49)],'train--21':[(170,453,37,35),(316,448,44,42),(668,440,68,68)],'train-59':[(83,443,50,30),(247,434,46,41),(716,428,87,83)],'train-150':[(343,430,104,110)],'train-250':[(124,404,60,65)]}
mon=json.load(open(s/'memorial-1078/geometry-1078-private.json'));pylon=np.asarray(mon['pylonVertices'],dtype='f4').reshape(-1,3)
# Reraster corrected geometry at exactly those source cameras, in same order
# as candidate.out from 1091; read only the seven train records.
with open(d/'candidate.out','rb') as f:
 for q in V:
  q['ids']=np.frombuffer(f.read(W*H*4),np.int32).reshape(H,W);q['z']=np.frombuffer(f.read(W*H*4),np.float32).reshape(H,W)
  q['im']=np.asarray(Image.open(s/(q['name']+'-private.png')).convert('RGB')).astype('f4')/255.
  q['R']=np.asarray(q['R'],dtype='f4');q['C']=np.asarray(q['C'],dtype='f4')
  q['radial']=q['z']*np.linalg.norm(r0,axis=-1)
  L=np.load(s/'geometry-audit-1061'/(q['name']+'-raster-1061-private.npz'));q['building']=L['building'].astype(bool)
  # Refine coarse panorama semantic contour against native smooth sky. Fit
  # a robust low-order continuous sky-color field on conservative sky pixels.
  # Sky-colored connected low-texture pixels touching actual sky are excluded,
  # including gaps erroneously labeled as building in the low-res label map.
  sk=L['sky'].astype(bool);x0=(xx-W/2)/W;y0=(yy-H/2)/H;A=np.stack([np.ones_like(x0),x0,y0,x0*x0,x0*y0,y0*y0],-1);seed=sk&(yy<470);X=A[seed][::6];Y=q['im'][seed][::6];beta=np.linalg.lstsq(X,Y,rcond=None)[0]
  for _ in range(3):
   e=np.abs(X@beta-Y).mean(-1);ok=e<max(.014,np.quantile(e,.85));beta=np.linalg.lstsq(X[ok],Y[ok],rcond=None)[0]
  fit=A@beta;err=np.abs(q['im']-fit).mean(-1);gray=q['im'].mean(-1);blur=cv2.blur(gray,(7,7));std=np.sqrt(np.maximum(cv2.blur(gray*gray,(7,7))-blur*blur,0.));cand=(err<.036)&(std<.029)&(yy<510);n,cc=cv2.connectedComponents(cand.astype('u1'),8);ids=np.unique(cc[cand&sk]);ids=ids[ids>0];skyRef=np.isin(cc,ids);skyRef=cv2.dilate(skyRef.astype('u1'),np.ones((3,3),'u1'))>0;q['skyRefPixels']=int((skyRef&q['building']).sum());q['building']&=~skyRef
  # Semantic classification is interpolated from the same trained source;
  # eroded building labels already exclude a conservative contour margin.
  B=q['building'];mask=np.zeros((H,W),np.uint8)
  for cx,cy,rx,ry in lamps[q['name']]:cv2.ellipse(mask,(cx,cy),(rx,ry),0,0,360,255,-1)
  # Project actual 1078 monument separately and exclude any potentially
  # occluding real pylon silhouette from a background building texture.
  Q=(pylon-q['C'])@q['R'].T;pts=Q[:,:2]/Q[:,2,None]*F+[W/2,H/2];hp=cv2.convexHull(np.rint(pts).astype('i4'));cv2.fillConvexPoly(mask,hp,255);mask=cv2.dilate(mask,np.ones((7,7),'u1'))
  geometric=(q['ids']>=0)&(q['z']>100)&(q['z']<3000);depthBad=np.zeros((H,W),bool);direct=np.zeros((H,W),bool)
  dep=p/'north-city-native-1023'/(q['name']+'-depth-private.npz')
  if dep.exists():
   D=np.load(dep);dist,loc=distance_transform_edt(~D['crossSupported'],return_indices=True);sd=D['depth'][tuple(loc)];near=dist<5.5;tol=np.maximum(12.,.055*q['z']);depthBad=near&(sd<q['z']-tol);direct=near&(np.abs(sd-q['z'])<tol)
  q['ok']=geometric&B&(mask==0)&~depthBad;q['direct']=direct;q['block']=mask;q['world']=q['C']+(r0*q['z'][...,None])@q['R']
  # Preserve source image RGB even in rejected alpha, no photo edits.
# Source correspondence support on corrected modeled planes, require a
# distinct matching training exposure. Bright-window state changes permitted
# modestly; inconsistent large foreground lamp/glow never promoted.
rows=[];byObject={};proof=Image.new('RGB',(3*480,7*355),'#222');dr=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
for i,q in enumerate(V):
 support=np.ones((H,W),np.uint8);visible=np.ones_like(support);direct=q['direct'].copy();valid0=q['ok'];im=q['im'];finite=np.isfinite(q['world']).all(-1);X=q['world'].reshape(-1,3);baseId=q['ids'];errAcc=np.zeros((H,W),np.float32)
 for j,t in enumerate(V):
  if i==j:continue
  Q=((X-t['C'])@t['R'].T).reshape(H,W,3);Z=Q[...,2];uv=Q[...,:2]/np.maximum(Z[...,None],.01)*F+[W/2,H/2];x=np.clip(np.rint(uv[...,0]-.5),0,W-1).astype('i4');y=np.clip(np.rint(uv[...,1]-.5),0,H-1).astype('i4');inside=(uv[...,0]>=.5)&(uv[...,0]<W-.5)&(uv[...,1]>=.5)&(uv[...,1]<H-.5)&(Z>100)&finite
  # Model z-buffer check at the second source and actual label/foreground gate.
  same=inside&(t['ids'][y,x]==baseId)&(np.abs(t['z'][y,x]-Z)<np.maximum(2.5,.007*Z))&t['ok'][y,x]&valid0
  c=cv2.remap(t['im'],(uv[...,0]-.5).astype('f4'),(uv[...,1]-.5).astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  # Compare both bounded RGB difference and normalized color after a small
  # exposure shift. An isolated bright window cannot support a broad glow.
  Y=im.mean(-1);Y2=c.mean(-1);chrom=np.abs(im/(Y[...,None]+.09)-c/(Y2[...,None]+.09)).mean(-1);rgb=np.abs(im-c).mean(-1)
  agree=same&((rgb<.115)|((chrom<.13)&(np.abs(Y-Y2)<.23)))
  support+=agree;visible+=same;direct|=agree&t['direct'][y,x];errAcc+=np.where(agree,rgb,0)
 # One independent match required for appearance, two for stronger coverage;
 # if cross-supported stereo directly matches model, permit 2 sources.
 keep=valid0&(support>=2);strong=keep&((support>=3)|direct)
 # Use a narrow transition at unsupported edges, robust source alpha stronger
 # only where >=3 or independently depth matched, weak pixels capped 0.65.
 feather=np.minimum(cv2.distanceTransform(keep.astype('u1'),cv2.DIST_L2,3)/2.5,1.);alpha=feather*np.where(strong,1.,.65);rgba=np.concatenate([im,alpha[...,None]],-1);Image.fromarray(np.uint8(np.clip(rgba*255,0,255))).save(out/(q['name']+'-1101-rgba-private.png'))
 # Save corrected geometric radial depth and local object identity; actual
 # Blender pass IDs will be mapped on exact scene load before building group.
 np.savez_compressed(out/(q['name']+'-1101-visibility-private.npz'),ids=baseId,radial=q['radial'],keep=keep,strong=strong)
 for id in np.unique(baseId[keep]):
  m=baseId==id;rec=byObject.setdefault(int(id),{'object':G[int(id)]['object'],'objectId':int(id),'visibleTrainPixels':0,'validTrainPixels':0,'strongTrainPixels':0,'directTrainPixels':0,'views':0,'colorSamples':[]});rec['visibleTrainPixels']+=int((m&valid0).sum());rec['validTrainPixels']+=int((m&keep).sum());rec['strongTrainPixels']+=int((m&strong).sum());rec['directTrainPixels']+=int((m&keep&direct).sum());rec['views']+=1;rec['colorSamples'].extend(im[m&keep][::max(1,int((m&keep).sum()/500))].tolist())
 # Aggregate visibility denominator across all valid source object pixels,
 # including views with no qualified support.
 for id in np.unique(baseId[valid0&~keep]):
  if id in byObject and not np.any((baseId==id)&keep):byObject[int(id)]['visibleTrainPixels']+=int(((baseId==id)&valid0).sum())
 rows.append({'source':q['name'],'buildingGatePixels':int(valid0.sum()),'crossViewColorPixels':int(keep.sum()),'strongPixels':int(strong.sum()),'directStereoPixels':int((keep&direct).sum()),'lampAndMemorialExclusionPixels':int((q['block']>0).sum()),'refinedSkyFromBuildingPixels':q['skyRefPixels']})
 a=np.uint8(im*255);b=a.copy();b[~valid0]=(b[~valid0]*.2).astype('u1');c=a.copy();c[~keep]=(c[~keep]*.16).astype('u1');c[keep&~strong]=(c[keep&~strong]*.5+np.array([140,104,36])*.5).astype('u1')
 for j,A in enumerate([a,b,c]):proof.paste(Image.fromarray(A).resize((480,341)),(480*j,355*i));dr.text((480*j+3,355*i+2),q['name']+' '+['source','semantic+near gate','multi-view qualified'][j],font=font,fill='white',stroke_width=2,stroke_fill='black')
 print(rows[-1],flush=True)
for r in byObject.values():
 r['visibleTrainPixels']=sum(int(((q['ids']==r['objectId'])&q['ok']).sum()) for q in V);a=np.asarray(r.pop('colorSamples'));r['medianQualifiedRGB']=np.median(a,0).tolist();r['qualifiedFraction']=r['validTrainPixels']/max(1,r['visibleTrainPixels']);r['eligible']=r['object'].startswith('solid north context') and r['validTrainPixels']>=900 and r['views']>=3 and r['qualifiedFraction']>=.24
O=sorted(byObject.values(),key=lambda r:-r['validTrainPixels']);proof.save(out/'proof-1101-private.jpg',quality=92)
report={'sources':rows,'objects':O,'eligibleObjects':sum(r['eligible'] for r in O),'qualifiedColorPixels':sum(r['crossViewColorPixels'] for r in rows),'strongColorPixels':sum(r['strongPixels'] for r in rows),'limits':'Train-only corrected subset modeled geometry; alpha derived from semantic building labels, source near lamp+monument manual/geometry exclusion, actual stereo foreground contradiction where available, independent source color agreement. No source pixels modified, no holdout training; texture is not a measured full facade. True render comparison required.'};(out/'report-1101-public.json').write_text(json.dumps(report,indent=2));print({'eligible':report['eligibleObjects'],'qualified':report['qualifiedColorPixels'],'strong':report['strongColorPixels']},flush=True)
