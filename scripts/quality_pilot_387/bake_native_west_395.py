"""Current dusk photographic color on physically modeled landmark quads.
Only original TRAIN captures, geometric projection and semantic building masks.
Nearest-angle sharp sample chosen where at least two independent images agree.
No withheld view, no generated imagery, no unobserved texture claim."""
import json,gzip,ast,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
cv2.setNumThreads(2);root=Path('quality-pilot-387');out=root/'native-west-395';out.mkdir(exist_ok=True)
M=json.load(open('release382/Full-scene/scene-manifest.json'));meta=json.load(gzip.open(root/'landmarks.json.gz'))['landmarks'];cons={x['id']:x for x in M['historicConsensus']['rows']};poses=[p for p in json.load(open('capture/poses.json'))['poses'] if p['role']=='train']
targets={'178407325':[1,5],'178407318':[1,14,15,16,18],'178408820':[4],'178408810':[4],'178405872':[2],'178405875':[2],'177998982':[3],'177998986':[1],'177995050':[4],'1196704498':[4],'1196704497':[3]}
def remap(im,lon,lat,mode):
 h,w=im.shape[:2];return cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),mode,borderMode=cv2.BORDER_WRAP)
results=[]
for line in (Path('/tmp/west395-bake.log').read_text().splitlines() if Path('/tmp/west395-bake.log').is_file() else []):
 if line.startswith("{'id':"):
  try:results.append(ast.literal_eval(line))
  except:pass
done={(r['id'],r['part']) for r in results}
for q in meta:
 if q['id'] not in targets or q['id'] not in cons:continue
 c=cons[q['id']];dx=c['frontXZ'][0]-q['frontEdge']['x'];dz=c['frontXZ'][1]-q['frontEdge']['z']
 for j in targets[q['id']]:
  if j>=len(q['parts']) or (q['id'],j) in done:continue
  p=q['parts'][j];P=np.asarray(p['position']).reshape(-1,3)+[dx,-3.4,dz];UV=np.asarray(p['uv']).reshape(-1,2)
  if len(P)!=4 or np.ptp(UV[:,0])<.8 or np.ptp(UV[:,1])<.8:continue
  A=np.linalg.lstsq(np.c_[UV,np.ones(len(UV))],P,rcond=None)[0]
  if np.max(np.linalg.norm(np.c_[UV,np.ones(len(UV))]@A-P,axis=1))>.02:continue
  w0=np.linalg.norm(A[0]);h0=np.linalg.norm(A[1]);ctr=P.mean(0)
  W=int(np.clip(round(w0*18),160,1600));H=int(np.clip(round(h0*18),160,1200));Y,X=np.mgrid[:H,:W].astype('f4');Pww=np.stack([(X+.5)/W,1-(Y+.5)/H,np.ones_like(X)],-1)@A
  normal=np.cross(A[0],A[1]);normal/=np.linalg.norm(normal)
  views=[]
  for s in poses:
   d=np.asarray(s['cameraLocalM'])-ctr;dist=np.linalg.norm(d);cos=abs(d@normal)/dist
   if dist<240 and cos>.48 and Path('full-originals',s['id']+'.jpg').is_file():views.append((dist/cos**2,s))
  views=sorted(views,key=lambda x:x[0])[:7]
  if len(views)<2:continue
  colors=[];masks=[]
  for rank,(_,s) in enumerate(views):
   rays=(Pww-np.asarray(s['cameraLocalM']))@np.asarray(s['rotationCameraToWorld']);nn=np.linalg.norm(rays,axis=-1);u=(np.arctan2(rays[...,0],-rays[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(rays[...,1]/nn,-1,1))/np.pi
   I=np.asarray(Image.open(Path('full-originals',s['id']+'.jpg')).convert('RGB'));L=np.asarray(Image.open(Path('capture/train',s['id']+'-labels.png')))
   col=remap(I,u,v,cv2.INTER_CUBIC);lab=remap(L,u,v,cv2.INTER_NEAREST);ok=np.isin(lab,[2,3]);ok=cv2.erode(ok.astype('u1'),np.ones((3,3),'u1'))>0
   colors.append(col);masks.append(ok)
  C=np.stack(colors);V=np.stack(masks);# Choose nearest-angle source with repeated color support.
  scores=np.zeros(V.shape,'i2')
  for k in range(len(C)):
   for l in range(len(C)):
    if k==l:continue
    dif=np.max(np.abs(C[k].astype('i2')-C[l].astype('i2')),axis=2);scores[k]+=V[k]&V[l]&(dif<32)
  best=np.argmax(scores,axis=0);Y0,X0=np.mgrid[:H,:W];selected=C[best,Y0,X0];support=scores.max(0)>=1
  # Small fill to smooth isolated mask pinholes; otherwise preserve native base.
  d,inds=distance_transform_edt(~support,return_indices=True);near=selected[tuple(inds)];fill=(~support)&(d<2.5);selected[fill]=near[fill]
  alpha=np.where(support,255,np.where(fill,190,0)).astype('u1');alpha=cv2.GaussianBlur(alpha,(3,3),.65)
  fn=f"{q['id']}-{j}-dusk.png";Image.fromarray(np.dstack([selected,alpha])).save(out/fn,compress_level=4)
  rep={'id':q['id'],'name':q['name'],'part':j,'texture':fn,'dimensions':[W,H],'sourceViews':len(views),'observedPixels':int(support.sum()),'smallFillPixels':int(fill.sum()),'coverage':float(support.mean()),'source':'andreymaznyak Mapillary CC BY-SA4.0 original training views, semantic building masks','limits':'Physical plane projection with multi-view RGB consensus; inferred face geometry, actual pixel colors. No heldout photos.'};results.append(rep);print(rep,flush=True)
(out/'report.json').write_text(json.dumps({'parts':results},indent=2))
