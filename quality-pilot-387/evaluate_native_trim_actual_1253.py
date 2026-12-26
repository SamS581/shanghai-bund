"""Fixed union of old/new object silhouette in the three independently
withheld promenade photos, actual identical camera and light state.
Native sky diagnostic also distinguishes previous mislabeled sky pixels.
No fit or selection of geometry from heldout data."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');base=p/'north-context-1016';d=base/'white-panels-1199';a=p/'north-trim-1253-actual';rows=[];proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof)
qdir=p/'north-context-mapillary-1214/lot91-1227';OLD={q['name']:q for q in json.load(open(base/'views-1016-private.json'))};NEW={q['name']:q for q in json.load(open(qdir/'holdout-views-private.json'))}
def cross_crop_mask(q0,q1,M):
 assert np.linalg.norm(np.array(q0['C'])-q1['C'])<1e-7
 h,w=q1['shape'];h0,w0=q0['shape'];Y,X=np.mgrid[:h,:w]
 V=np.stack([(X-w/2)/q1['F'],(Y-h/2)/q1['F'],np.ones_like(X)],-1)
 A=V@np.array(q1['R'])@np.array(q0['R']).T
 uv=A[...,:2]/A[...,2,None]*q0['F']+[w0/2,h0/2]
 return cv2.remap(M.astype('u1'),uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
for j,k in enumerate(['holdout--160','holdout--83','holdout-121']):
 files=[qdir/(k+'-private.png'),p/'lot91-1235-actual'/(k+'-lot91-oidn.png'),a/(k+'-trim-oidn.png')]
 if not all(x.exists() for x in files):continue
 ims=[Image.open(x).convert('RGB') for x in files];I=[np.array(q,'f4')/255 for q in ims];raw=np.load(d/(k+'-fixed-1253-mask.npz'));m={n:cross_crop_mask(OLD[k],NEW[k],raw[n]) for n in raw.files};out={'case':k,'regions':{}}
 for name,M in [('targetUnion',m['target']),('nativeSky',m['target']&m['nativeSky']),('conservativeNonSky',m['target']&m['conservativeNonSky']),('whole',np.ones(I[0].shape[:2],bool))]:
  if not M.any():continue
  z=[float(abs(q[M]-I[0][M]).mean()) for q in I[1:]];out['regions'][name]={'pixels':int(M.sum()),'priorMAE':z[0],'candidateMAE':z[1],'relativeImprovementPct':100*(1-z[1]/max(z[0],1e-8))}
 for n,im in enumerate(ims):
  im.thumbnail((500,330));proof.paste(im,(n*500,j*350));dr.text((n*500+3,j*350+330),k+' | '+['withheld photo','prior actual','native trim actual'][n],fill='white')
 rows.append(out)
proof.save(d/'native-trim-1253-actual-proof-private.jpg',quality=94);(d/'native-trim-1253-actual-public.json').write_text(json.dumps({'rows':rows,'limits':'Frozen source-fit native sky trim and fixed geometric target, actual renderer. Fixed diagnostic mask reprojected by exact shared camera center and pinhole rotations into the wider actual frame. Native sky diagnostic is color-consistency rather than exact semantic truth. No walking-height source matching or photoreal claim.'},indent=2));print(rows)
