"""Fixed union of old/new object silhouette in the three independently
withheld promenade photos, actual identical camera and light state.
Native sky diagnostic also distinguishes previous mislabeled sky pixels.
No fit or selection of geometry from heldout data."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');base=p/'north-context-1016';d=base/'white-panels-1199';a=p/'north-trim-1253-actual';rows=[];proof=Image.new('RGB',(1500,350*3),'#222');dr=ImageDraw.Draw(proof)
for j,k in enumerate(['holdout--160','holdout--83','holdout-121']):
 files=[base/(k+'-private.png'),p/'lot91-1235-actual'/(k+'-lot91-oidn.png'),a/(k+'-trim-oidn.png')]
 if not all(x.exists() for x in files):continue
 ims=[Image.open(x).convert('RGB') for x in files];I=[np.array(q,'f4')/255 for q in ims];m=np.load(d/(k+'-fixed-1253-mask.npz'));out={'case':k,'regions':{}}
 for name,M in [('targetUnion',m['target']),('nativeSky',m['target']&m['nativeSky']),('conservativeNonSky',m['target']&m['conservativeNonSky']),('whole',np.ones(I[0].shape[:2],bool))]:
  if not M.any():continue
  z=[float(abs(q[M]-I[0][M]).mean()) for q in I[1:]];out['regions'][name]={'pixels':int(M.sum()),'priorMAE':z[0],'candidateMAE':z[1],'relativeImprovementPct':100*(1-z[1]/max(z[0],1e-8))}
 for n,im in enumerate(ims):
  im.thumbnail((500,330));proof.paste(im,(n*500,j*350));dr.text((n*500+3,j*350+330),k+' | '+['withheld photo','prior actual','native trim actual'][n],fill='white')
 rows.append(out)
proof.save(d/'native-trim-1253-actual-proof-private.jpg',quality=94);(d/'native-trim-1253-actual-public.json').write_text(json.dumps({'rows':rows,'limits':'Frozen source-fit native sky trim and fixed geometric target, actual renderer. Native sky diagnostic is color-consistency rather than exact semantic truth. No walking-height source matching or photoreal claim.'},indent=2));print(rows)
