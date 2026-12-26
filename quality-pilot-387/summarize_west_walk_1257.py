"""Actual historic West night walk at two verified walking positions.
No matched walking photograph; report reproducible geometry/lighting state
and actual render proof, not pixel accuracy against a fake reference."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/west-walk-night-1224-actual');fs=['west-center-base','west-center-fixedCapWalk','west-translated-fixedCapWalk'];R=[json.load(open(p/(f+'-report.json'))) for f in fs];a=[np.asarray(Image.open(p/(f+'-oidn.png')).convert('RGB'),'f4')/255 for f in fs]
assert all(q['actual'] and q['verifiedSafeEnvelope'] for q in R);dist=float(np.linalg.norm(np.array(R[1]['cameraWorldM'])-np.array(R[2]['cameraWorldM'])));assert dist>20
labels=['Prior actual walking-eye view','Updated actual same walking-eye position','Updated actual translated walking-eye position']
proof=Image.new('RGB',(1024,3*675),'#222');dr=ImageDraw.Draw(proof)
for i,f in enumerate(fs):
 im=Image.open(p/(f+'-oidn.png')).convert('RGB');proof.paste(im,(0,i*675));dr.text((8,i*675+645),labels[i],fill='white')
proof.save(p/'comparison-1257-private.jpg',quality=94)
row={'actualRenderedViews':R,'walkingTranslationM':dist,'samePositionMeanRGBChange':float(abs(a[1]-a[0]).mean()),'limits':'Actual physical-rendered walking-height images, not matched photograph quality evaluation. Fixed night illumination and haze clearly improve recognizability; mistextured pedestal, inaccurate foliage, facade overexposure and foreground lighting remain. No lifelike claim.'};(p/'walk-1257-public.json').write_text(json.dumps(row,indent=2));print(row)
