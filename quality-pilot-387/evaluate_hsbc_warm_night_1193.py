"""Independent 2026 matched modern camera and translated walking eye,
fixed region masks from 1187. Compare physically shaded wash added to
same geometry-gated candidate, not training image."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'modern-west-night-1187/actual';e=p/'customs-cc0-night-1165/independent-2014-actual';k='west-00'
im=[Image.open(f).convert('RGB') for f in [d/(k+'-ref-undistorted.png'),d/'projected'/(k+'-oidn.png'),d/'warm'/(k+'-oidn.png')]];a=[np.asarray(x,'f4')/255 for x in im];W,H=im[0].size;errs={}
for name in ['HSBC-main','HSBC-dome','Customs-front','Customs-clock']:
 M=np.asarray(Image.open(d/(k+'-'+name+'-mask.png')))>0;be=float(np.abs(a[1][M]-a[0][M]).mean());ve=float(np.abs(a[2][M]-a[0][M]).mean());errs[name]={'priorMAE':be,'warmMAE':ve,'relativeImprovementPct':100*(1-ve/max(1e-6,be))}
proof=Image.new('RGB',(W*3,H+26+512+24),'#222');dr=ImageDraw.Draw(proof)
for i,(x,label) in enumerate(zip(im,['Independent April 2026','2025 source-static projection candidate','Same plus 3D warm floodlights'])):proof.paste(x,(i*W,0));dr.text((i*W+5,H+4),label,fill='white')
for i,(variant,label) in enumerate([('projected','Previous walking eye'),('warm','Physical floodlights walking eye')]):
 x=Image.open(e/variant/'eye-oidn.png').convert('RGB');proof.paste(x,(i*W,H+26));dr.text((i*W+5,H+26+512+4),label,fill='white')
proof.save(d/'comparison-warm-1193-private.jpg',quality=94);(d/'evaluation-warm-1193-public.json').write_text(json.dumps({'regions':errs,'limits':'Same camera and geometry with night-only estimated lighting. 2026 reserve color not used in fitting; absolute exposure not calibrated. Translated eye actual output not a matched reference.'},indent=2));print(errs)
