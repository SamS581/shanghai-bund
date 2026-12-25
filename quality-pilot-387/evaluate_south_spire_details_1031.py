"""Actual detail/crown light outcome. Independent dusk reference fixed
previously; night is visual only because source is historical and distinct."""
import json,numpy as np
from PIL import Image
from pathlib import Path
p=Path(__file__).resolve().parent;d=p/'south-finance-988-actual';src=p/'south-finance-981';night=p/'south-finance-996-night-actual';ref=np.array(Image.open(src/'holdout-143-private.png').convert('RGB'),dtype='f4')/255.
r={}
for v in ['candidate','detail']:
 im=np.array(Image.open(d/('holdout-143-'+v+'-oidn.png')).convert('RGB'),dtype='f4')/255.;e=np.abs(im-ref);r[v]={'fixedTowerMAE':float(e[130:420,320:422].mean()),'wholeMAE':float(e.mean())}
a=np.array(Image.open(p/'south-finance-994-night-actual/south-longitudinal-night-oidn.png').convert('RGB'),dtype='f4')/255.;b=np.array(Image.open(night/'south-longitudinal-night-oidn.png').convert('RGB'),dtype='f4')/255.;delta=abs(a-b).mean(2)
rep={'duskRoofDetail':r,'duskDetailSelected':False,'nightLightingSameViewDeltaMAE':float(delta.mean()),'nightChangedFractionAbove5RGBLevels':float((delta>5/255).mean()),'nightDisposition':'optional night-only visual WIP; historic source corroborates white arches but not exact present LED state','limits':'Actual rendered detail worsens fixed dusk region. Night is unmatched qualitative comparison, no pixel-accuracy claim.'};(night/'detail-light-evaluation-1031-public.json').write_text(json.dumps(rep,indent=2));print(rep)
