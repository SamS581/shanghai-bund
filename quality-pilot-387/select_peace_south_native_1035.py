"""Retain only the sharper near-corner strip of southern wall candidate.
Farther strip is grazing/blurred and partly unsupported; never apply it."""
from pathlib import Path
from PIL import Image
import numpy as np,json
p=Path(__file__).resolve().parent/'peace-body-1022';r=json.load(open(p/'peace-south-body-1034-public.json'));src=Image.open(p/'peace-south-body-1034-rgba.png').convert('RGBA');W,H=src.size;limit=315
im=src.crop((0,0,limit,H));a=np.array(im);# fade last 12 pixels into existing physical material
a[:,-12:,3]=np.rint(a[:,-12:,3]*np.linspace(1,0,12)[None,:]).astype('u1')
Image.fromarray(a).save(p/'peace-south-body-1035-rgba.png');bg=Image.new('RGB',(limit,H),(44,54,65));bg.paste(Image.fromarray(a),(0,0),Image.fromarray(a));bg.save(p/'peace-south-body-1035-proof-private.jpg',quality=94)
u0,u1=r['uBoundsM'];newu=u0+(u1-u0)*(limit-1)/(W-1);r['uBoundsM']=[u0,newu];r['imageSize']=[limit,H];r['retainedAlphaPixels']=int((a[...,3]>0).sum());r['retainedAlphaCoverage']=float((a[...,3]>0).mean());r['selection']='Only near-corner strip retained; far 685px rejected visually for grazing-angle distortion and discontinuous geometry. Actual render pending.';r.pop('supportedTexels',None);r.pop('sourceContributions',None);r.pop('smallEnclosedPrimaryPhotoFillTexels',None);r.pop('coverage',None)
(p/'peace-south-body-1035-public.json').write_text(json.dumps(r,indent=2));print(r)
