"""Actual same-camera integrated crowd-inclusive scene check. Day/night
must remain visually unchanged; no source appearance match claimed from
translated eye-height. The dusk material was independently validated."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');base=p/'integrated-day-1394-actual';d=p/'selected-dusk-1455-actual';rows=[];proof=Image.new('RGB',(1280,3*450),'#222');g=ImageDraw.Draw(proof)
for i,k in enumerate(('plaza-day-north','plaza-dusk-north','south-end-night')):
 a=Image.open(base/(k+'-oidn.png')).convert('RGB');b=Image.open(d/(k+'-oidn.png')).convert('RGB');A=np.asarray(a,'f4')/255;B=np.asarray(b,'f4')/255;assert A.shape==B.shape;diff=abs(A-B);m=k.split('-')[-1];r={'case':k,'actualTranslatedWalkingEye':True,'meanRGBChange':float(diff.mean()),'maxRGBChange':float(diff.max()),'pixelIdentical':bool(np.array_equal(A,B)),'fractionPixelsChangeAbove2pct':float(np.any(diff>.02,axis=2).mean())};rows.append(r)
 for j,(im,label) in enumerate([(a,'preceding integrated physical'),(b,'selected dusk ground integration')]):
  im.thumbnail((640,425));proof.paste(im,(j*640,i*450));g.text((j*640+5,i*450+428),k+' '+label,fill='white')
non=[q for q in rows if q['case']!='plaza-dusk-north'];qual=all(q['meanRGBChange']<.001 and q['fractionPixelsChangeAbove2pct']<.003 for q in non);rep={'rows':rows,'otherModeRegressionQualified':qual,'limits':'Actual same-camera translated continuous-world render check with anonymous optional static crowd. No matching reference photo at this eye height. Dusk source appearance separately verified; other modes must not regress.'};(d/'evaluation-1455-public.json').write_text(json.dumps(rep,indent=2));proof.save(d/'comparison-1455-private.jpg',quality=94);print(rep,flush=True)
