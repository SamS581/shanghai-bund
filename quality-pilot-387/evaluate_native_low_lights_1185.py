"""Compare matched heldout source in fixed patch and broad low-bank model
regions. Independent source appearance and same earlier jointvis geometry."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-native-low-lights-1185-actual';a=p/'north-native-low-lights-1183/atlas-1184';old=p/'north-arch-1058-actual';src=p/'north-context-1016';rows=[];Q=json.load(open(a/'holdout-roi-1185-public.json'))['rows'];done=[q for q in Q if (d/(q['case']+'-lowlight-oidn.png')).exists()];proof=Image.new('RGB',(1800,440*max(1,len(done))),'#222');draw=ImageDraw.Draw(proof)
for j,q in enumerate(done):
 k=q['case'];ref=Image.open(src/(k+'-private.png')).convert('RGB');b=Image.open(old/(k+'-jointvis-oidn.png')).convert('RGB');v=Image.open(d/(k+'-lowlight-oidn.png')).convert('RGB');assert ref.size==b.size==v.size
 for i,(im,label) in enumerate(((ref,'Independent native source'),(b,'Earlier selected joint visibility'),(v,'Corroborated low bank lights'))):proof.paste(im.resize((600,420)),(600*i,440*j));draw.text((600*i+4,440*j+422),k+' | '+label,fill='white')
 ref=np.asarray(ref,'f4')/255.;b=np.asarray(b,'f4')/255.;v=np.asarray(v,'f4')/255.;M=np.asarray(Image.open(a/(k+'-patch-roi-private.png')))>0;L=np.asarray(Image.open(a/(k+'-low-roi-private.png')))>0;eb=np.abs(b-ref).mean(-1);ev=np.abs(v-ref).mean(-1)
 row={'case':k,'patchPixels':int(M.sum()),'lowBankPixels':int(L.sum()),'priorPatchMAE':float(eb[M].mean()),'candidatePatchMAE':float(ev[M].mean()),'patchRelativeImprovement':float(1-ev[M].mean()/max(1e-6,eb[M].mean())),'priorLowMAE':float(eb[L].mean()),'candidateLowMAE':float(ev[L].mean()),'priorWholeMAE':float(eb.mean()),'candidateWholeMAE':float(ev.mean())};rows.append(row)
proof.save(d/'comparison-1185-private.jpg',quality=94);(d/'evaluation-1185-public.json').write_text(json.dumps({'rows':rows,'limits':'Whole-photo independent native dusk reserve, fixed model-visible patch ROI and broad low-bank ROI. Earlier jointvis baseline used identical model geometry and source camera. Bright source cells only, no night match asserted.'},indent=2));print(rows)
