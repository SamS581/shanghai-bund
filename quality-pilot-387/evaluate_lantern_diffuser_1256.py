"""Fixed baseline actual geometry-bright mask, no held-out photo feedback for
source-derived material fit. Evaluate linear HDR optical display variants
and unmodified Standard display separately."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation
from display_optical_psf_1255 import read_pfm,apply_psf,to_display
p=Path('quality-pilot-387');d=p/'lantern-diffuser-1256-actual';src=p/'north-context-mapillary-1214/lot91-1227';prev=p/'lot91-1235-actual';rows=[];proof=Image.new('RGB',(1500,335*4),'#222');dr=ImageDraw.Draw(proof)
for j,k in enumerate(['holdout--160','holdout--83','holdout-121','walk-dusk']):
 a=read_pfm(prev/(k+'-lot91')/'denoised.pfm');b=read_pfm(d/(k+'-diffuser')/'denoised.pfm')
 core=(a.mean(2)>1.4)&(a[...,0]>a[...,2]*1.3);halo=binary_dilation(core,iterations=16)&~core;ref=src/(k+'-private.png');R=np.array(Image.open(ref).convert('RGB'),'f4')/255 if ref.exists() else None
 A,B=to_display(a),to_display(b);C,D=to_display(apply_psf(a,'dusk')),to_display(apply_psf(b,'dusk'));row={'case':k,'pixelsCore':int(core.sum()),'meanDisplayChange':float(abs(A-B).mean())}
 if R is not None:
  for n,M in [('core',core),('coreHalo',core|halo),('whole',np.ones_like(core))]:
   if not M.any():continue
   z=[float(abs(x[M]-R[M]).mean()) for x in [A,B,C,D]];row[n]={'baseMAE':z[0],'candidateMAE':z[1],'priorOpticalMAE':z[2],'candidateOpticalMAE':z[3],'baseVsCandidateImprovementPct':100*(1-z[1]/max(z[0],1e-8)),'opticalVsOpticalImprovementPct':100*(1-z[3]/max(z[2],1e-8))}
 for i,(x,label) in enumerate(zip([R,A,B,C,D],['source','prior','diffuser','prior+optical','diffuser+optical'])):
  if x is None:continue
  im=Image.fromarray(np.uint8(x*255+.5));im.thumbnail((300,300));proof.paste(im,(i*300,j*335));dr.text((i*300+4,j*335+305),k+' | '+label,fill='white')
 rows.append(row)
proof.save(d/'comparison-1256-private.jpg',quality=94);(d/'evaluation-1256-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed physical emitter test, same calibrated render cameras. Optical display effect not reconstruction; walk view unmatched.'},indent=2));print(rows)
