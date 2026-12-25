"""Infer physically shaded daytime material detail and nighttime window-light
patterns from corrected native dusk facade atlases and actual public daytime
palette. No holdout colors, no claim of exact day/night textures: daytime
appearance anchors are low-res (two stations), night illumination is inferred
from observed dusk bright-region positions only."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter,distance_transform_edt
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'joint-bank-1091/facade-atlas-1105';out=p/'joint-bank-1091/mode-transfer-1111';out.mkdir(exist_ok=True);r=json.load(open(d/'report-1105-private.json'));day=json.load(open(p/'active-day-1104/joint-day-1108/report-1108-public.json'));P={q['objectId']:q for q in day['palette'] if q['views']>=2 and q['sampleCount']>=60};med=np.median([q['medianDayRGB'] for q in P.values()],0);rows=[];thumbs=[]
for q in r['faces']:
 a=np.asarray(Image.open(d/q['texture']).convert('RGBA'),'f4')/255.;rgb=a[...,:3];alpha=a[...,3];obs=alpha>.72;valid=alpha>.03
 if obs.sum()<500:continue
 i=q['objectId'];anch=P.get(i);# Dusk colors observed on modeled faces. Use neutral public day palette
 # rather than pretend dusk projected colors are true daylight albedo.
 target=np.array(anch['medianDayRGB']) if anch else med.copy();sourceMedian=np.median(rgb[obs],0);ifanch=anch is not None
 if not ifanch:
  chrom=sourceMedian/(sourceMedian.mean()+1e-4);target=np.clip(target*(.87+.13*chrom),.22,.68)
 # Local texture detail in logarithmic luminance, robust normalized blur
 # avoids smearing rejected sky/near source regions into physical material.
 gray=rgb@np.array([.2126,.7152,.0722]);log=np.log(gray+.055);sigma=max(2.,min(10.,q['shape'][0]/q['sizeM'][1]*1.7));den=gaussian_filter(valid.astype('f4'),sigma);base=gaussian_filter(log*valid,sigma)/np.maximum(den,.0001);detail=log-base
 # Dusk bright windows are not daylit white paint. In the day transfer use
 # darkened window contrast and retain non-emissive structural high frequency.
 bright=(gray>.64)&(detail>.07)&obs;daydetail=np.clip(detail,-.39,.26);daydetail=np.where(bright,-.11-.12*np.clip(detail,0,.45),daydetail);fac=np.exp(daydetail*.88);color=np.clip(target[None,None,:]*fac[...,None],.10,.88)
 # Color map intended as sRGB diffuse. Actual source day appearance is not
 # material albedo, approximate under existing physical overcast environment.
 # Source-visible measured texture alpha vs bounded inferred internal material.
 alphaDay=np.where(obs,.87*alpha,np.where(valid,.6*alpha,0));albedo=np.concatenate([color,alphaDay[...,None]],-1);Image.fromarray(np.uint8(np.clip(albedo*255,0,255))).save(out/(f'{i:03d}-face-{q["face"]}-daybedo-private.png'))
 # Night occupancy inferred from the actual dusk bright high-frequency
 # pattern. Remove low-confidence/inferred fills and large uniform glow.
 light=np.clip((gray-.53)/.31,0,1)*np.clip((detail-.025)/.20,0,1)*obs;light=np.minimum(light,np.where(den>.25,1.,0.));# use source chromaticity, actual exposure unknown
 nightColor=np.clip(rgb/(np.maximum(rgb.max(-1,keepdims=True),.25))*.85+.10,0,1);em=np.concatenate([nightColor,light[...,None]],-1);Image.fromarray(np.uint8(em*255)).save(out/(f'{i:03d}-face-{q["face"]}-night-emission-private.png'))
 rec={'object':q['object'],'objectId':i,'face':q['face'],'vertexIndices':q['vertexIndices'],'cornersWorld':q['cornersWorld'],'dayAlbedo':f'{i:03d}-face-{q["face"]}-daybedo-private.png','nightEmission':f'{i:03d}-face-{q["face"]}-night-emission-private.png','dayPaletteFromPublicObject':ifanch,'observedDuskStructuralTexels':int(obs.sum()),'dayMedianTargetRGB':target.tolist(),'nightInferredBrightTexels':int((light>.25).sum())};rows.append(rec)
 if len(thumbs)<24 and q['sizeM'][0]>10:thumbs.append((i,q['face'],np.uint8(rgb*255),np.uint8(color*255),np.uint8(nightColor*light[...,None]*255),ifanch))
summary={'faces':rows,'facesCount':len(rows),'objects':len(set(q['objectId'] for q in rows)),'directDayPaletteFaces':sum(q['dayPaletteFromPublicObject'] for q in rows),'structuralTexels':sum(q['observedDuskStructuralTexels'] for q in rows),'inferredNightBrightTexels':sum(q['nightInferredBrightTexels'] for q in rows),'limits':'Approximate mode transfer: actual corrected dusk source appearance detail, day palette from public training photo colors (or global inferred palette), physical diffuse map, night emitted pattern inferred from bright dusk source pixels. No measured all-time window occupancy, no exact albedo, no holdout training. Actual day/eye-night comparison required.'};(out/'report-1111-private.json').write_text(json.dumps(summary,indent=2));(out/'report-1111-public.json').write_text(json.dumps({k:v for k,v in summary.items() if k!='faces'},indent=2));print({k:v for k,v in summary.items() if k!='faces'},flush=True)
if thumbs:
 proof=Image.new('RGB',(3*240,len(thumbs)*245),'#222');D=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
 for i,(obj,fi,a,b,c,anch) in enumerate(thumbs):
  for j,A in enumerate((a,b,c)):
   im=Image.fromarray(A);im.thumbnail((235,220));proof.paste(im,(240*j,245*i));D.text((240*j+3,245*i+222),f'{obj}:{fi} '+['dusk source','day diffuse '+('anchored' if anch else 'inferred'),'inferred night light'][j],font=font,fill='white')
 proof.save(out/'proof-1111-private.jpg',quality=92)
