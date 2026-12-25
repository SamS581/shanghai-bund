"""Estimate visible nighttime office-window appearance from two licensed
modern night training photos. Regions manually predeclared in normalized
960px source coordinates, away from historic architecture and signs.
Visible bright area is not true occupancy count; use only as an aggregate
appearance prior for otherwise unobserved generic building materials."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
p=Path('quality-pilot-387');d=p/'west-night-window-prior-946';d.mkdir(exist_ok=True)
Q=[
 ('modern-2024',p/'night-west-783/lloyd-tudor-2024.jpg',[(153,251,226,371),(857,295,903,417),(3,314,44,412),(86,347,139,400),(641,348,703,386),(229,378,269,419)]),
 ('modern-2025',p/'commons-walk-572/night-bund-2025.jpg',[(273,281,326,353),(354,284,397,344),(477,278,511,315),(628,278,674,354),(834,370,872,418),(880,370,916,416)])]
rows=[];imout=Image.new('RGB',(960,1320),'#181818');D=ImageDraw.Draw(imout)
for i,(key,path,rects) in enumerate(Q):
 im=Image.open(path).convert('RGB');w,h=im.size;W=960;H=round(h*W/w);view=im.resize((W,H),Image.Resampling.LANCZOS)
 a=np.asarray(im,dtype='f4')/255.;sc=w/960.;dr=ImageDraw.Draw(view)
 for j,(x0,y0,x1,y1) in enumerate(rects):
  x0n,y0n,x1n,y1n=[round(t*sc) for t in (x0,y0,x1,y1)];patch=a[y0n:y1n,x0n:x1n];lum=patch@np.array([.2126,.7152,.0722]);med=float(np.median(lum));gate=(lum>max(.16,med+.09));bright=patch[gate];allrgb=np.median(bright,axis=0) if len(bright) else np.zeros(3)
  # Exclude signs with saturated colors and near-white overexposure from
  # the window color prior, but keep their possibility in area diagnostic.
  v=(bright.max(1)-bright.min(1)<.55)&(bright.max(1)<.98) if len(bright) else np.zeros(0,bool);rgb=np.median(bright[v],axis=0) if v.sum()>10 else allrgb
  rows.append({'source':key,'roi':j,'rect960':[x0,y0,x1,y1],'nativePixels':int(lum.size),'medianDisplayLuma':med,'brightAreaFraction':float(gate.mean()),'brightMedianDisplayRGB':rgb.tolist(),'brightMedianDisplayLuma':float(np.median(lum[gate])) if gate.any() else 0.,'brightLumaP90':float(np.percentile(lum[gate],90)) if gate.any() else 0.})
  dr.rectangle((x0,y0,x1,y1),outline='lime',width=1);dr.text((x0,y0-10),str(j),fill='white',stroke_width=1,stroke_fill='black')
 imout.paste(view,(0,i*660));D.text((10,i*660+H+3),key+' training windows, manual source rectangles',fill='white')
imout.save(d/'window-prior-proof-private.jpg',quality=94)
f=np.array([q['brightAreaFraction'] for q in rows]);colors=np.array([q['brightMedianDisplayRGB'] for q in rows]);pcts=np.percentile(f,[10,25,50,75,90]);m=np.median(colors,axis=0)
report={'sources':[{'file':str(x[1]),'role':'training appearance only'} for x in Q],'regions':rows,'brightAreaFractionQuantiles':pcts.tolist(),'medianBrightDisplayRGB':m.tolist(),'referenceWindowGeometryAreaFrac':.64*.60,'candidateMedianOccupiedWindowProbability':float(np.clip(pcts[2]/(.64*.6),.05,.4)),'limits':'Display-photo quantiles; not calibrated scene radiance, actual individual window state, or physical occupancy measurement. Source region means include distant reflections and facade lighting; procedural fallback only. Preserve observed existing radiance and landmarks.'}
(d/'window-prior-946-public.json').write_text(json.dumps(report,indent=2));print(report['brightAreaFractionQuantiles'],report['medianBrightDisplayRGB'],report['candidateMedianOccupiedWindowProbability'])
