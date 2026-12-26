"""Calibrate mode-specific diffuse color candidate under actual configured
dusk lighting, independently checked physical swatches at three stations.
Source training radiance is not absolute reflectance; exposure/lighting
mismatch explicitly unresolved. No whole appearance reserve used.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/route-native-joints-1399');d=p/'dusk-swatch-1436';S=json.load(open(p/'dusk-palette-1435/dusk-palette-1435-public.json'));G={q['tile']:q for q in json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']['tiles']};responses=[];stats=[]
for z in (-170,52,240):
 a=d/('station-'+str(z));Q=json.load(open(a/'scene-1436-public.json'))['rows'];I=np.array([q['linearBaseColor'] for q in Q]);T=np.array([q['role']=='fit' for q in Q]);J=np.asarray(Image.open(a/'swatches-1436.png').convert('RGB'),'f4')/255;O=[]
 for q in Q:
  x,y=q['pixelCenterXY'];O.append(np.median(J[y-16:y+16,x-16:x+16].reshape(-1,3),axis=0))
 O=np.asarray(O);mon=bool(np.all(np.diff(O[T],axis=0)>=0));err=np.abs(np.asarray([[np.interp(x[i],I[T,i],O[T,i]) for i in range(3)] for x in I[~T]])-O[~T]);qualified=bool(mon and err.mean()<.025 and err.max()<.065);stats.append({'stationM':z,'independentColoredSwatchMAE':float(err.mean()),'maxColorError':float(err.max()),'qualified':qualified,'neutralResponseMinimumRGB':O[T][0].tolist(),'neutralResponseMaximumRGB':O[T][-1].tolist()});responses.append(O[T])
rows=[]
for q in S['tiles']:
 tile=q['tile'];z=float(np.mean(G[tile]['boundsXZ'][1::2]));O=np.array([[np.interp(z,[-170,52,240],[a[j,i] for a in responses]) for i in range(3)] for j in range(len(I[T]))]);res={'tile':tile,'sourceLocalPaletteQualified':q['qualifiedLocalPalette']}
 for k in ['Light','Dark']:
  c=np.asarray(q['fitMedian'+k+'SRGB'] if q['qualifiedLocalPalette'] else S['globalFitMedian'+k+'SRGB']);v=np.array([np.interp(c[i],O[:,i],I[T,i]) for i in range(3)]);clipped=int(((c<O[0])|(c>O[-1])).sum());res[k.lower()]={'sourceTrainingMedianSRGB':c.tolist(),'candidateLinearAlbedo':v.tolist(),'outsideSwatchRangeRGBChannels':clipped}
 rows.append(res)
rep={'allThreeIndependentSwatchFitsQualified':all(q['qualified'] for q in stats),'qualifiedSourceLocalPalettes':S['qualifiedLocalPalettes'],'stations':stats,'tiles':rows,'limits':'Actual isolated configured dusk world+sun response, native training source radiance, interpolated between stations. No local occlusion/indirect field, not a measured absolute material BRDF. Mode-specific candidate, actual physical route appearance comparison required.'};(d/'candidate-dusk-palette-1436-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
