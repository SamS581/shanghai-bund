from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-stone-parapet-1767';C=J/'signal-south-parapet-views-1769';W=J/'signal-south-roadside-wide-1762';O=J/'signal-south-parapet-physical-1774';d=json.load(open(O/'parapet-physical-public.json'));crop=d['cropXYXY'];join=json.load(open(D/'parapet-join-private.json'))
cams={q['row']:q for q in json.load(open(C/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(W/'foliage-camera-public.json'))['views'] if q['row']in [69,70]})
T=np.array([q['wallTopXYZ']for q in join]);B=T.copy();B[:,1]=[q['wallBaseY']for q in join];E=np.asarray([[q['oldJoinXZ'][0],q['oldDeckY'],q['oldJoinXZ'][1]]for q in join])
def project(i,P):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(P)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
out={'limits':'Predeclared geometry-projected wall and additional deck regions, neutral gray source mask excludes most moving people/colored vehicles but not perfect. Independent source views 70 and 72; no reserve colors used in construction. Whole crop included.','rows':[]}
im=Image.new('RGB',(2040,450));dr=ImageDraw.Draw(im)
for k,i in enumerate(d['localReserves']):
 file=(W/f'source{i}-foliage-private.jpg')if i==70 else(C/f'source{i}-parapet-private.jpg')
 refim=Image.open(file).convert('RGB').crop(tuple(crop));ref=np.asarray(refim,float)/255;neutral=(ref.max(2)-ref.min(2)<.18)&(ref.mean(2)>.18)&(ref.mean(2)<.91)
 masks={}
 for label,p in [('wall',np.vstack([T,B[::-1]])),('deck',np.vstack([B,E[::-1]]))]:
  q=project(i,p)-np.array(crop[:2]);m=Image.new('L',refim.size);ImageDraw.Draw(m).polygon([tuple(x)for x in q],fill=1);masks[label]=np.asarray(m)>0;masks[label]&=neutral
 masks['combined']=masks['wall']|masks['deck'];row={'reserve':i,'maskPixels':{q:int(m.sum())for q,m in masks.items()},'variants':{}}
 for j,(label,img) in enumerate([('real holdout',refim),('prior narrow deck',Image.open(O/f'{i}-baseline.png').convert('RGB')),('photo atlas trial',Image.open(O/f'{i}-atlas-trial.png').convert('RGB')),('physical stone deck',Image.open(O/f'{i}-candidate.png').convert('RGB'))]):
  im.paste(img.resize((510,198),Image.Resampling.LANCZOS),(j*510,k*225+22));dr.text((j*510+5,k*225+4),f'{i} {label}',fill='white')
  if j:
   q=np.asarray(img,float)/255;raw=np.abs(q-ref);broad=np.abs(gaussian_filter(q,(2,2,0))-gaussian_filter(ref,(2,2,0)));row['variants'][label]={'wholeCropMAE':float(raw.mean())}
   for n,m in masks.items():row['variants'][label][n+'RawMAE']=float(raw[m].mean())if m.any()else None;row['variants'][label][n+'BroadMAE']=float(broad[m].mean())if m.any()else None
 out['rows'].append(row)
(O/'parapet-evaluation-public.json').write_text(json.dumps(out,indent=2));im.save(O/'parapet-comparison-private.jpg',quality=94);print(json.dumps(out,indent=2))
