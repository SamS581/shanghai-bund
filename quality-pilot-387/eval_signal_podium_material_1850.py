"""Same fixed whole reserve crops, projected structural region and source-neutral proxy.
No tuning on reserve image error. Trees/occlusion remain and whole scene is not independently surveyed."""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw,ImageFilter
from scipy.ndimage import gaussian_filter,binary_erosion
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-podium-support-1841';O=J/'signal-guangming-podium-material-render-1850';K=np.array(json.load(open(A/'podium-current-overlay-public.json'))['capXZ']);W=np.array(json.load(open(J/'signal-guangming-podium-fit-1844/podium-support-fit-public.json'))['candidateSupportXZ']);cams={q['row']:q for q in json.load(open(A/'podium-support-cameras-public.json'))['views']};crop=(320,245,790,710);ww,hh=469,465
def project(i,p):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=np.array(p)-C;z=d@f
 return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1)-np.array(crop[:2])
def region(i,shape,y0,y1):
 mask=Image.new('L',(ww,hh));d=ImageDraw.Draw(mask)
 for j in [1,2,3]:
  a,b=shape[j],shape[(j+1)%6];p=np.array([[a[0],y0,a[1]],[b[0],y0,b[1]],[b[0],y1,b[1]],[a[0],y1,a[1]]]);xy=project(i,p);d.polygon([tuple(q)for q in xy],fill=1)
 return np.asarray(mask)>0
mont=Image.new('RGB',(ww*3,(hh+24)*3),'#222');draw=ImageDraw.Draw(mont);out=[]
for idx,i in enumerate([62,69,70]):
 ref=Image.open(A/f'{i}-source-private.png').crop((crop[0],crop[1],crop[0]+ww,crop[1]+hh)).convert('RGB');a=np.asarray(ref,float)/255
 g=(a[:,:,1]>a[:,:,0]+.012)&(a[:,:,1]>a[:,:,2]+.023)&(a.mean(2)<.60)
 # No source pose adjustment or ROI tuning from candidate.
 structure=region(i,W,-4.2,23.3)|region(i,K,22.9,25.1);neutral=binary_erosion(structure&~g&(a.mean(2)>.09),iterations=2);cornice=region(i,K,22.9,25.1)&~g
 row={'row':i,'structureProxyPixels':int(neutral.sum()),'corniceProxyPixels':int(cornice.sum()),'variants':{}}
 for j,lab in enumerate(['reference','baseline','candidate']):
  if lab=='reference':pic=ref
  elif (O/f'{i}-{lab}.png').exists():pic=Image.open(O/f'{i}-{lab}.png').convert('RGB')
  else:continue
  mont.paste(pic,(j*ww,idx*(hh+24)+24));draw.text((j*ww+4,idx*(hh+24)+4),f'{i} {lab}',fill='white')
  if j:
   x=np.asarray(pic,float)/255;e=np.abs(x-a);broad=np.abs(gaussian_filter(x,(2,2,0))-gaussian_filter(a,(2,2,0)))
   row['variants'][lab]={'wholeMAE':float(e.mean()),'fixedStructureMAE':float(e[neutral].mean()),'fixedStructureBroadMAE':float(broad[neutral].mean()),'corniceBroadMAE':float(broad[cornice].mean())}
 out.append(row)
(O/'podium-evaluation-public.json').write_text(json.dumps({'limits':'Three local reserve photos, fixed common crop and projected structural region with source neutral proxy; some occlusion/static context remains. No measured survey or proof of realism.', 'rows':out},indent=2));mont.save(O/'podium-holdout-comparison-private.jpg',quality=93)
for o in out:print(o)
