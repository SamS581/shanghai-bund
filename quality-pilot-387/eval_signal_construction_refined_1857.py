"""Independent local reserve evaluation, fixed source-projected structural regions.
The fixed proxy can include existing foreground occluders. It is not segmentation."""
import numpy as np,json
from PIL import Image,ImageDraw,ImageFilter
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-construction-source-1853';O=J/'signal-adjacent-construction-refined-1857';fold=J/'signal-adjacent-construction-fit-1854';fit=json.load(open(fold/'construction-cloth-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'construction-cameras-public.json'))['views']}
def proj(i,p):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=np.array(p)-C;return np.array([(q['W']-1)/2+q['F']*(d@r)/(d@f),(q['H']-1)/2-q['F']*(d@u)/(d@f)])
crop=(275,155,770,755);sz=(crop[2]-crop[0],crop[3]-crop[1]);rows=[];proof=Image.new('RGB',(sz[0]*3,sz[1]*3))
for j,i in enumerate([62,69,70]):
 src=Image.open(A/f'{i}-source-private.png').convert('RGB').crop(crop);base=Image.open(O/f'{i}-baseline.png').convert('RGB');cand=Image.open(O/f'{i}-candidate.png').convert('RGB')
 assert base.size==cand.size==src.size,(base.size,cand.size,src.size)
 a,b=P['clothFrontLeft'],P['clothFrontRight'];aa=a.copy();bb=b.copy();aa[1]=bb[1]=-5.58
 c,d=P['upperRoofLeft'],P['upperRoofRight'];cc=c.copy();dd=d.copy();cc[1]=dd[1]=27.6
 ms=[]
 for polygon in [[a,b,bb,aa],[c,d,dd,cc]]:
  m=Image.new('L',sz);ImageDraw.Draw(m).polygon([tuple(proj(i,p)-crop[:2])for p in polygon],fill=255);ms.append(np.asarray(m)>0)
 ref=np.asarray(src,dtype=float)/255
 masks={'whole':np.ones((sz[1],sz[0]),bool),'clothProxy':ms[0],'upperTierProxy':ms[1],'structureProxy':ms[0]|ms[1]}
 vals={}
 for lab,im in [('baseline',base),('candidate',cand)]:
  err=np.abs(np.asarray(im,dtype=float)/255-ref).mean(2);vals[lab]={k:float(err[m].mean())for k,m in masks.items()}
 rows.append({'row':i,'fixedProxyPixels':{k:int(m.sum())for k,m in masks.items()},'variants':vals})
 for k,im in enumerate([src,base,cand]):proof.paste(im,(k*sz[0],j*sz[1]))
(O/'geometry-evaluation-public.json').write_text(json.dumps({'limits':'Three local independent photos using same physical camera and fixed manually fitted structural region including possible foreground occluders. No claim of survey or lifelike accuracy.','rows':rows},indent=2));proof.thumbnail((1200,1600));proof.save('/tmp/cp912-construction-refined-comparison.jpg',quality=88);print(json.dumps(rows,indent=2))
