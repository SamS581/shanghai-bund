"""Independent whole-photo comparison of physically rebuilt white frontage.
Reference-only visible masks are fixed before seeing candidate browser images."""
import numpy as np,json,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/white-facade-holdouts-716');labels={'white-10.3':[(183,193),(352,189),(353,265),(184,267)],'white-29.97':[(178,190),(353,190),(352,280),(178,280)],'white-49.75':[(176,185),(343,196),(344,267),(177,263)]}
for k,poly in labels.items():
 a=np.zeros((512,512),'u1');cv2.fillPoly(a,[np.array(poly,'i4')],255);a=cv2.erode(a,np.ones((3,3),'u1'));Image.fromarray(a).save(p/(k+'-visible-mask.png'))
a=np.zeros((512,512),'u1');cv2.fillPoly(a,[np.array([(243,296),(285,296),(285,355),(243,355)],'i4')],255);Image.fromarray(a).save(p/'white-29.97-lobby-mask.png')
rows=[];K=[k for k in labels if all((p/v/(k+'-oidn.png')).exists() for v in ['baseline','candidate'])];assert K
W=512;H=542;out=Image.new('RGB',(W*3,H*len(K)),'#222');d=ImageDraw.Draw(out);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
for i,k in enumerate(K):
 refs=[p/(k+'-ref.png'),p/'baseline'/(k+'-oidn.png'),p/'candidate'/(k+'-oidn.png')];im=[np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255 for f in refs];mask={'full':np.ones((512,512),bool),'visibleFacade':np.asarray(Image.open(p/(k+'-visible-mask.png')))>0,'fixedProjected':np.asarray(Image.open(p/(k+'-roi.png')))>0}
 if k=='white-29.97':mask['lobby']=np.asarray(Image.open(p/(k+'-lobby-mask.png')))>0
 row={'case':k,'actual':True,'metrics':{}}
 for label,a in mask.items():
  x,y=[float(np.mean(abs(v[a]-im[0][a]))) for v in im[1:]];row['metrics'][label]={'pixels':int(a.sum()),'beforeMAE':x,'afterMAE':y,'relativeImprovementPercent':100*(x-y)/x}
 rows.append(row)
 for j,(f,label) in enumerate(zip(refs,['Independent reference','Prior physical scene','New physical front'])):
  x=j*W;y=i*H;out.paste(Image.open(f).convert('RGB'),(x,y+27));d.text((x+8,y+4),f'{k} | {label}',font=font,fill='white')
(p/'evaluation-721-public.json').write_text(json.dumps(rows,indent=2));out.save(p/'actual-comparison-721-private.jpg',quality=92);print(json.dumps(rows,indent=2))
