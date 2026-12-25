"""Predeclare northern distant-city masks on two completely withheld
public daytime photographs, avoiding east landmark, people and lamp."""
from PIL import Image,ImageDraw
from pathlib import Path
import json,numpy as np,cv2
p=Path('private-day-holdout');d=Path('quality-pilot-387/north-day-holdout-473');d.mkdir(exist_ok=True);m=json.load(open(p/'manifest.json'));out=[]
spec={0:([(156,183),(196,171),(284,151),(304,155),(312,174),(415,174),(415,198),(157,197)],[(311,163,323,199),(411,143,429,204)]),3:([(0,183),(65,164),(175,151),(192,154),(200,174),(282,170),(282,199),(0,197)],[(120,155,132,200),(219,127,242,208)])}
for i,(poly,holes) in spec.items():
 q=m['views'][i];assert q['role']=='holdout';im=Image.open(p/'holdout/images'/q['name']).convert('RGB').resize((512,384));a=np.asarray(im,dtype='f4');val=a.mean(2);sky=np.percentile(val[146:163,:],80,axis=0);sky=cv2.GaussianBlur(sky[None,:],(51,1),0).ravel();mask=Image.new('L',(512,384));dr=ImageDraw.Draw(mask);dr.polygon(poly,fill=255)
 for h in holes:dr.rectangle(h,fill=0)
 b=(np.asarray(mask)>0)&(val<sky[None,:]-24)&(np.max(a,2)-np.min(a,2)<36);b=cv2.morphologyEx(b.astype('u1'),cv2.MORPH_OPEN,np.ones((2,2),'u1'))>0;im.save(d/f'day-held-{i:02d}-ref.png');Image.fromarray(b.astype('u1')*255).save(d/f'day-held-{i:02d}-mask.png');out.append({'index':i,'maskPixels':int(b.sum()),'role':'whole-photo holdout'})
(d/'manifest.json').write_text(json.dumps(out,indent=2));print(out)
