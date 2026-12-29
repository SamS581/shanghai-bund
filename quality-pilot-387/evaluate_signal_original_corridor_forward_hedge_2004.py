"""One fixed withheld view evaluation of foliage proxy detail; all prior
scene geometry same, foliage only added on source-supported envelope."""
import numpy as np,json,zipfile,io
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-holdout-cameras-private.json'))};row=151;q=C[row];p=P[row];assert q['part']==p['role']=='holdout';M=np.asarray(q['cameraFrame']);W,H=880,560;gx,gy=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*1100/W,(np.arange(H,dtype=np.float32)+.5)*700/H);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
roi=(gx<610)&(gy<440);groups={'sky':(label==10)&roi,'vegetation':(label==8)&roi,'upperStatic':np.isin(label,[2,6,8,10])&roi,'lowerBorderStatic':np.isin(label,[0,1,2,6,8])&(gx<500)&(gy>320)}
src=Image.open(R/f'original-corridor-sixth-forward-{row}-holdout-source-private.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS);prior=Image.open(R/f'original-corridor-sixth-forward-{row}-forward-sky-leaves-actual-private.png').convert('RGB');new=Image.open(R/f'original-corridor-sixth-forward-{row}-forward-sky-hedge-actual-private.png').convert('RGB');a,b,c=[np.array(im,np.float32)/255 for im in [src,prior,new]];err0=np.mean(abs(a-b),axis=-1);err1=np.mean(abs(a-c),axis=-1);report=dict(row=row)
for name,region in groups.items():
 p=float(err0[region].mean());v=float(err1[region].mean());report[name]=dict(pixels=int(region.sum()),priorMAE=p,hedgeMAE=v,reductionPct=(p-v)/p*100)
print(report,flush=True)
sheet=Image.new('RGB',(1320,305),'#222');draw=ImageDraw.Draw(sheet)
for i,(name,im) in enumerate(zip(['withheld source','prior explicit leaf canopy','continuous hedge and seat edge'],[src,prior,new])):
 draw.text((i*440+5,3),name,fill='white');sheet.paste(im.resize((440,280)),(i*440,20))
sheet.save(R/'original-corridor-sixth-forward-hedge-ab-comparison-private.jpg',quality=92);(R/'original-corridor-sixth-forward-hedge-ab-metrics-private.json').write_text(json.dumps(report,indent=2))
