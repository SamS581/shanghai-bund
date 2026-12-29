"""Evaluate fixed tower-front projected regions from wholly withheld source
photographs. No fitting to holdouts; compare prior selected actual frame and
new actual frame at identical camera pose. Check all building and sky pixels.
"""
import json,zipfile,io,numpy as np,cv2,os
from PIL import Image,ImageDraw
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-holdout-cameras-private.json'))};D=[q for q in json.load(open(R/'original-corridor-sixth-tower-face-prep-private.json'))if q['selected']];single=os.environ.get('BUND_RECTANGULAR_ONLY')=='1';variant='forward-tower-rectangular' if single else 'forward-tower-faces';D=[q for q in D if not single or q['name']=='rectangular_front'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rows=[151,164];out=[];sheet=Image.new('RGB',(1536,580),'#222');draw=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 q=C[row];p=P[row];assert q['part']==p['role']=='holdout';M=np.asarray(q['cameraFrame']);O=B@np.asarray(q['cameraLocalM']);W,H=880,560;gx,gy=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*1100/W,(np.arange(H,dtype=np.float32)+.5)*700/H);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 building=np.isin(label,(2,6))&(gy<440);sky=(label==10)&(gy<440);src=Image.open(R/f'original-corridor-sixth-forward-{row}-holdout-source-private.jpg').convert('RGB').resize((W,H),Image.Resampling.LANCZOS);prior=Image.open(R/f'original-corridor-sixth-forward-{row}-forward-sky-cleanup-actual-private.png').convert('RGB');new=Image.open(R/f'original-corridor-sixth-forward-{row}-{variant}-actual-private.png').convert('RGB');A,B0,C0=[np.array(im,np.float32)/255 for im in [src,prior,new]];err0=np.mean(abs(A-B0),axis=-1);err1=np.mean(abs(A-C0),axis=-1)
 m=dict(row=row,towers={});union=np.zeros((H,W),bool)
 def stat(region):
  if region.sum()<5:return dict(pixels=int(region.sum()))
  a=float(err0[region].mean());b=float(err1[region].mean());return dict(pixels=int(region.sum()),priorMAE=a,newMAE=b,reductionPct=(a-b)/max(a,1e-8)*100)
 for d in D:
  v=(np.asarray(d['vertices'])-O)@B@M.T;px=(np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2:])*np.array([W/1100,H/700]);assert min(v[:,2])>75;mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(px).astype(np.int32)],1);fixed=mask.astype(bool);union|=fixed;m['towers'][d['name']]=dict(projectedBuilding=stat(fixed&building),projectedSky=stat(fixed&sky))
 m['projectedBuilding']=stat(union&building);m['allBuilding']=stat(building);m['upperSky']=stat(sky);out.append(m)
 ys,xs=np.where(union);x0=max(0,int(xs.min())-45);x1=min(W,int(xs.max())+45);y0=max(0,int(ys.min())-45);y1=min(H,int(ys.max())+45)
 for k,(n,im) in enumerate(zip(['withheld source','prior actual','fixed front actual'],[src,prior,new])):
  x=k*512;y=j*290;draw.text((x+4,y+3),f'{row} {n}',fill='white');im=im.crop((x0,y0,x1,y1));im.thumbnail((512,267));sheet.paste(im,(x,y+20))
 print(m,flush=True)
sheet.save(R/f'original-corridor-sixth-{variant}-ab-comparison-private.jpg',quality=92);(R/f'original-corridor-sixth-{variant}-ab-metrics-private.json').write_text(json.dumps(out,indent=2))
