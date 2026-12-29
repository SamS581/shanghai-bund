"""Fixed whole-photo held-out skyline metrics; masks determined by source
semantics and pre-existing measured candidate triangle projection, not the
appearance of the resulting render. Report per-view and all building pixels."""
import json,zipfile,io,numpy as np,cv2,sys
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.ndimage import maximum_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-pudong-holdout-cameras-private.json'))};D=json.load(open(R/'original-corridor-sixth-pudong-skyline-anchor-prep-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);V=np.array(D['vertices']);F=np.array(D['faces']);out=[];rows=[int(x)for x in sys.argv[1:]] or [158]
sheet=Image.new('RGB',(2200,370*len(rows)),'#222');draw=ImageDraw.Draw(sheet)
for j,row in enumerate(rows):
 q=C[row];p=P[row];assert q['part']==p['role']=='holdout';M=np.asarray(q['cameraFrame']);O=B@np.asarray(q['cameraLocalM']);W,H=q['resolution'];gx,gy=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@M;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));L=np.asarray(Image.open(io.BytesIO(Z.read(f"holdout/{p['id']}-labels.png"))));h,w=L.shape;label=L[np.clip((.5-el/np.pi)*h,0,h-1).astype(int),(((theta/(2*np.pi)+.5)%1)*w).astype(int)]
 build=((label==2)|(label==6))&(gy<405)
 v=(V-O)@B@M.T;px=np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2:];mask=np.zeros((H,W),np.uint8)
 for tri in F:
  if min(v[tri,2])>200:cv2.fillConvexPoly(mask,np.rint(px[tri]).astype(np.int32),1)
 fixed=(mask>0)&build;assert fixed.sum()>700
 src=Image.open(R/f'original-corridor-sixth-pudong-{row}-holdout-source-private.jpg').convert('RGB');prior=Image.open(R/f'original-corridor-sixth-pudong-{row}-prior-actual-private.png').convert('RGB');anchor=Image.open(R/f'original-corridor-sixth-pudong-{row}-anchor-actual-private.png').convert('RGB');new=Image.open(R/f'original-corridor-sixth-pudong-{row}-anchor-depthgate-actual-private.png').convert('RGB');a,b,c,d=[np.array(im,np.float32)/255 for im in [src,prior,anchor,new]];err0=np.mean(abs(a-b),axis=-1);errA=np.mean(abs(a-c),axis=-1);err1=np.mean(abs(a-d),axis=-1)
 m=dict(row=row,projectedBuildingPixels=int(fixed.sum()),allBuildingPixels=int(build.sum()))
 for name,region in [('projected',fixed),('allBuilding',build),('upperSky',(label==10)&(gy<405))]:
  v0=float(err0[region].mean());va=float(errA[region].mean());v1=float(err1[region].mean());m[name]=dict(priorMAE=v0,anchorMAE=va,depthgateMAE=v1,anchorReductionPct=(v0-va)/v0*100,depthgateReductionPct=(v0-v1)/v0*100,incrementalGateReductionPct=(va-v1)/va*100)
 out.append(m)
 for k,(n,im) in enumerate(zip(['withheld source','prior actual','anchor actual','anchor depthgate actual'],[src,prior,anchor,new])):
  xx=k*550;yy=j*370;draw.text((xx+5,yy+5),f'{row} {n}',fill='white');sheet.paste(im.resize((550,350)),(xx,yy+20))
 print(m,flush=True)
sheet.save(R/'original-corridor-sixth-pudong-depthgate-ab-comparison-private.jpg',quality=92);(R/'original-corridor-sixth-pudong-depthgate-ab-metrics-private.json').write_text(json.dumps(out,indent=2))
