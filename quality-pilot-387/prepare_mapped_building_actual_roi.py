"""Fixed candidate projected building silhouette mask before actual comparison."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_dilation
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((P/'mapped-roof-source-facades-private.json').open());F=json.load((P/'mapped-building-local-foundation-private.json').open())
r=np.array(D['ring']);n=len(r);base=F['report']['groundProxyZRangeM'][0]-.15
V=np.concatenate([np.c_[r,np.full(n,base)],np.c_[r,np.full(n,D['roofZ'])]])
faces=[list(range(n,2*n))]+[[i,(i+1)%n,n+(i+1)%n,n+i] for i in range(n)]
out=[]
for q in json.load((R/'original-corridor-middle-pudong-holdout-cameras-private.json').open()):
 if q['row'] not in (72,85):continue
 O=B@np.asarray(q['cameraLocalM']);A=np.array(q['cameraFrame']);z=(V-O)@B@A.T;assert (z[:,2]>0).all();p=(np.array(q['principal'])+q['focalPx']*z[:,:2]/z[:,2:])*.8
 mask=Image.new('L',(880,560));draw=ImageDraw.Draw(mask)
 for f in faces:draw.polygon([tuple(t) for t in p[f]],fill=255)
 core=np.asarray(mask)>0;m=binary_dilation(core,iterations=1)
 Image.fromarray(np.uint8(m*255)).save(P/f'mapped-building-q{q["row"]}-affected-mask-private.png')
 y,x=np.where(m);out.append(dict(row=q['row'],corePixels=int(core.sum()),maskPixels=int(m.sum()),bbox=[int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]))
(P/'mapped-building-actual-mask-report.json').write_text(json.dumps(out,indent=2));print(out)
