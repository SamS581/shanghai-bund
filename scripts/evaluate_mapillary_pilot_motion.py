"""Compare frame-to-frame color stability under known plane reprojection.
This is a consistency stress test (not photographic ground truth)."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('motion',type=Path);p.add_argument('ground',type=Path);p.add_argument('report',type=Path);p.add_argument('--figure',type=Path);a=p.parse_args()
seq=json.load(open(a.motion/'positions.json'))['samples'];g=json.load(open(a.ground));pa,pb,pc=g['planeYXZ'];rows=[]
def basis(s):
 d=np.array(s['dir'],np.float32);d/=np.linalg.norm(d);r=np.cross(d,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,d);f=s['height']/2/np.tan(np.deg2rad(s['fov']/2));return d,r,u,f
for i,(s,t) in enumerate(zip(seq,seq[1:])):
 d,r,u,f=basis(s);C=np.array(s['C']);D=np.array(t['C']);w,h=s['width'],s['height']
 x,y=np.meshgrid((np.arange(w)+.5-w/2)/f,-(np.arange(h)+.5-h/2)/f);ray=d+x[...,None]*r+y[...,None]*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
 den=ray[...,1]-pa*ray[...,0]-pb*ray[...,2];dist=(pa*C[0]+pb*C[2]+pc-C[1])/np.where(abs(den)>1e-8,den,1e-8);W=C+ray*dist[...,None];z=W-D;depth=z@d
 px=((z@r)/np.maximum(depth,.001)*f+w/2-.5).astype(np.float32);py=(-(z@u)/np.maximum(depth,.001)*f+h/2-.5).astype(np.float32)
 # Central geometric footprint, inside actual promenade, away from attribution.
 m=(px>2)&(px<w-2)&(py>2)&(py<h-35)&(dist>1.9)&(dist<7.5)&(W[...,0]>1.5)&(W[...,0]<7.8)&(W[...,2]>-58)&(W[...,2]<-25)&(depth>0);m[-35:]=False
 scores={}
 for mode in ['raw','coherent']:
  I=np.array(Image.open(a.motion/f'{mode}-{i}.png').convert('RGB'));J=np.array(Image.open(a.motion/f'{mode}-{i+1}.png').convert('RGB'));warp=cv2.remap(J,px,py,cv2.INTER_LINEAR);err=np.mean(abs(I.astype(np.float32)-warp.astype(np.float32)),axis=-1)/255
  scores[mode]={'pixels':int(m.sum()),'meanAbsRGB':float(np.mean(err[m])),'medianAbsRGB':float(np.median(err[m])),'fractionAbove0p1':float(np.mean(err[m]>.1))}
 rows.append({'step':[i,i+1],'translationM':float(np.linalg.norm(D-C)),**scores})
report={'test':'Frame-to-frame color stability by same fitted-world-floor reprojected positions. Not a held-out appearance metric; correctness of absolute plane not independently established. No camera poses or photo observations used to change scene for test.','steps':rows,'meanPairError':{mode:float(np.mean([r[mode]['meanAbsRGB'] for r in rows])) for mode in ['raw','coherent']},'medianPairError':{mode:float(np.mean([r[mode]['medianAbsRGB'] for r in rows])) for mode in ['raw','coherent']}}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if a.figure:
 out=Image.new('RGB',(1500,720),'#101724');d=ImageDraw.Draw(out);font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';title=ImageFont.truetype(font,24);label=ImageFont.truetype(font,17)
 d.text((12,10),'Actual 1.68 m eye-height walk: raw depth vs coherent ground during 6 m translation',font=title,fill='white')
 for i,j in enumerate([0,3,6]):
  for row,mode in enumerate(['raw','coherent']):
   im=Image.open(a.motion/f'{mode}-{j}.png').resize((490,306));x=5+i*500;y=53+row*330;out.paste(im,(x,y));d.text((x+8,y+307),f'{mode} · step {j}',font=label,fill='white')
 out.save(a.figure,quality=91)
