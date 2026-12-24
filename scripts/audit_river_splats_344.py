"""Locate candidate near-field Gaussian centers in physically open water
around the newly measured rail segment. Diagnostic only, not removal.
Project to the exact prior fully sorted rail holdout renders."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
base=Path('release335/Full-scene');m=json.load(open(base/'scene-manifest.json'));profile=json.load(open('rail-browser-338/fixture-profile.json'));curve=np.array(profile['curve']);out=Path('river-splat-audit-344');out.mkdir(exist_ok=True)
rows=[];positions=[];cols=[];scores=[]
for t in m['splat']['tiles']:
 if t['kind']!='near' or t['coreZ'][1]<185 or t['coreZ'][0]>225:continue
 with open(base/t['file'],'rb') as f:
  h=[]
  while True:
   l=f.readline().decode('ascii').strip();h.append(l)
   if l=='end_header':break
  n=int(next(l.split()[-1] for l in h if l.startswith('element vertex')));props=[l.split()[-1] for l in h if l.startswith('property ')];A=np.fromfile(f,'<f4').reshape(n,len(props))
 W=A[:,:3]+np.array(t['originM']);q=np.fromfile(base/t['historicDuskMask'],'u1').astype(bool)
 x,y,z=W.T;edge=np.interp(z,curve[:,0],curve[:,1]);gap=x-edge
 valid=q&(z>=curve[0,0])&(z<=curve[-1,0])&(gap>.8)&(gap<25)&(y>-5.3)&(y<3)
 rgb=np.clip(.5+.28209479*A[:,6:9],0,1);op=1/(1+np.exp(-A[:,props.index('opacity')]))
 positions.append(W[valid]);cols.append(rgb[valid]);scores.append(op[valid]);rows.append({'tile':t['id'],'historicKept':int(q.sum()),'openWaterCenters':int(valid.sum()),'medianWaterGapM':float(np.median(gap[valid])) if valid.any() else None,'medianY':float(np.median(y[valid])) if valid.any() else None})
P=np.concatenate(positions);RGB=np.concatenate(cols);opacity=np.concatenate(scores);np.savez_compressed(out/'open-water-points.npz',positions=P,rgb=RGB,opacity=opacity)
cases=json.load(open('rail-browser-qa-338/cases.json'));grid=Image.new('RGB',(960,340*2),'#222')
for i,case in enumerate(cases[:2]):
 n=case['label'];S=320;C=np.array(case['view']['cameraWorldM']);q=np.array(case['view']['quatWXYZ']);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();f=S/2/np.tan(np.radians(case['fov']/2));pc=(P-C)@R.T;uv=pc[:,:2]/pc[:,2,None]*f+S/2-.5;valid=(pc[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<S)&(uv[:,1]>=0)&(uv[:,1]<S)
 im=Image.open('rail-browser-338/candidate-results/'+n+'.png').convert('RGB');overlay=im.copy();d=ImageDraw.Draw(overlay)
 for (u,v),col,op in zip(uv[valid],RGB[valid],opacity[valid]):
  if op<.05:continue
  d.point((u,v),fill='#ffff00')
 grid.paste(Image.open('rail-browser-qa-338/'+n+'-ref.png'),(0,i*340+20));grid.paste(im,(320,i*340+20));grid.paste(overlay,(640,i*340+20));dd=ImageDraw.Draw(grid)
 for j,s in enumerate(['Actual withheld photo','Measured rail candidate','Open-water Gaussian centers']):dd.text((j*320+4,i*340+2),s,fill='white')
 rows[i if i<len(rows) else 0].setdefault('projectedViews',[]).append({'case':n,'visibleCenters':int(valid.sum())})
grid.save(out/'diagnostic.jpg',quality=93);r={'tiles':rows,'totalOpenWaterCenters':len(P),'limits':'Only inferred Gaussian centers in mapped open water inside measured local rail interval. Prior historic dusk keep masks applied. Not proof of alpha contribution; compare actual masked render before selecting.'};(out/'report.json').write_text(json.dumps(r,indent=2));print(r)
