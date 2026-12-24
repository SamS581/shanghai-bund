"""Conservative planter-front estimates from cross-supported wall/vegetation points.
Only a photo-confirmed interval gets a permanent approximation. Values are
not a survey; material and rectangular seating profile are inferred.
"""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('fine',type=Path);p.add_argument('ground',type=Path);p.add_argument('out',type=Path);p.add_argument('--figure',type=Path);p.add_argument('--min-z',type=float,default=6);p.add_argument('--max-z',type=float,default=82);a=p.parse_args()
poses=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if q['role']=='train'];track=np.array(sorted([q['cameraLocalM'] for q in poses],key=lambda q:q[2]));g=json.load(open(a.ground))
def gy(x,z):
 A,B,C=g['planeYXZ'];y=A*x+B*z+C
 for b in g.get('planeBands',[]):
  A,B,C=b['planeYXZ'];l,h=b['blendZ'];w=np.clip((z-l)/(h-l),0,1);w=w*w*(3-2*w);y=y*(1-w)+w*(A*x+B*z+C)
 return y
P=[];S=[];L=[]
for i,q in enumerate(poses):
 d=np.load(a.fine/(q['id']+'-fine.npz'));x,y,z=np.moveaxis(d['world'],-1,0);h=y-gy(x,z);dx=x-np.interp(z,track[:,2],track[:,0]);m=d['valid']&np.isin(d['lab'],[3,8])&(dx<-4)&(dx>-16)&(h>.24)&(h<1.1)&(z>=a.min_z-3)&(z<=a.max_z+3)&(d['agree']>=1)
 P.append(np.stack([dx[m],z[m],h[m]],axis=1));S.append(np.full(m.sum(),i));L.append(d['lab'][m])
P=np.concatenate(P);S=np.concatenate(S);L=np.concatenate(L);rows=[]
for z in np.arange(a.min_z,a.max_z+.01,4):
 cand=[]
 for dx in np.arange(-5,-15.01,-.4):
  m=(abs(P[:,1]-z)<3)&(abs(P[:,0]-dx)<.35);s=S[m];ps=P[m];wall=int((L[m]==3).sum());n=len(np.unique(s))
  if len(ps)>=40 and n>=4:cand.append((dx,len(ps),n,wall))
 if not cand:continue
 # nearest corroborated bin with substantial support relative to the
 # dominant cluster; isolated stray foliage is not a structural border.
 maxn=max(c[1] for c in cand);cand=[c for c in cand if c[1]>=.22*maxn];dx,n,ns,wall=cand[0]
 m=(abs(P[:,1]-z)<3)&(abs(P[:,0]-dx)<.35)
 rows.append({'zM':float(z),'offsetM':float(np.median(P[m,0])+.22),'observedPoints':int(n),'distinctTrainingViews':int(ns),'wallClassPoints':wall,'medianPointHeightM':float(np.median(P[m,2]))})
# Only adjacent confirmed sections are drawn; long unsupported gaps
# remain blank. Smooth jumps without inventing new nodes.
for i,r in enumerate(rows):
 near=[q['offsetM'] for q in rows if abs(q['zM']-r['zM'])<=4.1]
 r['smoothedOffsetM']=float(np.median(near))
report={'source':'Mapillary / andreymaznyak CC BY-SA 4.0; training-only refined stereo','nodes':rows,'eligibleDepthSamples':len(P),'photoConfirmedIntervalZ':[a.min_z,a.max_z],'profile':{'topHeightM':.46,'widthM':.64},'limits':'Low vegetation and wall-class depth locate the apparent planted border. Front offset and rectangular stone seat profile are photo-informed estimates, not a fully reconstructed bench. No interpolation over gaps greater than 4.1m.'}
a.out.write_text(json.dumps(report,indent=2)+'\n');print('eligible',len(P),'nodes',len(rows),'with wall evidence',sum(r['wallClassPoints']>=5 for r in rows),flush=True)
if a.figure:
 im=Image.new('RGB',(1000,450),'#f8fafc');d=ImageDraw.Draw(im)
 def pt(z,x):return (55+(z-a.min_z)/(a.max_z-a.min_z)*890,390+(x+4)*29)
 d.text((15,12),'Measured low wall / vegetation samples on western side; inferred stone seating line',fill='#0f172a')
 for z in np.arange(a.min_z,a.max_z+1,8):
  u,_=pt(z,-4);d.line((u,43,u,390),fill='#cbd5e1');d.text((u-10,399),f'{z:g}m',fill='#1e293b')
 for x,z,h in P[::3]:
  if a.min_z<=z<=a.max_z:d.point(pt(z,x),fill='#91a19a')
 for q,r in zip(rows,rows[1:]):
  if r['zM']-q['zM']<=4.1:d.line((pt(q['zM'],q['smoothedOffsetM']),pt(r['zM'],r['smoothedOffsetM'])),fill='#2563eb',width=4)
 for r in rows:
  u,v=pt(r['zM'],r['smoothedOffsetM']);d.ellipse((u-4,v-4,u+4,v+4),fill='#dc2626' if r['wallClassPoints']>=5 else '#2563eb')
 d.text((15,430),'Blue: vegetation-supported approximate front. Red: includes wall-class evidence. No claim of survey accuracy.',fill='#334155');im.save(a.figure)
