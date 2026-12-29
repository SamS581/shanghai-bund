"""Source-only fit of small visible underrail luminaire spots to the existing rail path.
Don't claim surveyed bulbs: only cross-view corroborated mark groups qualify; actual
lighting/material validation must follow. Color statistics are display-encoded targets.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C={q['row']:q for q in json.loads((R/'original-corridor-middle-foreground-train-cameras-private.json').read_text())};M=json.loads((R/'original-corridor-middle-rail-appearance-marks-private.json').read_text());D=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text())for r in ('third','fourth')];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);rails=[];dirs=[];stations=[]
for q in D:
 V=np.array(q['rail']);U=np.array(q['shore'])-V;U[:,2]=0;U/=np.maximum(np.linalg.norm(U,axis=1,keepdims=True),.001);s=np.linspace(q['stationStart'],q['stationEnd'],len(V));g=np.arange(s[0],s[-1]+.0001,.025);rails.append(np.stack([np.interp(g,s,V[:,i])for i in range(3)],-1));dirs.append(np.stack([np.interp(g,s,U[:,i])for i in range(3)],-1));stations.append(g)
R0=np.concatenate(rails);U0=np.concatenate(dirs);st=np.concatenate(stations);h=np.arange(.76,.951,.015);V=R0[:,None]+U0[:,None]*(.15*h[None,:,None])+np.array([0,0,1.])*h[None,:,None];V=V.reshape(-1,3);SS=np.repeat(st,len(h));HH=np.tile(h,len(st));obs=[];samples=[]
for row,arr in M['lights'].items():
 row=int(row);c=C[row];assert c['part']=='train';O=B@np.asarray(c['cameraLocalM']);A=np.asarray(c['cameraFrame']);P=(V-O)@B@A.T;xy=np.asarray(c['principal'])+c['focalPx']*P[:,:2]/np.maximum(P[:,2:],.01);im=np.asarray(Image.open(R/f'original-corridor-middle-foreground-{row}-train-source-private.jpg').convert('RGB'))/255
 for x,y in arr:
  e=np.linalg.norm(xy-np.array([x,y]),axis=1);e[(P[:,2]<2)|(np.linalg.norm(V-O,axis=1)>22)]=np.inf;i=int(np.argmin(e));region=im[max(0,y-2):y+3,max(0,x-2):x+3];rgb=np.percentile(region.reshape(-1,3),70,axis=0);obs.append(dict(row=row,pixel=[x,y],station=float(SS[i]),height=float(HH[i]),projectionErrorPx=float(e[i]),world=V[i].tolist(),pixelRGB=rgb.tolist(),candidate=bool(e[i]<18)))
for a in M['patches']:
 row=a['row'];assert C[row]['part']=='train';im=np.asarray(Image.open(R/f'original-corridor-middle-foreground-{row}-train-source-private.jpg').convert('RGB'))/255;rec={'row':row}
 for k in ('top','rods'):
  x0,y0,x1,y1=a[k];p=im[y0:y1,x0:x1];lum=p.mean(-1);rec[k]=dict(median=float(np.median(lum)),p15=float(np.percentile(lum,15)),p85=float(np.percentile(lum,85)),p95=float(np.percentile(lum,95)))
 samples.append(rec)
valid=sorted([q for q in obs if q['candidate']],key=lambda q:q['station']);groups=[]
for q in valid:
 if groups and abs(q['station']-np.median([x['station']for x in groups[-1]]))<.55:groups[-1].append(q)
 else:groups.append([q])
selected=[]
for g in groups:
 if len({q['row']for q in g})<2:continue
 station=float(np.median([q['station']for q in g]));height=float(np.median([q['height']for q in g]));i=int(np.argmin(abs(st-station)));world=R0[i]+U0[i]*(.15*height)+np.array([0,0,height]);selected.append(dict(station=station,height=height,world=world.tolist(),uniqueViews=len({q['row']for q in g}),observations=g))
Dout=dict(observations=obs,qualifiedGroups=selected,appearanceSamples=samples,aggregate={k:{x:float(np.median([q[k][x]for q in samples])) for x in ('median','p15','p85','p95')}for k in ('top','rods')},limits='Rail path constrained source projection, observed small bright spots selected only by repeated station evidence; exact lamp type/photometric power not measured. Display-encoded source colors are visual targets, not direct material albedo. No holdouts used.')
(R/'original-corridor-middle-underrail-light-fit-private.json').write_text(json.dumps(Dout,indent=2));print('marks',len(obs),'candidate',len(valid),'multi-view groups',len(selected),'appearance',Dout['aggregate'],flush=True)
for q in selected:print('qualified light',round(q['station'],2),q['uniqueViews'],'height',round(q['height'],2),flush=True)
