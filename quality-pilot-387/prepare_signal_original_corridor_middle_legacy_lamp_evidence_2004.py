"""Project the exact legacy generic lamp upper volumes into training photographs.
The evidence sheet permits manual source-disconfirmation; does not hide any fixture.
Retain full labels and per-view bounds privately; source images are not public.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=[json.loads((R/f'original-corridor-{r}-refined-deck-private.json').read_text())for r in ('third','fourth')];rail=np.concatenate([np.array(q['rail'])for q in D]);ss=np.concatenate([np.linspace(q['stationStart'],q['stationEnd'],len(q['rail']))for q in D]);C=json.loads((R/'original-corridor-middle-foreground-train-cameras-private.json').read_text());assert all(q['part']=='train' for q in C);I=json.loads((R/'original-corridor-middle-foreground-fixture-inventory-private.json').read_text());B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);results=[]
for q in I:
 if not q['name'].startswith('2004 inferred distant promenade lamp') or not q['name'].endswith(' 0') or q['railDistanceM']>=3:continue
 a=np.asarray(q['center']);i=int(np.argmin(np.linalg.norm(rail[:,:2]-a[:2],axis=1)));station=float(ss[i]);top=a[2]+q['extent'][2]/2;bottom=top-.65
 if not 202<=station<=293:continue
 r=.24;V=np.array([[a[0]+x*r,a[1]+y*r,z]for x in (-1,1) for y in (-1,1) for z in (bottom,top)]);views=[]
 for cam in C:
  p=B@np.asarray(cam['cameraLocalM']);M=np.asarray(cam['cameraFrame']);v=(V-p)@B@M.T;ifdist=float(np.linalg.norm(p-a));
  if min(v[:,2])<2 or ifdist>26:continue
  px=np.asarray(cam['principal'])+cam['focalPx']*v[:,:2]/v[:,2:];lo=px.min(0);hi=px.max(0);W,H=cam['resolution']
  if min(lo)<8 or hi[0]>W-8 or hi[1]>H-8:continue
  views.append(dict(row=cam['row'],bounds=[*lo.tolist(),*hi.tolist()],distance=ifdist))
 views.sort(key=lambda x:x['distance']);results.append(dict(name=q['name'],station=station,center=q['center'],extent=q['extent'],topHeightAboveDeck=top-rail[i,2],meshVertices=q['vertices'],views=views[:4]))
S=Image.new('RGB',(4*260,len(results)*195),'#333');draw=ImageDraw.Draw(S)
for j,q in enumerate(results):
 for k,v in enumerate(q['views']):
  im=Image.open(R/f'original-corridor-middle-foreground-{v["row"]}-train-source-private.jpg').convert('RGB');x0,y0,x1,y1=v['bounds'];d=ImageDraw.Draw(im);d.rectangle((x0,y0,x1,y1),outline='#39ff7c',width=2);im=im.crop((int(x0-40),int(y0-35),int(x1+40),int(y1+45)));im.thumbnail((250,170));S.paste(im,(k*260,j*195+20));draw.text((k*260+4,j*195+3),f'{q["name"].split("lamp ")[-1]} train {v["row"]}',fill='white')
(R/'original-corridor-middle-legacy-lamp-source-projections-private.json').write_text(json.dumps(results,indent=2));S.save(R/'original-corridor-middle-legacy-lamp-source-projections-private.jpg',quality=95);print('generic groups',len(results),'source projections',sum(len(q['views'])for q in results),flush=True)
