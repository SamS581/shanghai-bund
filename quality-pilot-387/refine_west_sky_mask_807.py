"""Detect smooth unobstructed sky from the same frozen west TRAIN
photographs using conservative initial polygons and fitted sky color.
No new geometry; identify repeat sky contradictions only. Visual QC required.
"""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy import ndimage as ndi
p=Path('quality-pilot-387');d=p/'west-context-806';m=json.load(open(d/'audit-806-private.json'));objs=m['objects'];M=m['confirmedSkyLineDisplayCoordinates']
Y,X=np.mgrid[:280,:420];u=X/420*2-1;v=Y/280*2-1
F=np.stack([np.ones_like(u),u,v,u*u,u*v,v*v,u*u*v,u*v*v,v*v*v],-1)
rows={};o=Image.new('RGB',(1260,560),'#15171a')
for k,line in M.items():
 I=np.load(d/f'{k}-model-ids-private.npy')
 im=np.array(Image.open(p/'white-facade-front-707'/f'view-{k}.jpg').convert('RGB').crop((0,0,1440,960)).resize((420,280),Image.Resampling.LANCZOS))
 l=np.array(line);ins=Y<np.interp(X*2+.5,l[:,0],l[:,1])/2
 A=F[ins];B=im[ins]/255.;coef=np.linalg.lstsq(A[::3],B[::3],rcond=None)[0]
 for t in range(3):
  er=np.linalg.norm(A@coef-B,axis=1);sel=er<np.percentile(er,90);coef=np.linalg.lstsq(A[sel][::2],B[sel][::2],rcond=None)[0]
 pred=F@coef;er=np.linalg.norm(pred-im/255.,axis=2)
 # Conservative connected sky region: narrow residual plus smooth local texture.
 mar=float(np.clip(np.percentile(er[ins],97)*2.3,.035,.10));local=ndi.laplace(im.astype('f4')@np.array([.299,.587,.114]))
 compatible=(er<mar)&(np.abs(local)<20)&(Y<245)
 L,n=ndi.label(compatible,structure=np.ones((3,3)))
 top=np.unique(L[:12]);top=top[top>0];sky=np.isin(L,top);sky=ndi.binary_erosion(sky,structure=np.ones((3,3)))
 # Never classify source pixels outside the original conservative polygon if
 # inconsistent with the fitted sky; connected mask expands only matching.
 hits=(I>=0)&sky
 np.save(d/f'{k}-sky807-private.npy',sky)
 raw=im.copy();overlay=im.copy();overlay[sky]=(overlay[sky]*.5+np.array([0,180,240])*.5).astype('u1');overlay[hits]=[255,0,0]
 o.paste(Image.fromarray(raw),(420*len(rows),0));o.paste(Image.fromarray(overlay),(420*len(rows),280))
 vals,cnt=np.unique(I[hits],return_counts=True);rows[k]={'skyPixels':int(sky.sum()),'skyColorTolerance':mar,'hits':int(hits.sum()),'objects':[{'name':objs[int(a)]['name'],'count':int(b),'id':int(a)} for a,b in zip(vals,cnt)]}
by={}
for k,r in rows.items():
 for q in r['objects']:
  if q['count']<3:continue
  by.setdefault(q['name'],[]).append({'station':k,'count':q['count'],'id':q['id']})
repeat=[{'name':n,'views':a,'total':sum(q['count'] for q in a),'worldBounds':[objs[a[0]['id']]['worldMin'],objs[a[0]['id']]['worldMax']]} for n,a in by.items() if len(a)>=2]
repeat.sort(key=lambda q:q['total'],reverse=True)
(o).save(d/'sky807-contradictions-private.jpg',quality=92)
(d/'audit-807-private.json').write_text(json.dumps({'rows':rows,'repeat':repeat,'limits':'Color-compatible, top-connected, eroded sky mask. May miss low contrast skyline; visual inspect red contradiction and do not alter footprint from this alone.'},indent=2));print([(x['name'],x['total'],x['views']) for x in repeat[:15]])
