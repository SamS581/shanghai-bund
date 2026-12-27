"""Conservative fixed native photo textures for Guangming's existing mapped podium.
No held-out colors, no viewer-dependent projector, restricted to actual visible source stone/glass.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');B=J/'signal-south-guangming-1768';O=J/'signal-guangming-podium-1772';O.mkdir(exist_ok=True)
a=json.load(open(B/'guangming-context-public.json'));cams={q['row']:q for q in a['views']};train=[59,63,67,73,77,81];P=np.array(a['actual_polygon_xz'])
# source-only upper podium regions; lower trees, construction tarp and road outside.
polys={59:[(421,630),(499,637),(548,651),(548,824),(520,873),(421,875),(409,810)],
63:[(410,642),(492,641),(549,655),(549,813),(524,885),(410,893),(402,775)],
67:[(426,640),(487,632),(552,651),(590,669),(590,730),(555,735),(505,707),(430,683)],
73:[(435,642),(525,630),(634,663),(658,715),(646,810),(592,828),(561,784),(514,716),(435,690)],
77:[(431,684),(525,649),(573,642),(600,695),(562,792),(486,805),(431,764)],
81:[(443,683),(541,645),(565,700),(548,815),(500,867),(448,846),(443,774)]}
imgs={};masks={}
for i in train:
 im=Image.open(B/f'source{i}-guangming-private.jpg').convert('RGB');imgs[i]=np.asarray(im,float);mask=Image.new('L',im.size);ImageDraw.Draw(mask).polygon(polys[i],fill=1);masks[i]=np.asarray(mask,bool)
def project(i,V):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=V-C;z=v@f;return (q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z,z
sign=np.sign(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)));out={'limits':'Fixed source-supported exterior color on independently mapped existing podium planes; training-only masks and color agreement. Real appearance in dusk only. Approximate lower façade dimensions; no reserve colors.','trainingRows':train,'trainingMasks':polys,'walls':[]}
for i,j in [(1,2),(2,3),(0,1)]:
 a,b=P[i],P[j];edge=b-a;L=np.linalg.norm(edge);e=edge/L;n=np.array([e[1],-e[0]])*sign;zlo=-3.;zhi=24.0;W=round(L*5.5);H=round((zhi-zlo)*5.5)
 xx,yy=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);xz=a+xx[...,None]*edge+n*.18;V=np.stack([xz[...,0],zhi-yy*(zhi-zlo),xz[...,1]],-1)
 colors=[];valid=[]
 for r in train:
  C0=np.asarray(cams[r]['C']);visible=((C0[[0,2]]-xz)@n)>2
  x,y,z=project(r,V);im=imgs[r];ok=map_coordinates(masks[r].astype(float),(y,x),order=0,mode='constant',cval=0)>.5
  rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='constant',cval=0)for k in range(3)],-1)
  rr,gg,bb=rgb.transpose(2,0,1);foliage=(gg>rr*1.14+3)&(gg>bb*1.20+3);bright=(rgb.max(2)>245)&(rgb.min(2)<100)
  ok &= visible&(z>0)&~foliage&~bright
  colors.append(rgb);valid.append(ok)
 colors=np.stack(colors);M=np.stack(valid);X=np.where(M[...,None],colors,np.nan)
 with np.errstate(invalid='ignore'):med=np.nanmedian(X,axis=0);dif=np.nanmean(np.abs(X-med),axis=-1)
 agree=M&(dif<22)
 # Require at least two truly separated training cameras. Select median only when a pair agrees.
 support=np.zeros((H,W),bool)
 for p in range(len(train)):
  for q in range(p+1,len(train)):
   if np.linalg.norm(np.asarray(cams[train[p]]['C'])-np.asarray(cams[train[q]]['C']))<7:continue
   support|=agree[p]&agree[q]&(np.mean(np.abs(colors[p]-colors[q]),axis=-1)<23)
 cnt=agree.sum(0);rgb=np.sum(np.where(agree[...,None],colors,0),axis=0)/np.maximum(cnt[...,None],1);alpha=gaussian_filter(support.astype(float),.8)*support
 rgba=np.dstack([rgb,alpha*255]);rgba[~support,:3]=0;name=f'podium-{i}-{j}-private.png';Image.fromarray(np.uint8(np.clip(rgba,0,255))).save(O/name)
 def v(q,y):return [float(q[0]),float(y),float(q[1])]
 out['walls'].append({'edge':[i,j],'quadXYZ':[v(a+n*.18,zlo),v(b+n*.18,zlo),v(b+n*.18,zhi),v(a+n*.18,zhi)],'supportedTexels':int(support.sum()),'totalTexels':int(support.size),'texturePrivateFile':name})
(O/'podium-atlas-public.json').write_text(json.dumps(out,indent=2));print([(x['edge'],x['supportedTexels'],x['totalTexels'])for x in out['walls']])
