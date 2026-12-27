"""Direct native spherical-projection atlas on measured shaft planes.
Avoid the earlier intermediate 1100px crop resampling and choose fixed frontal sources.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-guangming-shaft-1778';O=J/'signal-guangming-native-shaft-1798';O.mkdir(exist_ok=True);fit=json.load(open(A/'shaft-outline-public.json'));P=np.array(fit['footprintXZ']);train=[x['row'] for x in fit['rows']if x['role']=='train'];cal=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));C,R=cal['C'],cal['R']
sign=np.sign(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)));out={'limits':'Direct native equirectangular RGB sampling on geometrically fitted shaft with twelve existing training cameras. Three wholly withheld local photographs excluded. At least 3 corroborated observations including separated pair; rank fixed frontal source by face; preserve observed sharp detail and avoid unsupported opacity.','trainingRows':train,'reserveRows':[62,69,70],'faces':[]}
# Precompute grids; read one original panorama at a time, retaining only rectified face samples.
data=[]
for i,j in [(1,2),(2,3),(3,4)]:
 a,b=P[i],P[j];ed=b-a;L=np.linalg.norm(ed);n=np.array([ed[1],-ed[0]])/L*sign;lo,hi=25.5,100.2;W=round(L*14);H=round((hi-lo)*14);u,v=np.meshgrid((np.arange(W,dtype=np.float32)+.5)/W,(np.arange(H,dtype=np.float32)+.5)/H);xz=a+u[...,None]*ed;V=np.stack([xz[...,0],hi-v*(hi-lo),xz[...,1]],-1).astype(np.float32);data.append({'edge':[i,j],'quadXYZ':[[a[0],lo,a[1]],[b[0],lo,b[1]],[b[0],hi,b[1]],[a[0],hi,a[1]]],'V':V,'n':n,'colors':[],'valid':[],'score':[]})
for i in train:
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2]
 for d in data:
  V=d['V'];ray=V-C[i];dist=np.linalg.norm(ray,axis=-1);v=ray/dist[...,None];local=v@R[i];th=np.arctan2(local[...,0],-local[...,2])%(2*np.pi);el=np.arcsin(np.clip(local[...,1],-1,1));px=th/(2*np.pi)*ww-.5;py=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(py,px),order=1,mode='wrap')for k in range(3)],-1).astype(np.float32)/255
  front=(-(ray[:,:,[0,2]])@d['n'])/np.linalg.norm(ray[:,:,[0,2]],axis=-1)
  rr,gg,bb=rgb.transpose(2,0,1);sky=(bb-rr>.105)&(bb-gg>.025)&(rr>.32)&(bb>.55);fol=(gg>rr*1.12+.01)&(gg>bb*1.13+.01)
  ok=(front>.18)&(dist>5)&~sky&~fol;ok&=(V[:,:,1]>31)|((rgb.mean(2)>.24)&(rgb.mean(2)<.88))
  d['colors'].append(np.uint8(np.clip(rgb*255,0,255)));d['valid'].append(ok);d['score'].append(float(np.median(front/dist)))
 print('native row',i,flush=True)
for d in data:
 C0=np.stack(d['colors']).astype(np.float32)/255;M=np.stack(d['valid'])
 with np.errstate(invalid='ignore'):med=np.nanmedian(np.where(M[...,None],C0,np.nan),axis=0);dif=np.nanmean(abs(C0-med),axis=-1)
 agree=M&(dif<.093);support=agree.sum(0)>=3;sep=np.zeros_like(support)
 for i in range(len(train)):
  for j in range(i+1,len(train)):
   if np.linalg.norm(C[train[i]]-C[train[j]])>=12:sep|=agree[i]&agree[j]&(np.mean(abs(C0[i]-C0[j]),axis=-1)<.14)
 support&=sep
 # A stable camera ranking per face; choose first supported strongly agreeing photo, not blended mosaics.
 score=np.argsort(-np.asarray(d['score']));rgb=np.zeros_like(med);chosen=np.zeros_like(support)
 for i in score:
  use=agree[i]&support&~chosen&(dif[i]<.075);rgb[use]=C0[i][use];chosen|=use
 rgb=np.where(chosen[...,None],rgb,med);rgb=np.nan_to_num(rgb);alpha=gaussian_filter(support.astype(np.float32),.65)*support;rgba=np.dstack([rgb,alpha]);rgba[~support,:3]=0;name=f'native-shaft-{d["edge"][0]}-{d["edge"][1]}-private.png';Image.fromarray(np.uint8(np.clip(rgba*255,0,255))).save(O/name)
 out['faces'].append({'edge':d['edge'],'quadXYZ':d['quadXYZ'],'rankedTrainRows':[train[i]for i in score],'supportedTexels':int(support.sum()),'totalTexels':int(support.size),'texturePrivateFile':name});print(d['edge'],support.sum(),support.size,flush=True)
(O/'native-shaft-public.json').write_text(json.dumps(out,indent=2))
