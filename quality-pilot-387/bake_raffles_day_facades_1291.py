"""Actual close 2026 daylight Raffles source atlas, fixed mapped tower
surfaces. Two training photographs, manual visible boundaries reject tree/
foreground building occlusion; ray intersection rejects the other twin and
self occlusion. Whole-photo reserve colors never used in baking. Unseen
west-facing surfaces receive only separately inferred facade style/material."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-raffles-day-1287';out=d/'day-atlas-1291';out.mkdir(exist_ok=True);G=json.load(open(p/'lot91-1227/raffles-1246-private.json'));Q=[q for q in json.load(open(d/'registration-1290-private.json')) if q['role']=='train-candidate' and q['accepted']];assert len(Q)==2
MASK={
'1723556189437664':{'east':[[378,4],[465,4],[465,146],[424,154],[420,281],[387,285],[383,203]],'west':[[503,63],[562,68],[562,161],[550,181],[545,240],[506,240]]},
'1857562262337209':{'east':[[379,4],[460,4],[461,143],[420,173],[418,279],[390,280],[384,202]],'west':[[497,85],[553,89],[553,174],[540,191],[537,230],[498,230]]}
}
I={};mask={}
for q in Q:
 im=np.asarray(Image.open(d/(q['id']+'.jpg')).convert('RGB'),'f4')/255;I[q['id']]=im;h,w=im.shape[:2];mask[q['id']]={}
 for name,V in MASK[q['id']].items():
  M=np.zeros((h,w),'u1');cv2.fillPoly(M,[np.rint(np.asarray(V)*[w/1024,h/768]).astype('i4')],1);mask[q['id']][name]=M
top=G['topY'];base=-3.4;rows=[];pal=[]
def project(P,q,w,h):
 z=(P-np.asarray(q['cameraWorldM']))@np.asarray(q['R']).T;U=z[...,:2]/np.maximum(z[...,2,None],1e-5);f,k1,k2=q['cameraParameters'];r=(U*U).sum(-1);U*=1+(k1*r+k2*r*r)[...,None];return U*f*w+[w/2,h/2],z[...,2]
def ray_occ(P,q,V,skip=-1):
 C=np.asarray(q['cameraWorldM'])[[0,2]];D=P[...,[0,2]]-C;occ=np.zeros(P.shape[:2],bool)
 for i in range(len(V)):
  if i==skip:continue
  a,b=V[i],V[(i+1)%len(V)];e=b-a;dif=a-C;den=D[...,0]*e[1]-D[...,1]*e[0];good=abs(den)>1e-7;safe=np.where(good,den,1.);s=(dif[0]*e[1]-dif[1]*e[0])/safe;u=(dif[0]*D[...,1]-dif[1]*D[...,0])/safe;y=q['cameraWorldM'][1]+s*(P[...,1]-q['cameraWorldM'][1]);occ|=good&(s>.001)&(s<.996)&(u>=0)&(u<=1)&(y>base)&(y<top)
 return occ
for name in ['east','west']:
 V=np.asarray(G[name]);other=np.asarray(G['west' if name=='east' else 'east']);ar=np.sum(V[:,0]*np.roll(V[:,1],-1)-V[:,1]*np.roll(V[:,0],-1));sgn=1 if ar<0 else -1
 for k in range(len(V)):
  A,B=V[k],V[(k+1)%len(V)];e=B-A;L=float(np.linalg.norm(e));t=e/L;n=np.array([-t[1],t[0]])*sgn;C=np.asarray([q['cameraWorldM'] for q in Q]);sense=(C[:,[0,2]]-(A+B)/2)@n
  if max(sense)<0:continue
  W=max(24,round(L*8));H=1500;U,Y=np.meshgrid((np.arange(W)+.5)/W,top-(np.arange(H)+.5)/H*(top-base));P=np.stack([A[0]+e[0]*U,Y,A[1]+e[1]*U],-1);N=np.array([n[0],0,n[1]]);col=[];ww=[];source=[]
  for q in Q:
   im=I[q['id']];h,w=im.shape[:2];uv,z=project(P,q,w,h);dir=np.asarray(q['cameraWorldM'])-P;dir/=np.linalg.norm(dir,axis=-1,keepdims=True);inc=dir@N;c=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);M=cv2.remap(mask[q['id']][name],uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
   ok=(inc>.22)&M&(z>1)&(U>.018)&(U<.982)&~ray_occ(P,q,V,k)&~ray_occ(P,q,other)
   # Preserve actual blue-gray curtain-wall bars, reject white sky/glare,
   # saturated vehicles or vegetation. Manual masks are the primary gate.
   sky=(c.min(-1)>.84)&(c.max(-1)-c.min(-1)<.10);green=(c[...,1]>c[...,0]+.08)&(c[...,1]>c[...,2]+.06);ok&=~sky&~green;w0=np.maximum(inc,0)**3*ok;ww.append(w0);col.append(c);source.append({'id':q['id'],'valid':int(ok.sum())})
  c=np.asarray(col);w0=np.asarray(ww);both=(w0>0).all(0);agree=both&(abs(c[0]-c[1]).mean(-1)<.16);ok=minimum_filter(agree.astype('u1'),size=3)>0
  if not ok.any():continue
  avg=(c*w0[...,None]).sum(0)/np.maximum(w0.sum(0)[...,None],1e-8);best=w0.argmax(0);sharp=np.take_along_axis(c,best[None,...,None],axis=0)[0];rgb=.8*sharp+.2*avg;palette=rgb[ok];pal.append(palette)
  rgba=np.uint8(np.clip(np.concatenate([rgb*ok[...,None],ok[...,None]],-1)*255+.5,0,255));fn=f'{name}-face-{k}-day-rgba.png';Image.fromarray(rgba).save(out/fn)
  luma=palette@np.array([.2126,.7152,.0722]);lo=np.percentile(luma,25);hi=np.percentile(luma,75);rows.append({'tower':name,'face':k,'lengthM':L,'size':[W,H],'corroboratedTexels':int(ok.sum()),'sourceSupport':source,'sRGBDark':np.median(palette[luma<=lo],axis=0).tolist(),'sRGBMid':np.median(palette,axis=0).tolist(),'sRGBLit':np.median(palette[luma>=hi],axis=0).tolist(),'file':fn})
  print(name,k,int(ok.sum()),flush=True)
assert rows, 'no actual source overlap'
pix=np.concatenate(pal);lum=pix@np.array([.2126,.7152,.0722]);palette={'dark':np.median(pix[lum<=np.percentile(lum,25)],axis=0).tolist(),'mid':np.median(pix,axis=0).tolist(),'lit':np.median(pix[lum>=np.percentile(lum,75)],axis=0).tolist()};rep={'rows':rows,'totalCorroboratedTexels':sum(z['corroboratedTexels'] for z in rows),'observedFacadePaletteSRGB':palette,'limits':'Only source-facing visible fixed geometry; 2 registered training photos, whole-photo reserve excluded. Underlying current physical curtain wall unknown back must infer observed material style, not claim direct coverage.'};(out/'atlas-1291-public.json').write_text(json.dumps(rep,indent=2));print(rep['totalCorroboratedTexels'],palette,flush=True)
proof=Image.new('RGB',(1000,400*max(1,(len(rows)+2)//3)),'#222');dr=ImageDraw.Draw(proof)
for i,r in enumerate(rows):
 pic=Image.open(out/r['file']);pic.thumbnail((325,375));x=i%3*333;y=i//3*400;proof.paste(pic,(x,y),pic);dr.text((x+3,y+378),r['tower']+' face '+str(r['face'])+' '+str(r['corroboratedTexels']),fill='white')
proof.save(out/'atlas-1291-proof-private.jpg',quality=94)
