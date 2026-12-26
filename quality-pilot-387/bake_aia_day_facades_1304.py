"""Corroborated recent AIA daylight texture on fixed 3D physical facades.
Three training cameras with manually isolated unobstructed glass regions.
Reserve source is kept out of all color sampling, masks, and material fit."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
p=Path('quality-pilot-387/north-context-mapillary-1214');d=p/'aia-day-1294';out=d/'day-atlas-1304';out.mkdir(exist_ok=True)
G=json.load(open(p/'lot91-1227/intermediate-tower-1260-private.json'));R=json.load(open(p/'lot91-1227/raffles-1246-private.json'));Q=[q for q in json.load(open(d/'registration-1303-private.json')) if q['role']=='train-candidate' and q['accepted']];assert len(Q)==3
# coordinate system is the upper 400 rows of 1024x768 projection, not a vertical resize.
MASK={'2945957902423397':[[386,125],[445,133],[446,170],[385,170]],'1917787306060604':[[363,85],[443,99],[447,154],[363,154]],'4223610651105301':[[248,3],[367,3],[368,112],[310,112],[280,91],[248,65]]}
I={};ms={}
for q in Q:
 im=np.asarray(Image.open(d/(q['id']+'.jpg')).convert('RGB'),'f4')/255;I[q['id']]=im;h,w=im.shape[:2];M=np.zeros((h,w),'u1');cv2.fillPoly(M,[np.rint(np.asarray(MASK[q['id']])*[w/1024,h/768]).astype('i4')],1);ms[q['id']]=M
V=np.asarray(G['footprint']);top=G['roofY'];base=-3.4;rows=[];pal=[]
def project(P,q,w,h):
 z=(P-np.asarray(q['cameraWorldM']))@np.asarray(q['R']).T;U=z[...,:2]/np.maximum(z[...,2,None],1e-5);f,k1,k2=q['cameraParameters'];r=(U*U).sum(-1);U*=1+(k1*r+k2*r*r)[...,None];return U*f*w+[w/2,h/2],z[...,2]
def occ(P,q,V,T,skip=-1):
 C=np.asarray(q['cameraWorldM'])[[0,2]];D=P[...,[0,2]]-C;occ=np.zeros(P.shape[:2],bool)
 for i in range(len(V)):
  if i==skip:continue
  a,b=V[i],V[(i+1)%len(V)];e=b-a;dif=a-C;den=D[...,0]*e[1]-D[...,1]*e[0];good=abs(den)>1e-7;safe=np.where(good,den,1.);s=(dif[0]*e[1]-dif[1]*e[0])/safe;u=(dif[0]*D[...,1]-dif[1]*D[...,0])/safe;y=q['cameraWorldM'][1]+s*(P[...,1]-q['cameraWorldM'][1]);occ|=good&(s>.001)&(s<.996)&(u>=0)&(u<=1)&(y>base)&(y<T)
 return occ
ar=np.sum(V[:,0]*np.roll(V[:,1],-1)-V[:,1]*np.roll(V[:,0],-1));sgn=1 if ar<0 else -1
for k in range(len(V)):
 A,B=V[k],V[(k+1)%len(V)];e=B-A;L=float(np.linalg.norm(e));t=e/L;n=np.array([-t[1],t[0]])*sgn;C=np.asarray([q['cameraWorldM'] for q in Q]);sense=(C[:,[0,2]]-(A+B)/2)@n
 if max(sense)<0:continue
 W=max(24,round(L*9));H=1536;U,Y=np.meshgrid((np.arange(W)+.5)/W,top-(np.arange(H)+.5)/H*(top-base));P=np.stack([A[0]+e[0]*U,Y,A[1]+e[1]*U],-1);N=np.array([n[0],0,n[1]]);col=[];ww=[];sources=[]
 for q in Q:
  im=I[q['id']];h,w=im.shape[:2];uv,z=project(P,q,w,h);dr=np.asarray(q['cameraWorldM'])-P;dr/=np.linalg.norm(dr,axis=-1,keepdims=True);inc=dr@N;c=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);M=cv2.remap(ms[q['id']],uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0
  ok=(inc>.20)&M&(z>1)&(Y>95)&(U>.02)&(U<.98)&~occ(P,q,V,top,k)
  for name in ['east','west']:ok&=~occ(P,q,np.asarray(R[name]),R['topY'])
  sky=(c.min(-1)>.78)&(c.max(-1)-c.min(-1)<.10);green=(c[...,1]>c[...,0]+.08)&(c[...,1]>c[...,2]+.06);red=(c[...,0]>c[...,1]+.065)&(c[...,0]>c[...,2]+.065);ok&=~sky&~green&~red
  ww.append(np.maximum(inc,0)**3*ok);col.append(c);sources.append({'id':q['id'],'valid':int(ok.sum())})
 c=np.asarray(col);w0=np.asarray(ww);consistent=np.zeros_like(w0,dtype=bool)
 for i in range(len(Q)):
  for j in range(i):
   agree=(w0[i]>0)&(w0[j]>0)&(abs(c[i]-c[j]).mean(-1)<.15);consistent[i]|=agree;consistent[j]|=agree
 w0*=consistent;ok=minimum_filter(((w0>0).sum(0)>=2).astype('u1'),size=3)>0
 if ok.sum()<1500:continue
 avg=(c*w0[...,None]).sum(0)/np.maximum(w0.sum(0)[...,None],1e-8);best=w0.argmax(0);sharp=np.take_along_axis(c,best[None,...,None],axis=0)[0];rgb=.83*sharp+.17*avg;palette=rgb[ok];pal.append(palette);rgba=np.uint8(np.clip(np.concatenate([rgb*ok[...,None],ok[...,None]],-1)*255+.5,0,255));fn=f'face-{k}-day-rgba.png';Image.fromarray(rgba).save(out/fn)
 l=palette@np.array([.2126,.7152,.0722]);rows.append({'face':k,'file':fn,'lengthM':L,'size':[W,H],'corroboratedTexels':int(ok.sum()),'sourceSupport':sources,'sRGBDark':np.median(palette[l<=np.percentile(l,25)],axis=0).tolist(),'sRGBMid':np.median(palette,axis=0).tolist(),'sRGBLit':np.median(palette[l>=np.percentile(l,75)],axis=0).tolist()});print(k,int(ok.sum()),flush=True)
assert rows,'no trustworthy overlapping source color'
pix=np.concatenate(pal);lum=pix@np.array([.2126,.7152,.0722]);palette={'dark':np.median(pix[lum<=np.percentile(lum,25)],axis=0).tolist(),'mid':np.median(pix,axis=0).tolist(),'lit':np.median(pix[lum>=np.percentile(lum,75)],axis=0).tolist()};rep={'rows':rows,'totalCorroboratedTexels':sum(z['corroboratedTexels'] for z in rows),'observedFacadePaletteSRGB':palette,'limits':'Conservatively restricted to upper 95m+ visible glass; source-facing surfaces only; 3 registered training sources, per-texel minimum two agreeing views and self/twin occlusion; reserve excluded. Day road view haze/glare and unseen faces remain approximate.'};(out/'atlas-1304-public.json').write_text(json.dumps(rep,indent=2));print(rep['totalCorroboratedTexels'],palette,flush=True)
proof=Image.new('RGB',(1000,400*((len(rows)+2)//3)),'#222');dr=ImageDraw.Draw(proof)
for i,r in enumerate(rows):
 im=Image.open(out/r['file']);im.thumbnail((325,375));x=i%3*333;y=i//3*400;proof.paste(im,(x,y),im);dr.text((x+3,y+378),f"face {r['face']} | {r['corroboratedTexels']} supported",fill='white')
proof.save(out/'atlas-1304-proof-private.jpg',quality=94)
