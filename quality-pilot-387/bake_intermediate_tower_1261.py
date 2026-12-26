"""Fixed multi-view upper-facade atlas for precisely mapped intermediate
tower (way 1352843193). Use actual source camera registrations and explicit
visible roof band. Unseen lower levels are not represented as observations."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');d=p/'intermediate-atlas-1261';d.mkdir(exist_ok=True)
G=json.load(open(p/'intermediate-tower-1260-private.json'));V=np.asarray(G['footprint']);top=G['roofY'];base=-3.4;Q=json.load(open(p/'registration-1247-private.json'))['trainingViews'];O=np.asarray(G['observed']);I=[np.asarray(Image.open(p/(q['name']+'-private.png')).convert('RGB'),'f4')/255 for q in Q];cc=V.mean(0);rows=[]
def project(P,q):
 z=(P-np.array(q['C']))@np.array(q['R']).T;h,w=q['shape'];return z[...,:2]/np.maximum(z[...,2,None],1e-5)*q['F']+[w/2,h/2],z[...,2]
for k in range(len(V)):
 A,B=V[k],V[(k+1)%len(V)];edge=B-A;L=float(np.linalg.norm(edge));t=edge/L;n=np.array([-t[1],t[0]])
 # Polygon orientation is clockwise or CCW consistently, including notches.
 sgn=1 if np.sum(V[:,0]*np.roll(V[:,1],-1)-V[:,1]*np.roll(V[:,0],-1))<0 else -1
 n*=sgn
 W=max(16,int(np.ceil(L*5)));H=768;U,Y=np.meshgrid((np.arange(W)+.5)/W,top-(np.arange(H)+.5)/H*(top-base));P=np.stack([A[0]+edge[0]*U,Y,A[1]+edge[1]*U],-1);PN=np.array([n[0],0,n[1]])
 colors=[];weights=[];sources=[]
 for j,(q,im,ob) in enumerate(zip(Q,I,O)):
  uv,z=project(P,q);rt=np.asarray(q['C'])-P;rt/=np.linalg.norm(rt,axis=-1,keepdims=True);inc=rt@PN;hh,ww=im.shape[:2];col=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  sky=(col[...,2]>col[...,0]+.10)&(col[...,2]>col[...,1]+.035)&(col[...,0]>.32)
  # Source manual upper roof and width bands; lower tower is occluded by other
  # structures. The actual facade is observed down to approximately y+96px.
  ok=(inc>.20)&(Y>78)&(Y<top-1.6)&(U>.025)&(U<.975)&(z>1)&(uv[...,0]>ob[0]+2)&(uv[...,0]<ob[1]-2)&(uv[...,1]>ob[2]+2)&(uv[...,1]<min(ob[2]+96,hh-2))&~sky
  # Self-occlusion: exact horizontal 2D ray/segment intersection before the
  # texel. Concave notches must not paint another wall's facade.
  C=np.asarray(q['C'])[[0,2]];D=P[...,[0,2]]-C;occ=np.zeros(Y.shape,bool)
  for m in range(len(V)):
   if m==k:continue
   aa,bb=V[m],V[(m+1)%len(V)];E=bb-aa;dif=aa-C;den=D[...,0]*E[1]-D[...,1]*E[0];good=np.abs(den)>1e-7;safe=np.where(good,den,1.)
   ray=(dif[0]*E[1]-dif[1]*E[0])/safe;seg=(dif[0]*D[...,1]-dif[1]*D[...,0])/safe
   yhit=q['C'][1]+ray*(Y-q['C'][1]);occ|=good&(ray>.001)&(ray<.996)&(seg>=0)&(seg<=1)&(yhit>base)&(yhit<top)
  ok&=~occ;w=np.maximum(inc,0)**3*ok;colors.append(col);weights.append(w);sources.append({'source':q['name'],'supported':int(ok.sum())})
 c=np.asarray(colors);w=np.asarray(weights);avg=(c*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8);agree=(abs(c-avg).mean(-1)<.19)&(w>0);w*=agree;ok=(agree.sum(0)>=2)&(w.sum(0)>1e-7);ok=minimum_filter(ok.astype('u1'),size=3)>0
 # Keep sharper principal sample and only a small cross-view blend.
 avg=(c*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8);i=w.argmax(0);single=np.take_along_axis(c,i[None,...,None],axis=0)[0];rgb=.70*single+.30*avg;rgba=np.uint8(np.clip(np.concatenate([rgb*ok[...,None],ok[...,None]],-1)*255+.5,0,255));fn=f'face-{k}-rgba.png';Image.fromarray(rgba).save(d/fn)
 rows.append({'face':k,'lengthM':L,'textureSize':[W,H],'corroboratedTexels':int(ok.sum()),'totalTexels':W*H,'file':fn,'sources':sources})
rep={'rows':rows,'fixedMappedRoofY':top,'totalCorroboratedTexels':sum(r['corroboratedTexels'] for r in rows),'observedFaces':sum(r['corroboratedTexels']>100 for r in rows),'limits':'Actual source-based upper facade fixed UV. No independent entire panorama used in generation. Concave self-occlusion ray gate and manual source roof band. Lower building/unknown sides inferred; no claim exact architecture.'};(d/'atlas-1261-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='rows'},flush=True)
proof=Image.new('RGB',(900,330*3),'#222');dr=ImageDraw.Draw(proof)
for i,r in enumerate(sorted(rows,key=lambda x:-x['corroboratedTexels'])[:9]):
 im=Image.open(d/r['file']);im.thumbnail((290,307));x=i%3*300;y=i//3*330;proof.paste(im,(x,y),im);dr.text((x+2,y+310),f"Face {r['face']} | {r['corroboratedTexels']} supported",fill='white')
proof.save(d/'atlas-1261-proof-private.jpg',quality=94)
