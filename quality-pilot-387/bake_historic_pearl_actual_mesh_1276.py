"""Fixed close-photo UV sphere appearance for Oriental Pearl, from 2017
source candidates only. Existing CP313 mesh radii and CP311 source-fit sphere centers;
actual panorama center-registered without fitting source colors. No current
lighting claim. Whole reserve image colors excluded from baking."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,distance_transform_edt,gaussian_filter
p=Path('quality-pilot-387/north-context-mapillary-1214/historic-opposite-1269');d=p/'sphere-atlas-1276';d.mkdir(exist_ok=True);R=json.load(open(p/'pearl-registration-1275-private.json'));M={q['id']:q for q in json.load(open(p/'manifest-private.json'))};Q=[z for z in R['rows'] if z['role']=='train-candidate' and max(z['centerErrorDeg'])<.08];assert len(Q)>=3;W,H=1024,512;u=(np.arange(W)+.5)/W;v=(np.arange(H)+.5)/H;phi=2*np.pi*u;theta=np.pi*(.5-v);P0=np.stack(np.broadcast_arrays(np.cos(theta)[:,None]*np.cos(phi)[None,:],np.sin(theta)[:,None],np.cos(theta)[:,None]*np.sin(phi)[None,:]),-1);reports=[]
I={q['id']:np.asarray(Image.open(p/M[q['id']]['file']).convert('RGB'),'f4')/255 for q in Q}
def project(P,q,ww,hh):
 R=np.asarray(q['panoToWorld']);D=P-np.asarray(q['cameraWorldM']);D=D/np.linalg.norm(D,axis=-1,keepdims=True);a=D@R;uu=np.mod(np.arctan2(a[...,0],-a[...,2])/(2*np.pi)+.5,1.);vv=.5-np.arcsin(np.clip(a[...,1],-1,1))/np.pi;return uu*ww-.5,vv*hh-.5
for k,name in enumerate(['upper','lower']):
 center=np.asarray(R['centersXYZ'][k]);radius=R['radiiM'][k];P=center+radius*P0;C=[];Wg=[];S=[]
 for q in Q:
  im=I[q['id']];hh,ww=im.shape[:2];x,y=project(P,q,ww,hh);c=cv2.remap(im,x.astype('f4'),y.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  D=np.asarray(q['cameraWorldM'])-P;D/=np.linalg.norm(D,axis=-1,keepdims=True);inc=np.sum(D*P0,axis=-1);m=(inc>.30)
  # Avoid very bottom edge/shaft intrusion and top where construction or
  # compression artifacts obscure the exact material. No trees as sphere.
  m&=(P0[...,1]>-.90)&(P0[...,1]<.93)
  green=(c[...,1]>c[...,0]+.055)&(c[...,1]>c[...,2]+.035)
  sky=(c[...,2]>c[...,0]+.09)&(c[...,2]>c[...,1]+.045)&(c[...,0]>.28)
  m&=~green&~sky
  # Camera near-sphere apparent width checks serve as confidence only.
  delta=abs(q['independentWidthCheck'][k]['differenceM']);w=np.maximum(inc,0)**4*m/(1+.12*delta);C.append(c);Wg.append(w);S.append({'id':q['id'],'eligibleTexels':int(m.sum()),'independentRadiusErrorM':delta})
 col=np.array(C,'f4');w=np.array(Wg,'f4');mean=(col*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8);m=(w>0)&(abs(col-mean).mean(-1)<.16);w*=m;ok=(m.sum(0)>=2)&(w.sum(0)>1e-7);ok=minimum_filter(ok.astype('u1'),size=3)>0;best=w.argmax(0);sharp=np.take_along_axis(col,best[None,...,None],axis=0)[0];avg=(col*w[...,None]).sum(0)/np.maximum(w.sum(0)[...,None],1e-8);rgb=(.65*sharp+.35*avg)
 rgba=np.uint8(np.clip(np.concatenate([rgb*ok[...,None],ok[...,None]],-1)*255+.5,0,255));Image.fromarray(rgba).save(d/(name+'-observed-rgba.png'))
 # Material band color/texture uses observed chroma and a within-latitude
 # luminance normalization. Avoid copying directional historical shading
 # to current daylight. Generic inferred band rows fill unknown back only.
 Y=np.dot(rgb,[.2126,.7152,.0722]);lum=np.maximum(Y,1e-4);s=rgb/lum[...,None]
 rowColor=[];rowY=[]
 for i in range(H):
  a=ok[max(0,i-4):i+5];b=rgb[max(0,i-4):i+5][a]
  rowColor.append(np.median(b,axis=0) if len(b)>20 else [np.nan]*3)
  rowY.append(float(np.median(lum[max(0,i-4):i+5][a])) if a.sum()>20 else np.nan)
 rowColor=np.array(rowColor);valid=np.isfinite(rowColor[:,0]);assert valid.sum()>20
 for c in range(3):rowColor[:,c]=np.interp(np.arange(H),np.flatnonzero(valid),rowColor[valid,c])
 rowColor=gaussian_filter(rowColor,(4,0));rowY=np.array(rowY);g=np.isfinite(rowY);rowY=np.interp(np.arange(H),np.flatnonzero(g),rowY[g]);rowY=gaussian_filter(rowY,7)
 # Stable inferred material palette per latitude; retain red glass hue and
 # muted stone while damping baked brightness. No claim calibrated albedo.
 medY=np.maximum(rowColor@np.array([.2126,.7152,.0722]),.03);gain=np.clip(.55/medY,.75,1.65)
 base=np.clip(rowColor*gain[:,None],0,1);base=np.broadcast_to(base[:,None,:],rgb.shape).copy();detail=np.clip(lum/np.maximum(rowY[:,None],.03),.72,1.28);detail=gaussian_filter(detail,(.5,.5))
 est=np.where(ok[...,None],np.clip(base*detail[...,None]*.85+.15*rgb,0,1),base)
 # Feather observed detail only; inferred palette falls back smoothly.
 alpha=gaussian_filter(ok.astype('f4'),2.2);out=np.uint8(np.clip(est*alpha[...,None]+base*(1-alpha[...,None]),0,1)*255+.5);Image.fromarray(out).save(d/(name+'-estimated-diffuse.png'))
 reports.append({'sphere':name,'radiusM':radius,'corroboratedTexels':int(ok.sum()),'observedFraction':float(ok.mean()),'observedLatitudeRows':int(valid.sum()),'sourceSupport':S,'limits':'Observed UV appearance and inferred normalized diffuse candidate; historic dusk illumination not direct current albedo; unknown longitude uses explicit band-color prior.'})
 print(name,reports[-1]['corroboratedTexels'],flush=True)
(d/'atlas-1276-public.json').write_text(json.dumps({'rows':reports,'sourceCount':len(Q),'limits':'Fixed candidate sphere texture, not a surveyed shape or present-day exact appearance. Entire 2017 reserve colors excluded.'},indent=2))
proof=Image.new('RGB',(1024,600),'#222');dr=ImageDraw.Draw(proof)
for j,name in enumerate(['upper','lower']):
 for i,f in enumerate([name+'-observed-rgba.png',name+'-estimated-diffuse.png']):
  im=Image.open(d/f).convert('RGBA');im.thumbnail((512,275));proof.paste(im,(i*512,j*300),im);dr.text((i*512+4,j*300+277),name+' | '+['observed native source','inferred diffuse candidate'][i],fill='white')
proof.save(d/'atlas-1276-proof-private.jpg',quality=94)
