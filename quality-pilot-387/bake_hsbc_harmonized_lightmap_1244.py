"""Bake only actual measured HSBC curved dome cap UV from two licensed
2025 training photos (opposite river and close promenade). Exact geometric
profile, source-facing normal and manually conservative cap-only masks
exclude drum, parapet, roof, sky and other objects. No modern whole-photo
reserve colors. Unsupported surfaces remain separately modeled."""
from pathlib import Path
import json,numpy as np,cv2,math
from PIL import Image,ImageDraw
from scipy.ndimage import minimum_filter,gaussian_filter
p=Path('quality-pilot-387');d=p/'modern-west-night-1187/fixed-cap-1244';d.mkdir(exist_ok=True)
r=json.load(open(p/'hsbc-dome-619/dome-fit-620-private.json'));b=json.load(open(p/'hsbc-dome-native-622/bake-report-private.json'))['geometry'];C=np.array(r['centerXZ']);Y0=r['baseY'];Y1=r['topY'];trim=b['trimBaseY'];rad0=r['radiusM'];rt=r['topRadiusM'];W=H=512;theta=(np.arange(W)+.5)*2*np.pi/W;Y=Y1-(np.arange(H)+.5)/H*(Y1-trim);t=(Y-Y0)/(Y1-Y0);R=np.sqrt(rt*rt+(rad0*rad0-rt*rt)*(1-t*t));dR=-(rad0*rad0-rt*rt)*t/(np.maximum(R,.1)*(Y1-Y0));X=C[0]+R[:,None]*np.cos(theta);Z=C[1]+R[:,None]*np.sin(theta);P=np.stack([X,np.broadcast_to(Y[:,None],X.shape),Z],-1);N=np.stack([np.broadcast_to(np.cos(theta),X.shape),-np.broadcast_to(dR[:,None],X.shape),np.broadcast_to(np.sin(theta),X.shape)],-1);N/=np.linalg.norm(N,axis=-1,keepdims=True)
sources=[]
# Full source 5407x3605, fitted on independent geometry landmarks. Mask at
# its 1500x1000 calibration, only smooth curved cap between upper lantern
# and foreground drum. Conservative safety margins.
f=p/'floodwall-night-1196';q=json.load(open(f/'registration-1196-private.json'));assert q['fitAccepted'];im=np.asarray(Image.open(f/'context-00.png').convert('RGB'),'f4')/255;hh,ww=im.shape[:2];mask=np.zeros((hh,ww),'u1');poly=np.array([[866,559],[883,559],[894,565],[901,573],[904,582],[900,584],[895,579],[888,577],[880,578],[873,579],[863,578],[854,578],[847,577],[847,570],[855,564]],float);poly*=np.array([ww/1500,hh/1000]);cv2.fillPoly(mask,[np.int32(poly)],255)
sources.append({'name':'opposite-2025','im':im,'mask':mask,'C':np.asarray(q['cameraWorldM']),'R':np.asarray(q['R']),'K':np.array([[q['K'][0][0]*ww/1500,0,ww/2],[0,q['K'][1][1]*hh/1000,hh/2],[0,0,1]]),'k':q['radialK1'],'attribution':'Maple Doctor CC BY-SA 4.0, The Bund at Night.png'})
f=p/'customs-cc0-night-1165/architecture-1176';q=next(x for x in json.load(open(f/'manifest.json'))['sources'] if x['key']=='HSBC');im0=np.asarray(Image.open(q['sourceFile']).convert('RGBA'),'f4')/255;im=im0[...,:3];hh,ww=im.shape[:2];mask=np.zeros((hh,ww),'u1');poly=np.array([[209,430],[221,430],[235,435],[246,447],[252,459],[254,471],[245,469],[241,458],[232,454],[221,454],[209,455],[199,456],[188,459],[176,459],[166,455],[173,445],[188,435]],float);poly*=np.array([ww/1200,hh/800]);cv2.fillPoly(mask,[np.int32(poly)],255);mask[(im0[...,3]<.99)]=0;fx,fy,cx,cy=q['intrinsicsNormalized'];sources.append({'name':'close-2025','im':im,'mask':mask,'C':np.asarray(q['cameraWorldM']),'R':np.asarray(q['rotationWorldToCamera']),'K':np.array([[fx*ww,0,cx*ww],[0,fy*hh,cy*hh],[0,0,1]]),'k':0.,'attribution':'The Bund by night 20250503-2.jpg CC0'})
colors=[];weights=[];rows=[]
for s in sources:
 im=s['im'];hh,ww=im.shape[:2];a=(P-s['C'])@s['R'].T;uv=a[...,:2]/np.maximum(a[...,2,None],.1);uv*=1+s['k']*np.sum(uv*uv,axis=-1,keepdims=True);uv=uv*np.array([s['K'][0,0],s['K'][1,1]])+np.array([s['K'][0,2],s['K'][1,2]]);view=s['C']-P;view/=np.linalg.norm(view,axis=-1,keepdims=True);dot=(view*N).sum(-1);mask=cv2.remap(s['mask'],uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_NEAREST)>0;c=cv2.remap(im,uv[...,0].astype('f4'),uv[...,1].astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);ok=(dot>.30)&mask&(a[...,2]>1);ok=minimum_filter(ok.astype('u1'),size=3,mode='wrap')>0;weight=np.maximum(dot,0)**3*ok;colors.append(c);weights.append(weight);rows.append({'source':s['name'],'capOnlyTexels':int(ok.sum()),'attribution':s['attribution']})
 # verification overlay on actual training source, only sampled cap support
 rgba=np.array(np.clip(im*255,0,255),'u1');scale=min(1,1500/ww);pic=Image.fromarray(rgba).resize((round(ww*scale),round(hh*scale)));g=ImageDraw.Draw(pic)
 for x,y in uv[ok][::max(1,int(ok.sum()/2500))]:g.point((x*scale,y*scale),fill='lime')
 pic.save(d/(s['name']+'-sample-preview-private.jpg'),quality=93)
c=np.stack(colors);w=np.stack(weights);over=(w>0).all(0)
# Separate training color calibration from two close source states. Harmonize
# brightness, not extreme per-channel gains. Retain source texture's stone
# luminance modulation and mix with observed common golden hue.
ref=json.load(open(p/'modern-west-night-1187/hsbc-warm-1192-public.json'))['regions']['dome'];target=np.array(ref['medianSRGB'],'f4');luma=np.array([.2126,.7152,.0722],'f4');targetY=float(target@luma);gain=[]
for i in range(2):
 m=w[i]>0;L=c[i]@luma;med=float(np.median(L[m]));g=float(np.clip(targetY/max(med,.01),.6,1.6));gain.append(g)
 a=c[i]*g;Y=a@luma;common=Y[...,None]*target/max(targetY,.01);c[i]=np.clip(.48*a+.52*common,0,1)
# Smooth confidence transitions, no texture source switching with viewer.
w=np.array([gaussian_filter(v,2.,mode='wrap')* (v>0) for v in w]);total=w.sum(0);rgb=(c*w[...,None]).sum(0)/np.maximum(total[...,None],1e-8);alpha=np.clip(total/.18,0,1);rgba=np.uint8(np.clip(np.concatenate([rgb,alpha[...,None]],-1)*255,0,255));Image.fromarray(rgba).save(d/'cap-night-observed-rgba.png')
# Explicit inferred fallback based on robust observed per-height radiance;
# smooth cylindrical completion, conditioned on actual cap geometry symmetry.
# No claim of specific unseen surface color or actual luminaire placement.
m=total>0;hmed=np.array([np.median(rgb[j,m[j]],axis=0) if m[j].sum()>20 else target for j in range(H)]);hmed=gaussian_filter(hmed,(13,0));fallback=np.broadcast_to(hmed[:,None,:]*.82,rgb.shape).copy()
base=gaussian_filter(alpha,(3,6),mode='wrap');# feather texture against inferred lightmap
fused=fallback*(1-base[...,None])+rgb*base[...,None];fused=np.clip(fused,0,1);Image.fromarray(np.uint8(fused*255)).save(d/'cap-night-completed-lightmap.png')
rep={'sourceSamples':rows,'bothViewTexels':int(over.sum()),'uniqueSupportedTexels':int((total>0).sum()),'totalTexels':W*H,'relativeSourceBrightnessGain':gain,'trainingTargetSRGB':target.tolist(),'inferredCompletionTexels':int((total<=0).sum()),'limits':'Source-aligned measured cap only; back or obscured UVs are unsupported. Source masks conservative; separate 2026 training dome color calibrates two 2025 states. Completed lightmap fallback explicitly inferred from observed vertical profile, not an exact backside survey or photometry. No reserve colors used, render actual candidate needed.'}
(d/'cap-1244-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
