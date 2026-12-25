"""Select source-observed joint-free subpatches after inspecting native
rectified samples. Compose a seamless relative-reflectance detail tile.
No generated grain, no baked people/shadows, no geometry inference."""
import numpy as np,cv2,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/native-grain-495');refs=[(3,0,68),(4,38,32),(5,65,23),(6,35,35),(7,9,36),(2,10,70)];N=84;patches=[];rows=[]
for i,x,y in refs:
 J=np.array(Image.open(p/f'raw-{i}.png').convert('RGB'))[y:y+N,x:x+N];L=(J.astype('f4')/255.)**2.2;L=L@np.array([.2126,.7152,.0722],'f4');lo=cv2.GaussianBlur(L,(0,0),9);R=L/np.maximum(lo,.005);R=R/np.median(R);R=np.clip(R,.67,1.33);patches.append(R);rows.append({'sample':i,'cropXY':[x,y,N,N],'relativeRMS':float(R.std())})
 # save actual subpatch for visual QA
 Image.fromarray(J).save(p/f'grain-selected-{i}.png')
# Raised cosine blending on 16 px overlap, preserving interior original values.
over=16;h=N*2-over;w=N*3-2*over;A=np.zeros((h,w),'f4');W=np.zeros_like(A)
for k,R in enumerate(patches):
 iy=k//3;ix=k%3;y=iy*(N-over);x=ix*(N-over);a=np.ones(N,'f4');b=np.ones(N,'f4');r=.5-.5*np.cos(np.linspace(0,np.pi,over))
 if ix>0:a[:over]=r
 if ix<2:a[-over:]=r[::-1]
 if iy>0:b[:over]=r
 if iy<1:b[-over:]=r[::-1]
 ww=b[:,None]*a[None,:];A[y:y+N,x:x+N]+=R*ww;W[y:y+N,x:x+N]+=ww
A/=np.maximum(W,1e-8)
# Mirror extends measured adjacent grain continuously across tile boundaries.
A=np.concatenate([A,A[:,::-1]],axis=1);A=np.concatenate([A,A[::-1,:]],axis=0)
A/=np.mean(A);Image.fromarray(np.uint8(np.clip(A*.5,0,1)*255+.5)).save(p/'stone-grain-relative.png')
rep={'samples':rows,'textureSize':list(A.shape[::-1]),'tileExtentM':(np.array(A.shape[::-1])*.55/160).tolist(),'relativeRMS':float(A.std()),'source':'Actual native training-only granite photo detail; Mapillary CC BY-SA 4.0','limits':'Repeated reflected material pattern, not a measured directional reflectance or spatially exact texture; diffuse variation only.'}
(p/'stone-grain-report.json').write_text(json.dumps(rep,indent=2));print(rep)
