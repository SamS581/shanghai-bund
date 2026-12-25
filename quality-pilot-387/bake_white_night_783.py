"""2024 licensed original night photograph of the exact white frontage.
Map source-visible walls/glazing to measured window plane. Use static
clear facade above near tree/lamp occlusions, leave uncertain lower wall
to physical material. Actual color, geometry fixed. No holdout read."""
from pathlib import Path
import cv2,numpy as np,json,hashlib
from PIL import Image,ImageDraw
p=Path('quality-pilot-387'); d=p/'night-west-783'; m=json.load(open(p/'white-facade-front-707/window-axes-708-private.json'));t=json.load(open(p/'white-facade-front-707/front-native-710-private.json'));n=np.array(m['windowAxesAlongM']);Y=[m['upperWindowCenterY'],m['lowerWindowCenterY']]
W=np.array([[k,y] for y in Y for k in n],np.float32)
uv=np.array([[5468,2698],[5506,2697],[5544,2697],[5582,2696],[5620,2696],[5658,2696],[5697,2695],[5735,2695],[5773,2695],[5470,2767],[5508,2767],[5546,2766],[5584,2767],[5622,2767],[5660,2767],[5699,2763],[5737,2763],[5775,2763]],np.float32)
te=np.array([2,6,11,15]);tr=np.array([i for i in range(len(W)) if i not in te]); H,_=cv2.findHomography(W[tr],uv[tr]);pred=cv2.perspectiveTransform(W[None],H)[0];err=np.linalg.norm(pred-uv,axis=1);H,_=cv2.findHomography(W,uv)
src=d/'lloyd-tudor-2024.jpg';img=np.asarray(Image.open(src).convert('RGB'));assert img.shape[:2]==(3957,5936);assert hashlib.sha1(src.read_bytes()).hexdigest()=='a01428bfc54e4ce9d7fb12c9acfa998e31b6e9d9'
n0,n1=t['alongRangeM']; y0,y1=t['heightRangeM'];w,h=768,768;X,Y=np.meshgrid(np.linspace(n0,n1,w,endpoint=False)+(n1-n0)/(2*w),np.linspace(y1,y0,h,endpoint=False)-(y1-y0)/(2*h));P=np.stack([X,Y],-1).astype('f4');U=cv2.perspectiveTransform(P,H);rgba=cv2.remap(img,U[...,0],U[...,1],cv2.INTER_CUBIC)
# Tree and promenade lamp flare in lower-left; mask conservatively. Roof
# parapet source colored only below coping. Lower right has clear glazing.
inside=(U[...,0]>5442)&(U[...,0]<5801)&(U[...,1]>2660)&(U[...,1]<2916)
inside&=~((U[...,0]<5554)&(U[...,1]>2856))
inside&=~((U[...,0]<5584)&(U[...,1]>2882))
alpha=np.uint8(np.clip(cv2.distanceTransform(inside.astype('u1'),cv2.DIST_L2,3)/12,0,1)*255)
Image.fromarray(np.dstack([rgba,alpha])).save(d/'actual-white-night-783-rgba.png')
crop=Image.fromarray(img).crop((5430,2620,5810,2960)).resize((1140,1020));dr=ImageDraw.Draw(crop)
for i,(x,y) in enumerate(uv):
 a=(x-5430)*3;b=(y-2620)*3;c='lime' if i in te else 'yellow';dr.ellipse((a-4,b-4,a+4,b+4),outline=c,width=2)
crop.save(d/'white-night-source-landmarks-private.jpg',quality=92)
rep={'source':'The Bund, Shanghai at night.jpg, Lloyd Tudor, 13 Feb 2024, CC BY-SA 4.0','sourcePage':'https://commons.wikimedia.org/wiki/File:The_Bund,_Shanghai_at_night.jpg','sourceOriginal':'https://upload.wikimedia.org/wikipedia/commons/d/d4/The_Bund%2C_Shanghai_at_night.jpg','sourceSHA1':hashlib.sha1(src.read_bytes()).hexdigest(),'sourceSize':[5936,3957],'trainingLandmarks':len(tr),'reservedLandmarks':len(te),'reservedMedianPx':float(np.median(err[te])),'reservedMaxPx':float(err[te].max()),'trainedMedianPx':float(np.median(err[tr])),'nonzeroAtlasPixels':int((alpha>0).sum()),'sourceWidthApproxPx':359,'sourceHeightApproxPx':256,'limits':'Photographic 2024 nighttime facade appearance from opposite bank, native detail limited, varying lighting/exposure. Reserved features not whole-photo holdout. Exclude lower-left tree/lamp flare and lower pavement. Derived texture CC BY-SA 4.0.'};(d/'white-night-783-public.json').write_text(json.dumps(rep,indent=2));print(rep)
