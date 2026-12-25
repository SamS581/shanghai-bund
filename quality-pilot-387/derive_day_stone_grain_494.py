"""Training-only native daylight stone microtexture. Rectify six manually
selected clean, diffuse-lit interior slab samples onto measured ground. Remove
low-frequency lighting; preserve real relative granular variation. Repeated
texture is material-style detail, not claimed as site-specific measured geometry."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'north-day-sources-472';q=json.load(open(d/'manifest.json'))['sources'];g=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];out=p/'day-grain-494';out.mkdir(exist_ok=True)
def ground(x,z):
 a,b,c=g['planeYXZ'];y=a*x+b*z+c
 for k in g['planeBands']:
  a,b,c=k['planeYXZ'];lo,hi=k['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
# Interior stone coordinates explicitly away from joints/people/dark bands.
pick=[(0,440,1050),(1,340,1040),(2,700,1040),(3,730,1050),(4,790,1070),(5,1130,1050)]
W=128;span=.52;m=(np.arange(W)+.5)/W-.5;U,V=np.meshgrid(m*span,m*span);Patches=[];records=[]
for i,u,v in pick:
 s=q[i];I=np.array(Image.open(s['sourceFile']).convert('RGB'));H,Wi=I.shape[:2];fx,fy,cx,cy=np.array(s['intrinsicsNormalized'])*[Wi,H,Wi,H];C=np.array(s['cameraWorldM']);R=np.array(s['rotationWorldToCamera']);ray=np.array([(u-cx)/fx,(v-cy)/fy,1.])@R;hit=C+ray*((ground(C[0],C[2])-C[1])/ray[1])
 for _ in range(4):hit=C+ray*((ground(hit[0],hit[2])-C[1])/ray[1])
 X=hit[0]+U;Z=hit[2]+V;P=np.stack([X,ground(X,Z),Z],-1);A=(P-C)@R.T;px=(A[...,0]/A[...,2]*fx+cx).astype('f4');py=(A[...,1]/A[...,2]*fy+cy).astype('f4');J=cv2.remap(I,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
 Image.fromarray(J).save(out/f'raw-{i}.png');lum=(J.astype('f4')/255.)**2.2;lum=lum@np.array([.2126,.7152,.0722],'f4');blur=cv2.GaussianBlur(lum,(0,0),9.0);ratio=lum/np.maximum(blur,.005);ratio=np.clip(ratio,.58,1.42);ratio=ratio/np.median(ratio);Patches.append(ratio)
 records.append({'source':i,'rangePx':[float(px.min()),float(py.min()),float(px.max()),float(py.max())],'rmsRelativeVariation':float(np.std(ratio))})
# Mirror seam boundaries to remove any discontinuity without adding synthetic grain.
# Multiple measured patches provide distinct local material texture.
canvas=np.block([[Patches[0],Patches[1],Patches[2]],[Patches[3],Patches[4],Patches[5]]]);H,Wi=canvas.shape;edge=10
for x in [W,2*W]:
 t=np.linspace(0,1,2*edge)[None,:];a=canvas[:,x-edge:x+edge].copy();b=np.concatenate([a[:,:edge][:,::-1],a[:,edge:][:,::-1]],axis=1);canvas[:,x-edge:x+edge]=a*(1-np.sin(np.pi*t)**2*.5)+b*(np.sin(np.pi*t)**2*.5)
# Periodic mirror tiles guarantee continuous outer edges in repeated material.
canvas=np.concatenate([canvas,canvas[:,::-1]],axis=1);canvas=np.concatenate([canvas,canvas[::-1,:]],axis=0)
# Noncolor texture stores bounded material multiplier. 0.5 == unity.
Image.fromarray(np.uint8(np.clip(canvas*.5,0,1)*255+.5)).save(out/'diffuse-relative-grain.png')
report={'patches':records,'patchExtentM':span,'texelM':span/W,'tileExtentM':[span*6,span*4],'tileSize':list(canvas.shape[::-1]),'linearRelativeRMS':float(np.std(canvas)),'source':'filipb Mapillary CC BY-SA 4.0; actual 6 calibrated daylight training photos, raw stone patches not holdouts','limits':'Repeated material-style high-frequency relative albedo. Not site-specific slab texture, no reconstructed depth or measured BRDF.'}
(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
sheet=Image.new('RGB',(3*256,2*282),'#1a232d');dr=ImageDraw.Draw(sheet)
for i in range(6):x=i%3*256;y=i//3*282;sheet.paste(Image.open(out/f'raw-{i}.png').resize((256,256)),(x,y+26));dr.text((x+5,y+5),str(i)+' source stone sample',fill='white')
sheet.save(out/'samples.jpg',quality=92)
