"""Rectify actual photographic ornamental octagonal drum onto measured
local face coordinates. Use calibrated native dusk training and licensed
day photos with manual actual facade corner quads; suppress red flags and
edge contamination. Unsupported faces retain physical stone."""
import cv2,numpy as np,json
from PIL import Image,ImageOps,ImageDraw
from pathlib import Path
cv2.setNumThreads(1);p=Path('quality-pilot-387');s=p/'hsbc-dome-619';out=p/'hsbc-drum-native-641';out.mkdir(exist_ok=True)
r=json.load(open(s/'drum-corner-fit-640-private.json'));T=np.array(r['topCornersWorldM']);B=np.array(r['bottomCornersWorldM']);C=np.array([*r['centerXZ']]);D={int(q['key'].replace('view-','')):q for q in json.load(open(s/'manifest.json'))['sources']}
W,H=448,256;yy,xx=np.mgrid[:H,:W];u=(xx+.5)/W;v=(yy+.5)/H;edge=np.clip(np.minimum.reduce([u,1-u,v,1-v])/.027,0,1)
def proj(X,q):
 v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];w,h=q['imageSize'];return v[:,:2]/v[:,2:]*[w*fx,h*fy]+[w*cx,h*cy]
def rectify(im,quad):
 Hm=cv2.getPerspectiveTransform(np.array(quad,'f4'),np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4'));rgb=cv2.warpPerspective(im,Hm,(W,H),flags=cv2.INTER_CUBIC)
 # Red flag, if projected into a masonry face, is a separate object.
 hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);red=(((hsv[:,:,0]<12)|(hsv[:,:,0]>168))&(hsv[:,:,1]>105)&(hsv[:,:,2]>70)).astype('u1');red=cv2.dilate(red,np.ones((7,7),'u1'));alpha=edge*(1-cv2.GaussianBlur(red.astype('f4'),(7,7),1.6));return rgb,np.clip(alpha,0,1)
def rgba(rgb,alpha):return np.dstack([rgb,np.uint8(alpha*255)])
dusk={};day={}
for i in range(8):
 j=(i+1)%8;P=np.array([T[i],T[j],B[j],B[i]]);center=P.mean(0);n=np.r_[center[0]-C[0],0,center[2]-C[1]];n/=np.linalg.norm(n);options=[]
 for z,q in D.items():
  cam=np.array(q['cameraWorldM']);ray=cam-center;ang=n@ray/np.linalg.norm(ray)
  if ang<.30:continue
  quad=proj(P,q);obs=r['observations'].get(str(z),{});rs=[]
  for a,(k,band) in enumerate([(i,0),(j,0),(j,1),(i,1)]):
   val=obs.get(str(k))
   if val and val[band] is not None:rs.append(np.array(val[band])-quad[a])
  corr=np.clip(np.median(rs,axis=0),-5,5) if rs else np.zeros(2);quad+=corr
  for a,(k,band) in enumerate([(i,0),(j,0),(j,1),(i,1)]):
   val=obs.get(str(k))
   if val and val[band] is not None:quad[a]=np.array(val[band])
  area=abs(cv2.contourArea(quad.astype('f4')));score=area*ang**1.1*(1+.10*len(rs));score*=.68 if z in (80,110,220) else 1.0
  options.append((score,z,quad,ang,len(rs),area))
 if not options:continue
 _,z,quad,angle,nobs,area=max(options,key=lambda x:x[0]);im=np.array(Image.open(s/f'view-{z}.jpg').convert('RGB'));rgb,alpha=rectify(im,quad);Image.fromarray(rgba(rgb,alpha)).save(out/f'face-{i}-dusk.png')
 dusk[str(i)]={'source':f'view-{z}','photoQuadPx':quad.tolist(),'directCornerSupport':nobs,'viewAngleCos':float(angle),'nativeProjectedAreaPx':float(area),'supportedTexels':int((alpha>.05).sum())}
# Actual native high-res public daytime quadrilateral correspondences. The
# verified absolute source fit had several-pixel to >20px local shifts, so
# re-rectify actual visible corner edges of measured individual faces.
spec={1:('commons-walk-572/hsbc-walk-3.jpg',(1200,800),[(100.5,210),(40,211),(40,239),(100,245)]),
0:('commons-walk-572/hsbc-walk-3.jpg',(1200,800),[(171,216),(100.5,210),(100,245),(170,251)]),
7:('commons-walk-572/hsbc-walk-3.jpg',(1200,800),[(208.5,228),(171,216),(170,251),(210,264)]),
6:('commons-day-568/customs-2024-2.jpg',(600,800),[(136,589),(91,590),(91,615),(136,616)]),
5:('commons-day-568/customs-2024-2.jpg',(600,800),[(177,594),(136,589),(136,616),(177,621)])}
for i,(src,sz,q) in spec.items():
 im=np.array(ImageOps.exif_transpose(Image.open(p/src)).convert('RGB'));h,w=im.shape[:2];quad=np.array(q,'f4')*[w/sz[0],h/sz[1]];rgb,alpha=rectify(im,quad)
 # Lower foreground occlusion on 2019 face1, retain only unoccluded portion.
 if i==1:alpha*=np.clip((.87-v)/.10,0,1)
 a=rgb.astype('f4')/255;lum=a@np.array([.2126,.7152,.0722]);valid=(alpha>.8)&(lum>np.percentile(lum[alpha>.8],45))&(lum<np.percentile(lum[alpha>.8],85));med=np.median(a[valid],axis=0);gain=np.clip(np.array([.48,.45,.40])/np.maximum(med,.12),.7,1.8);al=np.uint8(np.clip(a*gain,0,1)*255)
 Image.fromarray(rgba(rgb,alpha)).save(out/f'face-{i}-day.png');Image.fromarray(rgba(al,alpha)).save(out/f'face-{i}-albedo.png');day[str(i)]={'source':src,'credit':'Balon Greyjoy CC0' if '2019' in src or 'walk' in src else 'Nikolamikovic82 CC0','sourceQuadNativePx':quad.tolist(),'nativePhotoSize':[w,h],'stoneMedianSRGB':med.tolist(),'albedoGain':gain.tolist(),'supportedTexels':int((alpha>.05).sum())}
# Create day-albedo transfer only for dusk-observed face with no true day
# projection; report it explicitly (not actual daylight measurements).
for i in dusk:
 if i in day:continue
 a=np.array(Image.open(out/f'face-{i}-dusk.png').convert('RGBA'));rgb=a[:,:,:3].astype('f4')/255;alpha=a[:,:,3]/255;lum=rgb@np.array([.2126,.7152,.0722]);good=(alpha>.8)&(lum>np.percentile(lum[alpha>.8],45))&(lum<np.percentile(lum[alpha>.8],85));med=np.median(rgb[good],axis=0);al=np.uint8(np.clip(rgb*np.clip(np.array([.48,.45,.4])/np.maximum(med,.12),.7,1.8),0,1)*255);Image.fromarray(rgba(al,alpha)).save(out/f'face-{i}-albedo.png')
report={'dusk':dusk,'day':day,'limits':'Actual fixed octagonal face textures; source flag masked. True daylight source rectification available five faces, other observed faces approximate dusk-derived albedo, remaining faces generic masonry; no holdout color used.'};(out/'bake-report-private.json').write_text(json.dumps(report,indent=2))
o=Image.new('RGB',(1000,580),(24,24,24));d=ImageDraw.Draw(o)
for i in range(8):
 for j,name in enumerate(['dusk','albedo']):
  f=out/f'face-{i}-{name}.png'
  if not f.exists():continue
  a=Image.open(f);a.thumbnail((250,125));x=i%4*250;y=(i//4)*290+j*140;o.paste(a,(x,y+18),a);d.text((x+5,y+3),f'{i} {name}',fill='white')
o.save(out/'atlas-preview-private.jpg',quality=94);print('dusk faces',list(dusk),'real day faces',list(day))
