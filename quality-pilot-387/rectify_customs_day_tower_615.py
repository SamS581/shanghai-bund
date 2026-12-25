"""Rectify true native daylight faces onto the measured rectangular tower.
Manual four-corner source-plane alignment improves upon global camera-only
projection; date/lighting differ. Mask foreground roof and measured clock
disk region rather than project them into fake stone geometry."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
cv2.setNumThreads(1)
p=Path('quality-pilot-387');out=p/'customs-tower-native-614'
# Quad order U0/top,U1/top,U1/bottom,U0/bottom. World orientation is chosen
# consistently with the physical face coordinates from bake 614.
north='commons-day-568/customs-2024-2.jpg';south='commons-walk-572/hsbc-walk-3.jpg'
spec={
'clock-east':(north,(600,800),[(333.75,332.75),(301.25,346.5),(301.5,404.5),(334.25,390.5)],0),
'clock-north':(north,(600,800),[(387.25,341.75),(333.75,332.75),(334.25,390.5),(388.5,397.75)],0),
'clock-south':(south,(1200,800),[(431,190.8),(389,191),(389,233.5),(431.5,231.5)],0),
'shaft-east':(north,(600,800),[(332.5,410.5),(290.75,423.5),(290.75,465.6),(333.75,449.0)],.21),
'shaft-north':(north,(600,800),[(402,417),(332.5,410.5),(333.75,449.0),(402,452.0)],.16),
'shaft-south':(south,(1200,800),[(438,249),(381,253),(381,277.5),(438,279.5)],.13)
}
W,H=420,420;y,x=np.mgrid[:H,:W];u=(x+.5)/W;v=1-(y+.5)/H;report={}
for name,(src,sz,quad,cut) in spec.items():
 im=np.asarray(ImageOps.exif_transpose(Image.open(p/src)).convert('RGB'));h,w=im.shape[:2]
 q=np.array(quad,'f4')*np.array([w/sz[0],h/sz[1]],'f4');T=cv2.getPerspectiveTransform(q,np.array([[0,0],[W-1,0],[W-1,H-1],[0,H-1]],'f4'));rgb=cv2.warpPerspective(im,T,(W,H),flags=cv2.INTER_CUBIC)
 edge=np.clip(np.minimum.reduce([u,1-u,v,1-v])/.018,0,1)
 if cut:edge*=np.clip((v-cut)/.065,0,1)
 # Remove external lamp and foreground ledge around shared vertical edge
 # specifically on the visible lower east face (most obstructed at U0).
 if name=='shaft-east':edge*=1.-np.clip((.31-u)/.10,0,1)*np.clip((.40-v)/.13,0,1)
 if name=='shaft-south':edge*=1.-np.clip((.25-u)/.12,0,1)*np.clip((.30-v)/.10,0,1)
 # Approximate albedo from photo; normalize cast using robust stone median
 # excluding dark window recesses and bright dial, preserve detail.
 a=rgb.astype('f4')/255;lum=a@np.array([.2126,.7152,.0722],'f4');valid=(edge>.9)&(lum>np.percentile(lum[edge>.9],45))&(lum<np.percentile(lum[edge>.9],85))
 med=np.median(a[valid],axis=0);target=np.array([.50,.465,.41]);gain=np.clip(target/np.maximum(med,.10),.72,1.9);albedo=np.clip(a*gain,0,1)
 # Actual source tone vs approximate normalized material; source photo not
 # a measured BRDF. Render physical material and test translated viewpoints.
 alpha=edge
 if name.startswith('clock'):
  # Actual clock plate appears within centered circle. Do not erase the frame
  # from the source; new explicit disk covers the central physical region.
  pass
 rgba=np.dstack([rgb,np.uint8(np.clip(alpha,0,1)*255)]);al=np.dstack([np.uint8(albedo*255),np.uint8(np.clip(alpha,0,1)*255)])
 Image.fromarray(rgba).save(out/f'{name}-day-observed.png');Image.fromarray(al).save(out/f'{name}-albedo.png')
 report[name]={'source':src,'sourceNativeSize':[w,h],'sourceQuadNativePx':q.tolist(),'selectedStoneMedianSRGB':med.tolist(),'albedoGain':gain.tolist(),'supportedTexels':int((alpha>.05).sum()),'limits':'Source manual quadrilateral perspective rectification; lower occluded roof excluded; modeled material albedo estimated via photometric gain, not measured reflectance.'}
(out/'day-rectification-615-private.json').write_text(json.dumps(report,indent=2))
o=Image.new('RGB',(900,640),(35,35,35));d=ImageDraw.Draw(o)
for i,k in enumerate(spec):
 a=Image.open(out/f'{k}-albedo.png');a.thumbnail((300,300));x=i%3*300;y=i//3*320;o.paste(a,(x,y+20),a);d.text((x+5,y+4),k,fill='white')
o.save(out/'day-atlas-preview-private.jpg',quality=95)
