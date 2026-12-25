"""High-detail observed lantern radiance from the two training archive
photos, clipped around the actual upper lantern. Exclude flag/sky and
separate clock roof. Approximate modern intensity by uniform bounded
linear scale; retain real white-vs-warm colour variations."""
from pathlib import Path
from PIL import Image
import cv2,numpy as np,json
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'customs-night-flank-909';o=p/'customs-tower-night-949';Q=json.load(open(d/'camera-910-private.json'))
polys={'north-train':[(705,152),(735,134),(770,147),(772,197),(792,218),(792,242),(699,241),(690,225),(686,211),(705,196)],
'south-train':[(381,79),(416,62),(450,80),(451,124),(465,146),(466,175),(358,174),(354,158),(359,131),(377,121)]}
rows=[]
for k,P in polys.items():
 q=Q[k];assert q['role']=='training colors only';im=np.asarray(Image.open(d/q['file']).convert('RGB'));h,w=im.shape[:2];mask=np.zeros((1000,1500),'u1');cv2.fillPoly(mask,[np.array(P,'i4')],255);mask=cv2.erode(mask,np.ones((5,5),'u1'));mask=cv2.GaussianBlur(mask,(7,7),1.3)
 mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_LINEAR);A=im.astype('f4')/255;L=np.where(A<=.04045,A/12.92,((A+.055)/1.055)**2.4);L*=.47;B=np.where(L<=.0031308,12.92*L,1.055*L**(1/2.4)-.055);B[mask==0]=0
 f=k+'-lantern-950-rgba.png';Image.fromarray(np.dstack([(np.clip(B,0,1)*255+.5).astype('u1'),mask])).save(o/f);rows.append({'key':k,'file':f,'C':q['C'],'R':q['R'],'focalPx':q['focalPx'],'opaqueNativePixels':int((mask>200).sum())})
(o/'lantern-950-private.json').write_text(json.dumps(rows,indent=2));print([(q['key'],q['opaqueNativePixels']) for q in rows])
