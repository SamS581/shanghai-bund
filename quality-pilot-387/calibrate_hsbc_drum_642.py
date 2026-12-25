"""Refine observed drum face material: explicitly mask flag and pole on
2019 photo, use real daytime details while calibrating dusk tone from
clean original training views. Reject the foliage-contaminated dusk
faces rather than projecting tree/roof into stone. Physical fallback
where actual pixels are occluded."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387/hsbc-drum-native-641');report={}
med={}
for i in [0,6,7]:
 a=np.array(Image.open(p/f'face-{i}-dusk.png').convert('RGBA'),dtype='f4')/255.;lum=a[:,:,:3]@np.array([.2126,.7152,.0722]);good=(a[:,:,3]>.85)&(lum>.26)&(lum<.72);med[i]=np.median(a[:,:,:3][good],axis=0)
target=np.median(np.stack(list(med.values())),axis=0)
for i in [0,1,5,6,7]:
 file=p/f'face-{i}-albedo.png';a=np.array(Image.open(file).convert('RGBA'),dtype='f4')/255.;H,W=a.shape[:2];A=a[:,:,3];x,y=np.meshgrid(np.arange(W),np.arange(H))
 # Actual source 2019 face0 has foreground flag pole and cloth. Don't
 # create white vertical pole in a stone texture; explicit image-pixel mask.
 if i==0:
  bad=np.zeros(A.shape,'u1');cv2.line(bad,(138,66),(137,H-1),255,14);cv2.fillPoly(bad,[np.array([(121,112),(153,110),(161,H-1),(119,H-1)],'i4')],255);A*=1-cv2.GaussianBlur(bad.astype('f4')/255,(9,9),1.8)
 # Remove any remaining visible red flag pixels from all actual albedo.
 hsv=cv2.cvtColor(np.uint8(np.clip(a[:,:,:3],0,1)*255),cv2.COLOR_RGB2HSV);red=(((hsv[:,:,0]<12)|(hsv[:,:,0]>168))&(hsv[:,:,1]>85)&(hsv[:,:,2]>55)).astype('u1');red=cv2.dilate(red,np.ones((5,5),'u1'));A*=1-cv2.GaussianBlur(red.astype('f4'),(7,7),1.4)
 A=np.clip(A,0,1);rgb=a[:,:,:3];L=rgb@np.array([.2126,.7152,.0722]);good=(A>.90)&(L>.28)&(L<.73);m=np.median(rgb[good],axis=0);t=med.get(i,target);g=np.clip(t/np.maximum(m,.10),.7,1.45);du=np.clip(rgb*g,0,1)
 Image.fromarray(np.dstack([np.uint8(rgb*255),np.uint8(A*255)])).save(p/f'face-{i}-clean-albedo.png');Image.fromarray(np.dstack([np.uint8(du*255),np.uint8(A*255)])).save(p/f'face-{i}-calibrated-dusk.png')
 report[str(i)]={'calibratedFrom':'clean face actual training dusk' if i in med else 'shared actual clean faces, rejected contaminated direct view','stoneMedianDaySRGB':m.tolist(),'stoneMedianDuskSRGB':t.tolist(),'gain':g.tolist(),'supportedTexels':int((A>.05).sum())}
(p/'dusk-calibration-642-private.json').write_text(json.dumps({'faces':report,'limits':'Actual day material detail, tone calibrated only from clean real dusk source samples; masked flag/pole and excluded foliage. No heldout fitting; not calibrated reflectance.'},indent=2));print(json.dumps(report,indent=2))
