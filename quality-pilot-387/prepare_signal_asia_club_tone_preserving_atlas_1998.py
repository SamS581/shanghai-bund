"""Avoid replacing sharp existing facade detail with lower-resolution
source projection. Transfer only a bounded low-frequency tone correction
from the corroborated source atlas, preserving the original detail and
unobserved pixels. This is inferred appearance, not material albedo."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.loads((R/'asia-club-native-atlas-public.json').read_text())['walls'];rep={}
for g,info in D.items():
 old=np.asarray(Image.open(R/f'asia-club-wall{g}-prior-atlas-private.png').convert('RGB'),np.float32)/255
 src=np.asarray(Image.open(R/f'asia-club-wall{g}-native-atlas-candidate-private.png').convert('RGB'),np.float32)/255;a=np.asarray(Image.open(R/f'asia-club-wall{g}-native-atlas-support-private.png').convert('L'),np.float32)/255;assert old.shape==src.shape
 # Use very broad ratio of source-corrected and original color, never
 # copy source windows or blurred geometry. Weighted blur prevents
 # an unobserved patch from leaking into a correction.
 sigma=max(old.shape[:2])*.025;den=cv2.GaussianBlur(a,(0,0),sigma);ratio=np.log(np.maximum(src,.06)/np.maximum(old,.06));smooth=cv2.GaussianBlur(ratio*a[...,None],(0,0),sigma)/np.maximum(den[...,None],.015);smooth=np.clip(smooth,-.28,.28)
 feather=np.minimum(den/.36,1)*np.minimum(a/.4,1);res=np.clip(old*np.exp(.75*smooth*feather[...,None]),0,1);out=np.uint8(np.rint(res*255));out[a==0]=np.uint8(np.rint(old[a==0]*255))
 Image.fromarray(out).save(R/f'asia-club-wall{g}-tone-atlas-candidate-private.png')
 rep[g]={'outputPixels':[old.shape[1],old.shape[0]],'sourceSupportFraction':float(np.mean(a>0)),'meanAbsoluteEncodedChange':float(np.mean(np.abs(res-old))),'ratioBounds':[float(np.min(np.exp(.75*smooth))),float(np.max(np.exp(.75*smooth)))]};print(g,rep[g],flush=True)
(R/'asia-club-tone-atlas-public.json').write_text(json.dumps({'limits':'Low-frequency color correction only, derived from independently corroborated training source appearance. Exact original image detail retained outside observed support; no direct photographic projection selected.','walls':rep},indent=2))
