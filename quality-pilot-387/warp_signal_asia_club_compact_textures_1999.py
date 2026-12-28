"""Apply the same bounded source-feature warp to each existing sharp mode
atlas. Inverse sampling preserves image resolution and exact unwarped
pixels; no new photo projection, no invented architectural detail."""
from pathlib import Path
import cv2,numpy as np,json
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');q=np.load(R/'asia-club-wall0-relief-compact-warp-private.npz');flow=q['flow'];rep={}
for mode in ('dusk','day','night'):
 old=np.asarray(Image.open(R/f'asia-club-wall0-relief-{mode}-base-private.png').convert('RGB'))
 h,w=old.shape[:2];u,v=np.meshgrid((np.arange(w,dtype=np.float32)+.5)/w,1-(np.arange(h,dtype=np.float32)+.5)/h);a=u.copy();b=v.copy()
 for _ in range(10):
  f=cv2.remap(flow,a*256,b*256,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);a=u-f[...,0];b=v-f[...,1]
 mx=a*w-.5;my=(1-b)*h-.5
 out=cv2.remap(old,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
 stay=(np.abs(a-u)*w<.07)&(np.abs(b-v)*h<.07);out[stay]=old[stay]
 Image.fromarray(out).save(R/f'asia-club-wall0-relief-{mode}-compact-warped-private.png')
 rep[mode]={'resolution':[w,h],'changedFraction':float(np.mean(~stay)),'maximumImageDisplacementPx':float(np.max(np.hypot((a-u)*w,(b-v)*h))),'meanEncodedAbsoluteChange':float(np.mean(np.abs(out.astype(float)-old.astype(float)))/255)}
 print(mode,rep[mode],flush=True)
(R/'asia-club-wall0-relief-compact-textures-public.json').write_text(json.dumps({'limits':'Deterministic nonfolding in-plane image warp of existing sharp mode atlases. No new texture generation or direct photograph projection.','modes':rep},indent=2))
