"""Approximate 2026 night source radiance palette for separate physical
tower materials. Only six predeclared geometry training photos; source
pixel samples, no absolute luminance or lighting survey. Distinguish
magenta/blue show states, do not mix appearance-reserve colors."""
import json,numpy as np,cv2
from pathlib import Path
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-night-colors-1550';D.mkdir(exist_ok=True);a=json.load(open(P/'pearl-ring-tower-calibration-1529/crops-1529-private.json'));b=json.load(open(P/'pearl-ring-tower-calibration-1529/tower-landmark-picks-1529-private.json'));picks=np.array(b['picks']);train=b['trainRoles'];files={f.stem:f for fo in(P/'original-panoramas-1497',P/'original-panoramas-1504')for f in fo.glob('*.jpg')};rows=[]
for i,q in enumerate(a):
 if not train[i]:continue
 im=cv2.imread(str(files[q['id']]),cv2.IMREAD_REDUCED_COLOR_4);H,W=im.shape[:2];x0=q['x0'];im=im[:,np.mod(np.arange(x0,x0+260),W),::-1].astype('f4')/255.
 tip,upper,lower=picks[i];# geometric scale from known upper/lower circle heights under approximate projection
 dy=lower[1]-upper[1];r=max(23.,.235*dy);shaft=[]
 for frac in [.20,.33,.46,.60,.73,.82]:
  y=int(round(upper[1]+frac*dy));x=int(round(upper[0]*(1-frac)+lower[0]*frac))
  for side in [-1,1]:
   xx=int(round(x+side*.30*r));shaft.append(im[y-2:y+3,xx-2:xx+3].reshape(-1,3))
 shaft=np.concatenate(shaft);# Source solid sphere bowl samples below equator.
 def patch(center,dx,dy,s=4):
  x=int(round(center[0]+dx));y=int(round(center[1]+dy));return im[y-s:y+s+1,x-s:x+s+1].reshape(-1,3)
 silver=np.concatenate([patch(lower,dx*r,.55*r)for dx in [-.43,0,.43]]+[patch(upper,dx*r,.46*r)for dx in [-.42,0,.42]])
 glass=np.concatenate([patch(lower,dx*r,-.42*r)for dx in [-.5,0,.5]]+[patch(upper,dx*r,-.42*r)for dx in [-.45,0,.45]])
 sky=np.concatenate([patch(upper,-2.2*r,-.4*r),patch(upper,2.2*r,-.4*r)]) if upper[0]+2.2*r<255 and upper[0]-2.2*r>5 else patch(upper,-1.6*r,-.4*r)
 tiprgb=patch(tip,0,4,2);bulb=glass[np.mean(glass,axis=1)>np.quantile(np.mean(glass,axis=1),.90)]
 phase='blue'if np.median(shaft[:,2])>1.3*np.median(shaft[:,0])else'magenta'
 def stats(s):return {'median':np.median(s,axis=0).tolist(),'q25':np.quantile(s,.25,axis=0).tolist(),'q75':np.quantile(s,.75,axis=0).tolist()}
 rows.append({'trainIndex':i,'phase':phase,'shaft':stats(shaft),'silverBowl':stats(silver),'glazedBand':stats(glass),'sky':stats(sky),'brightNode':stats(bulb),'antennaTip':stats(tiprgb)})
def palette(phase):
 s=[q for q in rows if q['phase']==phase];return {k:{p:np.median([q[k][p]for q in s],axis=0).tolist()for p in ['median','q25','q75']}for k in ['shaft','silverBowl','glazedBand','sky','brightNode','antennaTip']}if s else {}
rep={'trainingPhotoCount':len(rows),'magentaPhaseCount':sum(q['phase']=='magenta'for q in rows),'bluePhaseCount':sum(q['phase']=='blue'for q in rows),'rows':rows,'magentaPaletteSRGB':palette('magenta'),'bluePaletteSRGB':palette('blue'),'limits':'Approximate manually located region source sRGB radiance, not albedo or absolute luminance. Color palette only from training photos. Source lighting changes and exposure differ; compensate with actual physical render checks.'}
(D/'pearl-night-colors-1550-public.json').write_text(json.dumps(rep,indent=2));print(rep['magentaPaletteSRGB'],flush=True)
