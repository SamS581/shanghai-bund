"""Frozen source main-canopy silhouette metrics and actual image comparison.
Mask is source photo color segmentation, not measured canopy geometry."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import binary_closing,binary_opening,binary_dilation,label
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};out=[]
def green(a):
 rr,g,b=a.transpose(2,0,1);return (g>rr*.82)&(g>b+.018)&(g<.38)&(g>.035)
for i in [52,60,72,88]:
 q=cs[i];source=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg").convert('RGB')).astype(float)/255;m=green(source);m[:140]=False;m[320:]=False;m[:,400:]=False;m=binary_closing(m,iterations=3);m=binary_opening(m,iterations=2);lab,n=label(m);counts=np.bincount(lab.ravel());counts[0]=0;m=lab==np.argmax(counts);mask=np.asarray(Image.fromarray(np.uint8(m)*255).resize((900,360),Image.Resampling.NEAREST))>0;src=np.asarray(Image.fromarray(np.uint8(source*255)).resize((900,360))).astype(float)/255
 old=np.asarray(Image.open(R/f'northern-missing-skyline-{i}-actual-private.png').convert('RGB')).astype(float)/255
 for key in ['canopy-verge','canopy-verge-dense']:
  p=R/f'northern-missing-skyline-{i}-{key}-private.png'
  if not p.exists():continue
  new=np.asarray(Image.open(p).convert('RGB')).astype(float)/255
  # The source main-canopy segment is independent from candidate output.
  e=np.abs(old[mask]-src[mask]).mean();f=np.abs(new[mask]-src[mask]).mean()
  # Green cover in main mask, plus green leakage just outside source mask.
  shell=binary_dilation(mask,iterations=12)&~mask
  go,gn=green(old),green(new)
  out.append(dict(row=i,part=q['part'],variant=key,pixels=int(mask.sum()),before=float(e),after=float(f),reduction=float(1-f/e),greenSource=float(green(src)[mask].mean()),greenOld=float(go[mask].mean()),greenNew=float(gn[mask].mean()),nearbyOutsideGreenOld=float(go[shell].mean()),nearbyOutsideGreenNew=float(gn[shell].mean()),nearbyOutsideGreenSource=float(green(src)[shell].mean())))
(R/'northern-canopy-verge-actual-metrics-private.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
