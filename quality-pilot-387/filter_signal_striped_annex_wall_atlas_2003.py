"""Keep visible source wall pixels; suppress dark neutral branch occlusion
outside actual source-aligned window rectangles, leaving underlying physical
material visible at removed texels. Never invent photo detail."""
from pathlib import Path
import cv2,numpy as np,json
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');im=cv2.imread(str(R/'northern-striped-annex-native-rectified-private.png'),cv2.IMREAD_UNCHANGED);Q=np.load(R/'northern-striped-annex-native-atlas-plane-private.npz');a=im[...,3].astype(float)/255;rgb=im[...,[2,1,0]].astype(float)/255;r,g,b=rgb.transpose(2,0,1);l=rgb@np.array([.2126,.7152,.0722]);H,W=a.shape;u,y=np.meshgrid(float(Q['u0'])+(np.arange(W)+.5)/W*float(Q['u1']-Q['u0']),float(Q['y1'])-(np.arange(H)+.5)/H*float(Q['y1']-Q['y0']))
windows=(((u>-4.72)&(u<-3.00))|((u>.32)&(u<1.83)))&(((y>-1.45)&(y<1.78))|(y<-2.60));wallvalid=(l>.27)|((r>g*1.06)&(r>b*1.06)&(l>.12));mask=(a>.05)&(wallvalid|windows);a*=mask;im[...,3]=np.rint(a*255).astype(np.uint8);cv2.imwrite(str(R/'northern-striped-annex-wall-clean-atlas-private.png'),im)
pub={'limits':'Capture color threshold suppresses dark neutral branches outside source-window region; leaves uncertain texels transparent. Remaining source atmospheric and occlusion errors possible.','retainedCoverageFraction':float((a>.05).mean()),'removedPreviouslyAgreedTexels':int(((Q['agreement']>=2)&~mask).sum())}
(R/'northern-striped-annex-wall-clean-public.json').write_text(json.dumps(pub,indent=2));print(pub)
