"""Measure fixed proxy projection on the independently dated 2026 source.
The same approximate source pose and contemporary illumination are used in
both renders. No claim of full scene reconstruction or held-out camera fit."""
from pathlib import Path
import numpy as np,json
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');P=R/'heritage-night-public-references'
d=json.load(open(P/'hsbc-customs-contemporary-fit-private.json'));C=np.array(d['position']);Q=np.array(d['frame']);w,h=d['sourceResolution'];f=d['parameters'][3]
a=json.load(open(R/'north-context-visible-actors-audit-private.json'))['objects']['1651 mapped city proxy context'];V=np.array(a['vertices']);F=a['faces'];pts=V[np.unique([i for k in range(24351,24361)for i in F[k]])];q=(pts-C)@Q;xy=np.array([w/2,h/2])+q[:,:2]/q[:,2,None]*[f,-f]
lo=np.floor(xy.min(0)).astype(int);hi=np.ceil(xy.max(0)).astype(int);x,y=lo;x1,y1=hi
def im(p):return np.array(Image.open(p).convert('RGB').resize((w,h)),np.float32)/255
source=im(P/'bund-2026-dvtor8303.jpg');before=im(R/'distant-scenic-lamps-2026-extended-prior-actual-private.png');after=im(R/'distant-scenic-lamps-2026-extended-candidate-actual-private.png');target=source[y:y1,x:x1]
res=dict(pixels=int(target.shape[0]*target.shape[1]),priorMAE=float(np.abs(before[y:y1,x:x1]-target).mean()),candidateMAE=float(np.abs(after[y:y1,x:x1]-target).mean()),meanChanged=float(np.abs(after-before).mean()),limits='Bounded source-camera projection of the removed component; source fit approximate, other lower facade and seawall appearance incomplete.')
print(json.dumps(res));(R/'heritage-recovered-south-proxy-comparison-private.json').write_text(json.dumps(res,indent=2))

