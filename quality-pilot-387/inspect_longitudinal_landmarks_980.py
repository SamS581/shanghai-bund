"""Native-source diagnostic projection of mapped south buildings with
independently corroborated depths. Map footprint, candidate heights and
cross-supported sample overlay, not a fitted silhouette or actual render."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'longitudinal-map-979';a=p/'longitudinal-far-976'
r=json.load(open(d/'association-979-public.json'))
q=[v for v in r['rows'] if v['strictMappedAssociation'] and not v['existingPackedObjectNameHit']]
assert len(q)==2
fs=sorted(a.glob('south-*-depth-private.npz'));out=Image.new('RGB',(1000,3*520),'#222');dr=ImageDraw.Draw(out)
for row,f in enumerate(fs):
 m=np.load(f);C=m['C'];R=m['R'];F=float(m['F']);H,W=m['crossSupported'].shape
 k=f.name.replace('-depth-private.npz','');raw=Image.open(a/(k+'-crop-private.jpg')).convert('RGB');img=raw.resize((1000,500));g=ImageDraw.Draw(img)
 def project(P):
  V=(np.asarray(P)-C)@R.T;return (V[:,:2]/np.maximum(V[:,2,None],.01)*F+[W/2-.5,H/2-.5])*1.25
 for ob,col in zip(q,['#ff3838','#ffff45']):
  P=np.asarray(ob['footprintXZ']);lo=np.c_[P[:,0],np.full(len(P),-3.4),P[:,1]];hi=lo.copy();hi[:,1]=ob['sampleHeight10_50_90M'][2];a0=project(lo);a1=project(hi)
  g.line([tuple(x) for x in np.vstack((a0,a0[0]))],fill=col,width=2);g.line([tuple(x) for x in np.vstack((a1,a1[0]))],fill=col,width=2)
  for aa,bb in zip(a0,a1):g.line([tuple(aa),tuple(bb)],fill=col,width=1)
  x,y=np.mean(a1,axis=0);g.text((x+3,y-9),str(ob['id']),fill=col,stroke_width=1,stroke_fill='black')
 out.paste(img,(0,row*520));dr.text((4,row*520+502),f'native TRAIN station {C[2]:.1f} m | red finance, yellow Orient | trial top=90th percentile supported heights',fill='white')
out.save(d/'south-landmark-projection-980-private.jpg',quality=95)
