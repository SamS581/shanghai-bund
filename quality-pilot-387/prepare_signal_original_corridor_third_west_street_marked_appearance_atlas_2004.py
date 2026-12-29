"""Training-only source color agreement on existing approximate street
ground. Local masked texture, not road depth reconstruction. Require
multiple independent cameras in a bounded XY cell; no invented coverage."""
import numpy as np,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt,gaussian_filter
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=np.load(R/'original-corridor-third-west-street-marked-appearance-hits-private.npz');P=D['world'];views=D['view'];colors=D['color'].astype(float)/255;names=D['name'];res=.75;out=[]
for i,name in enumerate(np.unique(names)):
 m=names==name
 if m.sum()<120 or len(set(views[m]))<3:continue
 p=P[m];c=colors[m];f=views[m];lo=np.floor(p[:,:2].min(0)/res)*res;hi=np.ceil(p[:,:2].max(0)/res)*res+res;sz=np.ceil((hi-lo)/res).astype(int)
 if max(sz)>600 or min(sz)<2:continue
 key=((p[:,:2]-lo)/res).astype(int);code=key[:,0]+sz[0]*key[:,1];tex=np.zeros((sz[1],sz[0],3),float);mask=np.zeros((sz[1],sz[0]),float)
 for k in np.unique(code):
  q=code==k
  if len(set(f[q]))<3:continue
  med=np.median(c[q],0);good=q&(np.mean(abs(c-med),1)<.12)
  if len(set(f[good]))<3:continue
  tex[k//sz[0],k%sz[0]]=np.median(c[good],0);mask[k//sz[0],k%sz[0]]=1
 count=int(mask.sum())
 if count<60:continue
 d,source=distance_transform_edt(mask==0,return_indices=True);fill=(d<=2.2);tex=tex[source[0],source[1]];alpha=np.where(fill,np.exp(-.5*(d/1.45)**2),0.);alpha=gaussian_filter(alpha,.3)
 Image.fromarray(np.uint8(np.clip(tex[::-1]*255,0,255))).save(R/f'original-corridor-third-west-street-marked-appearance-{i}-atlas-private.jpg',quality=95);Image.fromarray(np.uint8(np.clip(alpha[::-1]*255,0,255))).save(R/f'original-corridor-third-west-street-marked-appearance-{i}-mask-private.png')
 out.append(dict(index=i,object=str(name),boundsXY=[lo.tolist(),hi.tolist()],gridStepM=res,dimensions=sz.tolist(),directSupportedCells=count,sourceSamples=int(m.sum()),trainingViews=len(set(f)),directSupportedM2=count*res*res,interpolatedBoundedM2=int(fill.sum())*res*res))
(R/'original-corridor-third-west-street-marked-appearance-atlas-metrics-private.json').write_text(json.dumps(out,indent=2));print('supported street appearance layers',len(out),'supported area',sum(x['directSupportedM2']for x in out))
