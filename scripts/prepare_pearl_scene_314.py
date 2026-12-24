"""Build localized, reversible CP313 tower integration on exact v307.
Only dusk far vertices in the calibrated tower replacement bounds are
removed. All other Gaussian records remain byte-identical; day/night original
far PLYs are untouched. Render shader uses same bounding region."""
import argparse,json,hashlib,shutil,struct
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);fs=a.out/'Full-scene';fs.mkdir(exist_ok=True)
m=json.load(open(a.base/'Full-scene/scene-manifest.json'));t=next(t for t in m['splat']['tiles'] if t['id']=='shared-far');O=np.array(t['originM']);center=[883.4889083593732,-251.6992518569958]
with open(a.base/'Full-scene'/t['file'],'rb') as f:
 head=[]
 while True:
  l=f.readline().decode('ascii').strip();head.append(l)
  if l=='end_header':break
 n=int(next(s.split()[-1] for s in head if s.startswith('element vertex ')));names=[l.split()[-1] for l in head if l.startswith('property ')];assert names[:3]==['x','y','z'];A=np.fromfile(f,'<f4').reshape(n,len(names))
P=A[:,:3]+O;r=np.hypot(P[:,0]-center[0],P[:,2]-center[1]);low=70.;high=150.;rLow=35.;rHigh=100.
remove=(P[:,1]>=low)&(r<np.where(P[:,1]>=high,rHigh,rLow));keep=~remove
mask='pearl-far-dusk-314-keep.bin';(fs/mask).write_bytes(keep.astype('u1').tobytes());shutil.copyfile(a.model,fs/a.model.name)
m['pearlLandmark']={'file':a.model.name,'mode':'dusk','default':True,'axisXZ':center,'lowY':low,'highY':high,'lowRadius':rLow,'highRadius':rHigh,'description':'Photo-triangulated Oriental Pearl axis and heights, explicit bounded approximate lattice geometry, real 24-training-panorama consensus color on visible surface; inferred reverse color. Dusk experiment only.'}
t['pearlDuskKeepMask']=mask;t['pearlDuskKeptPoints']=int(keep.sum());m['version']='0.314-candidate'
(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
report={'oldFarPoints':n,'removedFarPoints':int(remove.sum()),'remainingFarPoints':int(keep.sum()),'removedBelow150m':int((remove&(P[:,1]<150)).sum()),'unchangedOtherModes':True,'clip':m['pearlLandmark'],'limits':'Experimental clipping region; independently verify no neighboring architecture is removed before selection.'}
(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report)
