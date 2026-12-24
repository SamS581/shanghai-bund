"""Bounded day-only actual-photo pavement patch.
Preserve existing geometry and alpha, preserve all unobserved texture pixels,
feather within support. Precompensate existing day tint; no baked lighting mode
changes in dusk/night. Candidate appearance must pass browser evaluation."""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import distance_transform_edt
p=argparse.ArgumentParser();p.add_argument('bake',type=Path);p.add_argument('scene',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(2)
j=json.load(open(a.bake/'report.json'));b=j['boundsXZ'];step=j['texelM'];img=np.asarray(Image.open(a.bake/'day-plaza-corroborated.png').convert('RGBA'));mask=img[:,:,3]>250
dist=distance_transform_edt(mask)*step;w=np.clip((dist-.025)/.26,0.,1.);w=(w*w*(3-2*w)).astype('f4');prem=(img[:,:,:3].astype('f4')/255)*w[:,:,None]
m=json.load(open(a.scene/'scene-manifest.json'));tint=np.array(m['lightingVariants']['day']['groundTint'],np.float32);records=[]
for t in m['coherentPavement']['tiles']:
 B=t['boundsXZ'];x0,z0,x1,z1=B
 if x1<b[0] or x0>b[2] or z1<b[1] or z0>b[3]:continue
 old=np.asarray(Image.open(a.scene/t['file']).convert('RGBA'));h,W=old.shape[:2];x,z=np.meshgrid(x0+(np.arange(W)+.5)*(x1-x0)/W,z0+(np.arange(h)+.5)*(z1-z0)/h)
 u=((x-b[0])/step-.5).astype('f4');v=((z-b[1])/step-.5).astype('f4');alpha=cv2.remap(w,u,v,cv2.INTER_LINEAR);rgb=cv2.remap(prem,u,v,cv2.INTER_LINEAR)/np.maximum(alpha[:,:,None],1e-7)
 alpha*=old[:,:,3]>250
 new=old.copy();encoded=np.minimum(rgb/np.maximum(tint,1e-3),1);new[:,:,:3]=np.uint8(np.clip((old[:,:,:3]/255*(1-alpha[:,:,None])+encoded*alpha[:,:,None])*255+.5,0,255))
 assert np.array_equal(new[:,:,3],old[:,:,3]);assert np.array_equal(new[alpha==0],old[alpha==0])
 if np.any(alpha>0):
  file=t['tile']+'-day-actual-304.png';Image.fromarray(new).save(a.out/file,compress_level=3)
  records.append({'tile':t['tile'],'file':file,'original':t['file'],'changedCells':int((alpha>0).sum()),'fullWeightCells':int((alpha>.99).sum()),'weightedAreaM2':float(alpha.sum()*(x1-x0)/W*(z1-z0)/h),'alphaUnchanged':True,'unobservedUnchanged':True})
report={'source':'Mapillary filipb CC BY-SA4.0 April 2025 day, same training-only accepted 64.83m² candidate atlas, inward feather','tiles':records,'limits':'Day real-color patch precompensated for global tint. Existing granite detail shader still applies. No unobserved pixels or terrain geometry changed. Candidate not selected until actual integrated day and dusk/night regression checks.'};(a.out/'report.json').write_text(json.dumps(report,indent=2));print(report)
