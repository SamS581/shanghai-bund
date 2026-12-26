"""Fixed geometry-visible, ground-semantics mask on each calibrated reference.
Same target surface geometry before and after; use full rendered PNGs only.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter,binary_erosion
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-plaza-conservative-1686';P=J/'signal-existing-towers-1684';S=J/'signal-west-native-facade-1674'
v=np.load(J/'signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-private.npz');V,F=v['V'],v['F'];D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
xx,yy=np.meshgrid(np.arange(900)+.5-450,300-(np.arange(600)+.5));ray=f+xx[:,:,None]/600*r+yy[:,:,None]/600*u;ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
rows=[]
for i in (65,62,70):
 a=O/f'source{i}-plaza.png'
 if not a.exists():continue
 q=V-C[i];de=q@f;px=449.5+600*(q@r)/np.maximum(de,1e-5);py=299.5-600*(q@u)/np.maximum(de,1e-5);p=np.stack([px,py],1);im=Image.new('L',(900,600));draw=ImageDraw.Draw(im)
 for ff in F:
  if de[ff].min()>0:draw.polygon([tuple(t)for t in p[ff]],fill=255)
 gm=np.asarray(im)>0
 local=ray@R[i];theta=np.arctan2(local[...,0],-local[...,2])%(2*np.pi);el=np.arcsin(np.clip(local[...,1],-1,1));lab=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));h,w=lab.shape;ls=map_coordinates(lab,((.5-el/np.pi)*h-.5,theta/(2*np.pi)*w-.5),order=0,mode='wrap');mask=binary_erosion(gm&((ls==0)|(ls==1)),iterations=3)
 ar=[gaussian_filter(np.asarray(Image.open(p).convert('RGB'),np.float32)/255,(1.2,1.2,0))for p in (S/f'source{i}-west-photo-private.jpg',P/f'source{i}-full.png',a)]
 ref,old,new=ar
 mseOld=float(np.abs(ref[mask]-old[mask]).mean());mseNew=float(np.abs(ref[mask]-new[mask]).mean());wholeOld=float(np.abs(ref-old).mean());wholeNew=float(np.abs(ref-new).mean())
 rows.append({'camera':i,'candidateReserve':i!=65,'staticGroundPixels':int(mask.sum()),'groundMAE':[mseOld,mseNew],'groundImprovementPct':100*(mseOld-mseNew)/mseOld,'wholeMAE':[wholeOld,wholeNew],'wholeImprovementPct':100*(wholeOld-wholeNew)/wholeOld})
rep={'region':'Actual prior paving triangle projection intersected with independently defined ground label, eroded 3 pixels; raw native benchmark filtered equally 1.2px; candidate-reserve62/70 excluded from new ground color fit.','rows':rows};(O/'plaza-native-eval-public.json').write_text(json.dumps(rep,indent=2));print(rep)
