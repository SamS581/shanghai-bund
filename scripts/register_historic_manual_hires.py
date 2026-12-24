"""Manual architectural landmark registration from visible montage. Fit only
the specified six points, reserve other physical landmarks to check residual;
the fitted facade mesh remains approximate. No independently held-out camera
colors are used. Coordinates are observed on generated source/target montage."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image
out=Path('historic-consensus-hires-time');out.mkdir(exist_ok=True)
rows=json.load(open('historic-daynight/historic-facade-manifest.json'))['rows'];src={q['id']:q for q in rows}
# Display coordinates from the 720x300 per-image reference contact montage.
# Pair format: source coordinate, world-atlas display coordinate. Last 3 are
# independent manually identified check landmarks (not used to fit).
ties={
'178407325':{
'day':[(280,381,263,76),(420,381,365,76),(280,495,263,150),(420,495,365,150),(304,515,279,164),(405,515,349,164),(354,515,313,164),(198,369,205,67),(572,369,475,67)],
'night':[(280,681,263,76),(420,681,365,76),(280,795,263,150),(420,795,365,150),(304,815,279,164),(405,815,349,164),(354,815,313,164),(198,669,205,67),(572,669,475,67)]},
'1196704498':{
'day':[(306,443,323,87),(361,443,351,87),(416,443,380,87),(306,496,323,120),(361,496,351,120),(416,496,380,120),(240,430,288,86),(485,430,415,86),(360,384,352,58)],
'night':[(319,745,323,87),(374,745,351,87),(430,745,380,87),(313,804,323,120),(373,804,351,120),(430,804,380,120),(240,730,288,86),(494,730,415,86),(376,682,352,58)]},
'178405875':{
'day':[(266,410,310,62),(355,410,342,62),(445,410,374,62),(266,503,310,93),(355,503,342,93),(445,503,374,93),(162,414,275,62),(552,414,408,62),(552,503,407,92)],
'night':[(298,720,310,62),(360,720,342,62),(421,720,374,62),(298,762,310,93),(360,762,342,93),(421,762,374,93),(219,720,275,62),(500,720,408,62),(500,762,407,92)]},
'178407318':{
'day':[(299,378,282,94),(360,378,328,94),(421,378,375,94),(299,461,282,154),(360,461,328,154),(421,461,375,154),(473,378,414,94),(473,461,414,154),(360,496,328,185)],
'night':[(288,665,282,94),(347,665,328,94),(410,665,375,94),(288,747,282,154),(347,747,328,154),(410,747,375,154),(466,665,414,94),(466,747,414,154),(347,805,328,185)]}}
def norm(im,k,p):
 w,h=im.size;fw,fh=w,h;im=im.copy();im.thumbnail((720,276));tw,th=im.size;ox=(720-tw)//2;oy=k*300+22;return np.column_stack([(p[:,0]-ox)*fw/tw,(p[:,1]-oy)*fh/th]).astype(np.float32)
result=[]
for id,modes in ties.items():
 q=src[id];t=Image.open('historic-consensus/facade-consensus-'+id+'.webp').convert('RGBA');tw,th=t.size;hi=Image.open('historic-consensus-hires-strict/facade-consensus-'+id+'.webp').convert('RGBA');hw,hh=hi.size;T=np.array(hi)
 for mode,points in modes.items():
  modeK=1 if mode=='day' else 2;origName=q['photo'+mode.capitalize()];S=Image.open('historic-daynight/'+origName).convert('RGBA');pr=np.array(points,dtype=float);X=norm(S,modeK,pr[:,:2]);Y=norm(t,0,pr[:,2:]);M,_=cv2.estimateAffine2D(X[:6],Y[:6],method=cv2.LMEDS);pred=cv2.transform(X[None],M)[0];err=np.linalg.norm(pred-Y,axis=1);accept=np.median(err[6:])<4.5 and np.max(err[6:])<9 and np.median(err[:6])<2.7
  print(id,mode,err.round(2),accept)
  if not accept:continue
  M2=M.copy();M2[0,:]*=hw/tw;M2[1,:]*=hh/th;warped=cv2.warpAffine(np.array(S),M2,(hw,hh),flags=cv2.INTER_LINEAR);valid=(warped[:,:,3]>180)&(T[:,:,3]>128);warped[:,:,3]=np.uint8(valid)*255
  # Preserve exact existing world detail: combine actual registered local
  # color/illumination with high-frequency measured dusk relief texture.
  # The direct photograph is used at 85%, reducing double edges.
  rgb=warped[:,:,:3].astype(float);base=T[:,:,:3].astype(float);smooth=cv2.GaussianBlur(base,(0,0),1.4);warped[:,:,:3]=np.uint8(np.clip(rgb+.15*(base-smooth),0,255))
  name='historic-consensus-'+id+'-'+mode+'-registered.webp';Image.fromarray(warped,'RGBA').save(out/name,quality=95)
  result.append({'id':id,'mode':mode,'file':name,'source':origName,'fitLandmarks':6,'checkLandmarks':3,'fitMedianPixels':float(np.median(err[:6])),'checkMedianPixels':float(np.median(err[6:])),'checkMaxPixels':float(np.max(err[6:])),'coverage':float(valid.sum()/max(1,(T[:,:,3]>128).sum()))})
json.dump({'rows':result,'limits':'Manual landmark fit to existing training-only world facade atlas; point checks are reserved feature positions, not new photos. Same approximate relief; true source time colors in coverage only.'},open(out/'manual-report.json','w'),indent=2)
