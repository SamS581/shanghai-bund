"""Compare verified same-camera selected 925 actual render with candidate 947
at 640px, same sample count, all other scene inputs identical. Candidate
material-index mask depends only on visible geometry not changed radiance."""
import os;os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
from pathlib import Path
from PIL import Image,ImageDraw
import cv2,numpy as np,json
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387');d=p/'west-night-window-prior-974-actual'
base=p/'integrated-physical-925-actual'
r=json.load(open(p/'west-night-window-prior-946/window-prior-946-public.json'));target=float(r['brightAreaFractionQuantiles'][2]);targetLuma=float(np.median([q['brightMedianDisplayLuma'] for q in r['regions']]))
out=Image.new('RGB',(1280,2*674),'#222');g=ImageDraw.Draw(out);rows=[]
for j,(key,bkey) in enumerate([('central','central-west-night'),('southern','southern-architecture-night')]):
 ref=json.load(open(base/(bkey+'-report.json')));cand=json.load(open(d/(key+'-report.json')))[0];assert ref['cameraWorldM']==cand['cameraWorldM'] and ref['resolution']==cand['resolution']==[640,640]
 I=[]
 for i,(path,label) in enumerate([(base/(bkey+'-oidn.png'),'selected baseline'),(d/(key+'-candidate-oidn.png'),'candidate')]):
  im=Image.open(path).convert('RGB');out.paste(im,(i*640,j*674));g.text((i*640+7,j*674+645),key+' '+label+' | actual',fill='white');I.append(np.asarray(im,dtype='f4')/255.)
 a=np.load(d/(key+'-candidate')/'mat-isolate-exact.npy') # Blender native decoder, exact float material IDs
 if a.ndim==3:a=a[:,:,0]
 m=binary_erosion(np.abs(a-947)<.01,iterations=1);assert m.sum()>100,(key,int(m.sum()))
 Image.fromarray(m.astype('u1')*255).save(d/(key+'-material-mask.png'))
 q={'case':key,'maskPixels':int(m.sum())}
 for k,img in zip(['base','candidate'],I):
  Y=img@np.array([.2126,.7152,.0722]);lum=Y[m];bright=lum>max(.16,float(np.median(lum))+.09)
  q[k]={'medianDisplayLuma':float(np.median(lum)),'brightAreaFrac':float(bright.mean()),'brightMedianDisplayLuma':float(np.median(lum[bright])) if bright.any() else None,'brightAreaAbsolutePriorError':float(abs(bright.mean()-target)),'brightMedianPriorError':float(abs(np.median(lum[bright])-targetLuma)) if bright.any() else None}
 q['wholeFrameMeanAbsoluteChange']=float(np.abs(I[0]-I[1]).mean());rows.append(q)
out.save(d/'comparison-proof.jpg',quality=95);(d/'evaluation-public.json').write_text(json.dumps({'rows':rows,'trainingPriorMedianBrightArea':target,'trainingPriorMedianBrightLuma':targetLuma,'limits':'Same calibrated eye position, 640px 18spp with unchanged geometry. Material mask from candidate geometry index. Aggregate photo prior not exact eye-height ground truth.'},indent=2));print(rows)
