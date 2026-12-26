"""A different-day cloud structure can be visually valid without matching
exact moving cloud pixels in the reserve. Preserve broad prior daylight
color, use actual training cloud detail only in corroborated world angles,
with a fixed 30% source low-frequency blend. No reserve-color tuning."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/north-context-1016/active-day-1104/native-day-sky-1324');q=Path('release382/Full-scene');m=json.load(open(q/'scene-manifest.json'));old=np.asarray(Image.open(q/m['environment']['overcastDaySky']['file']).convert('RGB'),'f4')/255;new=np.asarray(Image.open(p/'native-day-sky-1324.png').convert('RGB'),'f4')/255;a=np.asarray(Image.open(p/'observed-sky-support-1324.png'),'f4')/255;H,W=new.shape[:2];old=np.clip(cv2.resize(old,(W,H),interpolation=cv2.INTER_CUBIC),0,1)
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def srgb(x):return np.where(x<=.0031308,x*12.92,1.055*np.maximum(x,0)**(1/2.4)-.055)
o,n=lin(old),lin(new);ol=gaussian_filter(o,sigma=(18,18,0),mode=('nearest','wrap','nearest'));nl=gaussian_filter(n,sigma=(18,18,0),mode=('nearest','wrap','nearest'));detail=n-nl;target=.70*ol+.30*nl+detail;candidate=o*(1-a[...,None])+np.clip(target,0,1)*a[...,None];img=np.uint8(np.clip(srgb(candidate),0,1)*255+.5);Image.fromarray(img).save(p/'native-cloud-detail-1325.png')
(p/'report-1325-public.json').write_text(json.dumps({'resolution':[W,H],'supportSamples':int((a>.05).sum()),'sourceLowFrequencyBlend':.30,'angularBlurSigmaPx':18,'limits':'The 30% fixed low-frequency blend is not optimized against reserve colors. Training-source-only world cloud detail in observed sky angular region; keep prior colors elsewhere. Actual render evaluation required.'},indent=2))
