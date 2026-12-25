"""Evaluate actual independent photo and matched renders, no texture
optimization. Source-visible fixed polygon excludes sky/architecture/hedge.
Illumination in photographs changes color; RGB metric not exact surface
accuracy, visual geometry and eye-height proof more important."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import binary_erosion
p=Path('quality-pilot-387/south-plaza-installation-861-actual');R=np.array(Image.open(p/'holdout-reference-private.png').convert('RGB')).astype('f4')/255
im=Image.new('L',(640,640),0);ImageDraw.Draw(im).polygon([(246,345),(254,325),(272,307),(315,300),(355,299),(384,309),(396,325),(421,331),(440,349),(428,358),(376,362),(280,359)],fill=255)
m=binary_erosion(np.array(im)>0,iterations=2)&(np.asarray(Image.open(p/'holdout-mask-private.png'))>0)
Image.fromarray(m.astype('u1')*255).save(p/'source-installation-static-mask-private.png')
rep={'sourceInstallationPixels':int(m.sum()),'limits':'Fixed polygon drawn only on independent reference source; static semantic mask. Installation was photographed with changing red/cyan lighting, candidate chosen from training images only. RGB error not exact geometry or photoreal score.'}
for k in ['holdout-base','holdout-physical']:
 A=np.array(Image.open(p/(k+'-oidn.png')).convert('RGB')).astype('f4')/255;e=np.abs(A-R);rep[k]={'sourceStaticInstallationMAE':float(e[m].mean()),'wholeMAE':float(e.mean())}
rep['relativeReductionPct']=100*(1-rep['holdout-physical']['sourceStaticInstallationMAE']/rep['holdout-base']['sourceStaticInstallationMAE'])
(p/'evaluation-public.json').write_text(json.dumps(rep,indent=2));print(rep)
grid=Image.new('RGB',(1920,1380),(20,20,20));d=ImageDraw.Draw(grid)
for i,(label,file) in enumerate([('INDEPENDENT ACTUAL PHOTOGRAPH','holdout-reference-private.png'),('EARLIER PHYSICAL SCENE','holdout-base-oidn.png'),('PHYSICAL INSTALLATION CANDIDATE','holdout-physical-oidn.png'),('ACTUAL WALKING VIEW DAY','eye-day-oidn.png'),('ACTUAL WALKING VIEW NIGHT','eye-night-oidn.png')]):
 x=i%3*640;y=i//3*690;grid.paste(Image.open(p/file).convert('RGB'),(x,y));d.text((x+8,y+647),label,fill='white')
grid.save(p/'comparison-proof.jpg',quality=95)
