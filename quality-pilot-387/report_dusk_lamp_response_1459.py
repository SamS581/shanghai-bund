"""Display actual isolated linear EXR fixture-response renders through
the same fixed standard sRGB conversion, no exposure adjustment or
generated photo. Physical calibration visualization, not a Bund route."""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
from pathlib import Path
import cv2,json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399/dusk-material-light-fit-1440/response-1459');D=json.load(open(p/'lamp-response-1459-public.json'));im=Image.new('RGB',(1152,3*412),'#222');g=ImageDraw.Draw(im)
for j,q in enumerate(D['stations']):
 z=q['stationM'];d=p/('station-'+str(int(z)))
 for i,k in enumerate((0,1,8)):
  a=cv2.imread(str(d/f'power-{k}.exr'),cv2.IMREAD_UNCHANGED)[...,:3][...,::-1];a=np.clip(a,0,1);s=np.where(a<=.0031308,12.92*a,1.055*a**(1/2.4)-.055);v=Image.fromarray(np.uint8(np.clip(s*255+.5,0,255))).resize((384,384),Image.Resampling.LANCZOS);im.paste(v,(i*384,j*412));g.text((i*384+5,j*412+386),f'{z} m | actual fixed-light render {k}x',fill='white')
 g.text((5,j*412+400),f'Fitted virtual power scale {q["fittedEffectiveEnergyMultiplier"]:.2f}x; additivity error {100*q["additive8XValidationNormalizedError"]:.1f}%',fill='white')
im.save(p/'actual-linear-response-1459-private.jpg',quality=94)
