"""Recreate saved training-only daylight calibration from exact aggregate
gains and restored private masked sources. No private original/pose archive."""
import json,numpy as np
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387');d=p/'private-day-sources-454';out=p/'private-day-coherent-465';s=json.load(open(d/'manifest.json'))['sources'];r={a['anonymousSource']:a for a in json.load(open(out/'aggregate-report.json'))['sources']}
def lin(a):return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def srgb(a):return np.where(a<=.0031308,12.92*a,1.055*np.maximum(a,0)**(1/2.4)-.055)
for q in s:
 gain=np.asarray(r[q['key']]['linearHalfStrengthGain'],dtype='f4');a=np.asarray(Image.open(q['sourceFile']).convert('RGBA')).copy();rgb=lin(a[:,:,:3].astype('f4')/255.);rgb=srgb(np.clip(rgb*gain,0,1));a[:,:,:3]=np.uint8(np.rint(np.clip(rgb,0,1)*255));a[a[:,:,3]==0,:3]=0;f=out/(q['key']+'.png');Image.fromarray(a).save(f,compress_level=4);q['sourceFile']=str(f)
(out/'manifest.json').write_text(json.dumps({'sources':s,'limits':'Recovered saved training gain; private owner images and poses remain local.'},indent=2));print('recreated',len(s))
