"""Representative clear-day river color/ripple samples from two authorized
training photo regions, manually excluding boats, people, and rail. Not an
actual water material BRDF, depth model, wave spectrum or measured flow.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');S=Path('restore/daynight-review');D=json.load(open(R/'original-corridor-clear-day-water-rois-private.json'));out=[];sheet=Image.new('RGB',(960,300),'#222');draw=ImageDraw.Draw(sheet)
for i,d in enumerate(D):
 im=Image.open(S/(d['photo']+'-1800-private.jpg')).convert('RGB');p=im.crop(d['box']);a=np.asarray(p,np.float32)/255.;lum=a@np.array([.2126,.7152,.0722]);detail=lum-gaussian_filter(lum,3.);dx=np.diff(lum,axis=1);dy=np.diff(lum,axis=0);out.append(dict(sourceMedianRGB=np.median(a.reshape(-1,3),axis=0).tolist(),samples=int(lum.size),highpassContrast=float(np.median(abs(detail))),horizontalGradient=float(np.median(abs(dx))),verticalGradient=float(np.median(abs(dy)))));p.thumbnail((480,270));sheet.paste(p,(i*480,20));draw.text((i*480+4,3),'source water sample '+str(i+1),fill='white')
res=dict(trainingPhotos=len(D),sourceSamples=sum(x['samples']for x in out),medianEncodedRGB=np.median([q['sourceMedianRGB']for q in out],axis=0).tolist(),medianHighpassContrast=float(np.median([q['highpassContrast']for q in out])),medianVerticalToHorizontalGradient=float(np.median([q['verticalGradient']/max(q['horizontalGradient'],1e-8)for q in out])),limits='Representative source photos show different river directions and distances; fit rough color and optical ripple texture only. Do not recover precise wave spectrum or speed, measured reflectance, or claim exact weather radiometry.');(R/'original-corridor-clear-day-water-prep-private.json').write_text(json.dumps(res,indent=2));sheet.save(R/'original-corridor-clear-day-water-training-private.jpg',quality=92);print(res,flush=True)
