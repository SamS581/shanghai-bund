"""Representative water optical test using fixed unoccluded screen patches
from matched synthetic clear-day renders. Compare source median tone only;
not same-camera source error or recovered flow/BRDF measurement.
"""
import argparse,json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');p=argparse.ArgumentParser();p.add_argument('newAudit',type=Path);a=p.parse_args();cfg=json.load(open(a.newAudit))['renderConfiguration'];v=cfg['artifactVariant'];assert 'clear-day-water' in cfg['arguments'];src=np.asarray(json.load(open(R/'original-corridor-clear-day-water-prep-private.json'))['medianEncodedRGB']);P=[next(R.glob('*sixth-day-tour-east-80*cfg-5b438abef6ab244d-actual-private.png')),R/f'original-corridor-sixth-day-tour-east-80-{v}-private.png'];out=[];sheet=Image.new('RGB',(960,340),'#222');draw=ImageDraw.Draw(sheet)
for i,path in enumerate(P):
 im=Image.open(path).convert('RGB');arr=np.asarray(im,np.float32)/255.;assert im.size==(768,512);rois=[arr[230:246,188:226],arr[232:251,365:420]];pixels=np.concatenate([q.reshape(-1,3)for q in rois]);med=np.median(pixels,axis=0);contrast=[]
 for q in rois:
  lum=q@np.array([.2126,.7152,.0722]);contrast.append(float(np.median(abs(lum-gaussian_filter(lum,2.)))))
 out.append(dict(variant=['prior','material candidate'][i],pixels=len(pixels),medianRGB=med.tolist(),representativeSourceColorMAE=float(np.mean(abs(med-src))),screenHighpassContrast=float(np.median(contrast))));im.thumbnail((480,320));sheet.paste(im,(i*480,20));draw.text((i*480+5,3),['prior actual','clear-day physical water'][i],fill='white')
print(out,flush=True);sheet.save(R/'CP1268-clear-day-water-actual-comparison-private.jpg',quality=92);(R/'CP1268-clear-day-water-metrics-private.json').write_text(json.dumps(dict(sourceMedianRGB=src.tolist(),results=out,limits='Representative source water tone and simulated fixed water image patches. Contrast includes render noise, not wave motion/photometric calibration.'),indent=2))
