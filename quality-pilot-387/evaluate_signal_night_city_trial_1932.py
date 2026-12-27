"""Nearby-source approximate luminance check with raw same-camera physical renders.
Do not interpret bands as independent pixel correspondences; photos differ in position/exposure.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-night-city-lighting-1927';A=J/'signal-day-night-source-audit-1689/acquired-lighting-private'
def stats(p):
 im=np.asarray(Image.open(p).convert('RGB'));h,w=im.shape[:2];v=np.array([.2126,.7152,.0722]);Y=im@v
 return {'dimensions':[w,h],'upperCentralBandDisplayLuma10_50_90':np.percentile(Y[:int(h*.16),int(w*.25):int(w*.75)],[10,50,90]).tolist(),'lowerCentralBandDisplayLuma10_50_90':np.percentile(Y[int(h*.82):,int(w*.25):int(w*.75)],[10,50,90]).tolist(),'wholeHighlightFractionAbove235':float((Y>235).mean())}
source=[stats(p)for p in sorted(A.glob('night-*.jpg'))if 'contact' not in p.name]
rep={'limits':'Approximate appearance statistics in display sRGB weighted luma, not calibrated light measurement. Nearby source region band includes some visitors and objects; different viewpoints and source exposures. Independent same-camera photo comparison unavailable for this night trial. Raw before/after images identical camera and sampling settings.','sourceCount':len(source),'sourceLowerBandMedianRange':[min(p['lowerCentralBandDisplayLuma10_50_90'][1]for p in source),max(p['lowerCentralBandDisplayLuma10_50_90'][1]for p in source)],'sourceUpperBandMedianRange':[min(p['upperCentralBandDisplayLuma10_50_90'][1]for p in source),max(p['upperCentralBandDisplayLuma10_50_90'][1]for p in source)],'sourceBands':source,'paired':{}}
for lab in ['south','north','west']:
 x=O/f'baseline-{lab}.png';y=O/f'candidate-{lab}.png'
 assert x.exists()and y.exists()
 rep['paired'][lab]={'baseline':stats(x),'candidate':stats(y),'rawMeanAbsoluteDisplayChange':float(np.abs(np.asarray(Image.open(x).convert('RGB'),dtype=float)-np.asarray(Image.open(y).convert('RGB'),dtype=float)).mean()/255)}
(O/'night-city-appearance-evaluation-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
