"""Actual licensed overcast sky patches from source165; source163 is a
separate appearance reference. Geometry controls from 1706; no daytime
skyline reserve colors used. Inferred full-direction fallback separately.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-daylight-commons-1704';O=J/'signal-overcast-sky-1707';O.mkdir(exist_ok=True)
# Completely sky-only polygons in the 1200x675 photo; keep clear of tower,
# streetlight, camera hardware, trees and skyline silhouettes.
p165=[[(0,0),(148,0),(148,252),(0,252)],[(196,0),(270,0),(270,241),(196,260)],[(369,0),(814,0),(814,206),(749,236),(730,287),(586,287),(519,298),(421,330),(369,337)],[(965,0),(1199,0),(1199,283),(1049,285),(988,275),(965,193)]]
p163=[[(0,0),(355,0),(355,171),(285,179),(226,205),(120,226),(0,195)],[(472,0),(999,0),(999,105),(970,156),(849,177),(740,166),(667,174),(555,180),(472,167)]]
def mask(img,poly,erosion=4):
 a=Image.new('L',(1200,675));d=ImageDraw.Draw(a)
 for q in poly:d.polygon(q,fill=255)
 dist=distance_transform_edt(np.array(a)>0);m=np.clip((dist-erosion)/25.,0,1);return Image.fromarray(np.uint8(m*255+.5)).resize(img.size,Image.Resampling.BILINEAR)
def stats(im,m):
 a=np.asarray(im.convert('RGB'))/255.;ok=np.asarray(m)>220;v=a[ok];l=v@[.2126,.7152,.0722];return {'pixels':int(len(v)),'medianSRGB':np.median(v,axis=0).tolist(),'p10SRGB':np.percentile(v,10,axis=0).tolist(),'p90SRGB':np.percentile(v,90,axis=0).tolist(),'luminanceP10P50P90':np.percentile(l,[10,50,90]).tolist()}
a=Image.open(A/'commons-165-original.jpg').convert('RGBA');m=mask(a,p165,6);a.putalpha(m);a.save(O/'sky165-source-private.png')
b=Image.open(A/'commons-163-original.jpg').convert('RGBA');mb=mask(b,p163,6);r={'source165':stats(a,m),'independentSource163':stats(b,mb),'source165PolygonsPreview1200':p165,'source163PolygonsPreview1200':p163,'license':'Both sources are CC BY-SA4.0 by メイド理世; exact source pages / SHA in CP846 manifest. Sky source165 copied only in qualified angular region; fallback is procedural approximation calibrated to training source colors, not surveyed HDRI.'}
(O/'sky-source-stats-public.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2)[:2500])
