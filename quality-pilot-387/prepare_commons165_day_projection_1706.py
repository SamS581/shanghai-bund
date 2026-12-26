"""Conservatively isolate actual unobstructed 2024 daylight skyline surfaces.
Manual polygon masks frozen before evaluation on prior day-north reserve.
Only source itself is used for masks; no reserve colors enter training.
"""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt
import numpy as np,json,shutil
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';S=J/'signal-daylight-commons-1704';O=J/'signal-native-day-1706';A=J/'signal-native-day-1696';reg=J/'signal-day-skyline-1706';O.mkdir(exist_ok=True)
# Coordinates in 1200x675 preview, avoid road, wires, trees, foreground tower,
# sky and gaps. Independent source mask; approximate conservative regions.
poly=[
 [(891,79),(921,78),(943,243),(958,374),(925,371),(904,279)],
 [(833,235),(867,220),(874,315),(835,325)],
 [(769,294),(781,270),(795,283),(807,316),(773,313)],
 [(715,317),(770,307),(776,400),(715,404)],
 [(812,329),(893,324),(895,412),(816,416)],
 [(524,324),(555,309),(587,312),(587,402),(523,407)],
 [(629,343),(679,338),(679,476),(629,479)],
 [(474,385),(495,378),(495,474),(474,477)],
 [(412,420),(440,400),(454,407),(455,476),(413,475)],
 [(351,415),(363,399),(374,420),(373,474),(350,474)],
 [(148,291),(159,280),(179,278),(192,290),(194,303),(186,316),(179,320),(180,346),(159,346),(160,318),(148,310)],
 [(171,239),(183,239),(181,269),(169,269)],
]
mask=Image.new('L',(1200,675),0);dr=ImageDraw.Draw(mask)
for q in poly:dr.polygon(q,fill=255)
# SWFC aperture sky, no colors copied across outline.
dr.polygon([(838,243),(862,235),(862,253),(844,263)],fill=0)
dist=distance_transform_edt(np.array(mask)>0);alpha=np.clip((dist-5.)/4.,0,1);img=Image.open(S/'commons-165-original.jpg').convert('RGBA');a=Image.fromarray(np.uint8(alpha*255+.5)).resize(img.size,Image.Resampling.BILINEAR);img.putalpha(a);img.save(O/'commons165-source-private.png')
new=json.load(open(reg/'commons165-calibration-private.json'));new['name']='commons165';new['W'],new['H']=img.size
# Reuse previously verified original source crops, not their old visibility
# mask, except current identical model depth. New view raster separately.
for p in A.glob('*-source-private.png'):shutil.copyfile(p,O/p.name)
old=json.load(open(A/'day-source-camera-private.json'));old['rows'].append(new);old['limits']+=' Added geotagged 2024 Commons 165 source, approximate geometry-only calibration and conservative surface mask.'
(O/'day-source-camera-private.json').write_text(json.dumps(old,indent=2))
rep={'sourcePage':new['source']['sourcePage'],'sourceLicense':new['source']['license'],'sourceAuthor':new['source']['author'],'sourceSHA256':new['source']['sha256'],'manualMaskPolygons1200':poly,'nonzeroAlphaPixels':int((np.array(a)>0).sum()),'strongAlphaPixels':int((np.array(a)>220).sum()),'limits':'CC BY-SA4.0; source-only mask excludes people, sky, trees, roadway and foreground tower. No reserve photo colors used. Approximate camera fit and 5-9px erosion reduce geometry mismatch.'}
(O/'commons165-mask-public.json').write_text(json.dumps(rep,indent=2))
print(rep['strongAlphaPixels'])
