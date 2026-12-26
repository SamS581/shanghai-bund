import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent
# Hand-marked landmarks on the six reserved source crops. Two mast/skyline sources are visibly motion blurred;
# Kaishi whole reserve112 is occulted by signal tower and excluded. All markings are ~2px manual precision.
obs={
'kaishi':{
 '2':{'dome_cap_apex':[535.3,310.],'dome_eave_center':[535.3,333.]},
 '92':{'dome_cap_apex':[607.,310.],'dome_eave_center':[607.,332.]},
 '97':{'dome_cap_apex':[595.,307.],'dome_eave_center':[595.,331.3]},
 '102':{'dome_cap_apex':[578.3,301.7],'dome_eave_center':[578.3,329.]},
 '107':{'dome_cap_apex':[565.7,300.7],'dome_eave_center':[565.7,327.3]}},
'bright':{
 '2':{'antenna_tip':[519.7,103.3],'crown_peak':[519.7,135.]},
 '7':{'antenna_tip':[522.7,113.3],'crown_peak':[523.,142.3]},
 '17':{'antenna_tip':[527.7,129.3],'crown_peak':[527.3,157.]},
 '102':{'antenna_tip':[513.,63.7],'crown_peak':[513.,96.7]},
 '107':{'antenna_tip':[516.,74.],'crown_peak':[516.,107.7]},
 '112':{'antenna_tip':[520.7,78.7],'crown_peak':[520.7,111.3]}}}
r={}
for name,rows in obs.items():
 pred=json.load(open(O/f'{name}-whole-projections-private.json'));allerrs=[]
 for i,d in rows.items():
  im=Image.open(O/f'{name}-whole-{i}-private.jpg');dr=ImageDraw.Draw(im);errs={}
  for key,xy in d.items():
   x,y=pred[i][key];a,b=xy
   e=float(np.linalg.norm(np.array([x,y])-xy));allerrs.append(e);errs[key]=e
   dr.ellipse((x-4,y-4,x+4,y+4),outline='lime',width=2);dr.line((a-4,b,a+4,b),fill='magenta',width=2);dr.line((a,b-4,a,b+4),fill='magenta',width=2);dr.line((a,b,x,y),fill='yellow',width=1)
  im.save(O/f'{name}-whole-checked-{i}-private.jpg',quality=92)
  print(name,i,errs)
 r[name]={'reservedWholePhotosMeasured':len(rows),'manualLandmarkCount':len(allerrs),'medianPixelError':float(np.median(allerrs)),'minPixelError':float(np.min(allerrs)),'maxPixelError':float(np.max(allerrs)),'focalPixels':800 if name=='kaishi'else 500,'imageSize':[1080,720],'limits':'Whole photos did not train these landmarks or textures. Registered but unrefined provider camera poses, so residual combines geometry and pose. Approximate hand marking on resized source; crown tip only, not actual render/texture metric; two Bright views motion blurred, Kaishi sixth occluded excluded.'}
print(r)
(O/'context-whole-landmark-validation-public.json').write_text(json.dumps(r,indent=2))
(O/'context-whole-landmark-validation-private.json').write_text(json.dumps(obs,indent=2))
