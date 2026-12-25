"""Evaluate actual independent renders on fixed predeclared reference regions,
including the original projected ROI. Third source is completely tree-occluded;
keep it as a full-frame regression check, not a facade improvement claim."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387/trade-union-holdouts-695');cases=json.load(open(p/'cases-private.json'))
# Reference-level visible polygons frozen independently of candidate images.
visible={'trade-20.3':[(226,243),(372,237),(375,321),(226,330)],'trade-49.8':[(205,239),(394,239),(395,323),(205,323)]}
crown={'trade-20.3':[(223,215),(249,218),(269,218),(268,193),(279,185),(287,166),(294,172),(306,183),(326,195),(328,221),(350,220),(351,204),(375,204),(378,249),(224,249)],'trade-49.8':[(199,210),(231,211),(232,232),(262,231),(272,218),(272,188),(287,178),(294,157),(301,177),(314,184),(320,190),(323,223),(363,230),(363,211),(391,211),(398,254),(199,254)]}
def mask(poly):
 a=np.zeros((512,512),'u1');cv2.fillPoly(a,[np.array(poly,'i4')],1);return cv2.erode(a,np.ones((3,3),'u1'))>0
for q in cases:
 key=q['key']
 for nm,polys in [('visible',visible),('crown',crown)]:
  if key in polys:Image.fromarray(mask(polys[key]).astype('u1')*255).save(p/(key+'-'+nm+'-mask.png'))
results=[]
for q in cases:
 key=q['key'];src=np.asarray(Image.open(p/(key+'-ref.png')).convert('RGB'),dtype='f4')/255
 imgs={}
 for var in ['baseline','candidate']:
  f=p/var/(key+'-oidn.png');assert f.exists(),f
  imgs[var]=np.asarray(Image.open(f).convert('RGB'),dtype='f4')/255
 rois={'full':np.ones((512,512),bool),'fixedProjected':np.array(Image.open(p/(key+'-roi.png')))>0}
 if key in visible:rois['visibleFacade']=mask(visible[key]);rois['visibleCrown']=mask(crown[key])
 row={'case':key,'targetVisible':key in visible,'actual':True,'metrics':{}}
 for k,roi in rois.items():
  a,b=[float(np.mean(abs(imgs[v][roi]-src[roi]))) for v in ('baseline','candidate')]
  row['metrics'][k]={'pixels':int(roi.sum()),'baselineMAE':a,'candidateMAE':b,'relativeImprovementPercent':100*(a-b)/a}
 results.append(row)
(p/'evaluation-702-public.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
W=512;H=540;im=Image.new('RGB',(W*3,H*3),(19,19,19));d=ImageDraw.Draw(im);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',17)
for j,q in enumerate(cases):
 key=q['key']
 for i,(title,f) in enumerate([('Independent reference',p/(key+'-ref.png')),('Prior physical scene',p/'baseline'/(key+'-oidn.png')),('New measured Art Deco body',p/'candidate'/(key+'-oidn.png'))]):
  x=i*W;y=j*H;im.paste(Image.open(f).convert('RGB'),(x,y+27));d.text((x+5,y+3),f'{key} | {title}',font=font,fill='white')
im.save(p/'actual-comparison-702-private.jpg',quality=91)
