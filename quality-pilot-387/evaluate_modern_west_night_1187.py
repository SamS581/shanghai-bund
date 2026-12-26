"""Actual modern CC0 reserve comparison on geometry-only registered views.
Use exact radial sampling and fixed reference polygons. No material fitting
from reserve images. Regions are intentionally outside crowds/water."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
import cv2
p=Path('quality-pilot-387/modern-west-night-1187');d=p/'actual';Q=json.load(open(p/'registration-1187-private.json'));qwide=p/'registration-wide-1188-private.json';Q+=([json.load(open(qwide))] if qwide.exists() else [])
poly=[
 {'HSBC-dome':[(464,295),(478,264),(503,248),(503,236),(517,229),(517,180),(531,180),(531,229),(550,236),(548,248),(572,269),(590,295),(590,313),(463,313)],
 'HSBC-main':[(310,419),(824,438),(827,545),(314,544)],
 'Customs-clock':[(882,193),(913,184),(955,193),(955,242),(913,242),(882,244)],
 'Customs-shaft':[(875,261),(915,257),(963,265),(963,302),(876,303)],
 'Customs-front':[(852,392),(1063,402),(1063,484),(854,499)]},
 {'HSBC-dome':[(379,398),(393,378),(423,363),(424,350),(438,341),(438,298),(448,298),(448,342),(463,347),(468,361),(487,374),(504,399),(506,420),(379,420)],
 'HSBC-main':[(150,541),(333,530),(438,535),(436,585),(314,639),(146,635)],
 'Customs-clock':[(887,190),(952,179),(965,194),(964,239),(956,245),(886,249)],
 'Customs-shaft':[(881,269),(967,259),(979,282),(976,315),(881,319)],
 'Customs-front':[(746,444),(1096,426),(1100,510),(747,529)]},
 {'HSBC-dome':[(150,248),(153,230),(168,220),(168,200),(177,200),(177,221),(187,228),(195,246),(193,261),(150,261)],'HSBC-main':[(76,298),(276,299),(284,347),(75,348)],'Customs-clock':[(293,194),(326,194),(326,221),(293,221)],'Customs-shaft':[(288,228),(332,228),(332,250),(288,250)],'Customs-front':[(293,284),(367,285),(369,340),(293,340)],'Peace-roof':[(715,252),(734,218),(755,252)],'BankChina-front':[(773,241),(832,241),(833,331),(774,331)]}]
rows=[];panels=[]
for i,q in enumerate(Q):
 k=f'west-{i:02d}'
 if not all((d/v/(k+'-oidn.png')).exists() for v in ('base','projected')):continue
 w,h=q['size'];f=q['K'][0][0];k1=q['radialK1'];cx,cy=w/2,h/2
 b=Image.open(d/'base'/(k+'-oidn.png')).convert('RGB');v=Image.open(d/'projected'/(k+'-oidn.png')).convert('RGB');rw,rh=b.size
 Y,X=np.mgrid[:rh,:rw].astype('f4');x=(X+.5-rw/2)*w/rw/f;y=(Y+.5-rh/2)*w/rw/f;r=1+k1*(x*x+y*y);mx=cx+f*x*r-.5;my=cy+f*y*r-.5
 orig=np.array(Image.open(p/(k+'.jpg')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS));ref=cv2.remap(orig,mx,my,cv2.INTER_LINEAR);Image.fromarray(ref).save(d/(k+'-ref-undistorted.png'))
 a=np.array(b,'f4')/255;z=np.array(v,'f4')/255;t=ref.astype('f4')/255;eb=np.abs(a-t).mean(-1);ev=np.abs(z-t).mean(-1)
 regions={}
 for name,points in poly[i].items():
  mask=Image.new('L',(w,h));dr=ImageDraw.Draw(mask);dr.polygon(points,fill=255)
  if name=='Customs-clock':
   if i==0:dr.ellipse((885,200,908,239),fill=0);dr.ellipse((926,198,952,239),fill=0)
   elif i==1:dr.ellipse((894,188,944,241),fill=0)
   else:dr.ellipse((295,200,309,215),fill=0);dr.ellipse((313,200,326,215),fill=0)
  M=binary_erosion(cv2.remap(np.asarray(mask),mx,my,cv2.INTER_NEAREST)>0,iterations=1)
  regions[name]={'pixels':int(M.sum()),'baseMAE':float(eb[M].mean()),'projectedMAE':float(ev[M].mean()),'relativeImprovementPct':float(100*(1-ev[M].mean()/max(eb[M].mean(),1e-6)))};Image.fromarray(M.astype('u1')*255).save(d/(k+'-'+name+'-mask.png'))
 rows.append({'case':k,'registrationHeldoutMedianPx1200':q['reservedMedianPx'],'regions':regions})
 panel=Image.new('RGB',(rw*3,rh+23),'#222');dr=ImageDraw.Draw(panel)
 for j,(im,label) in enumerate(((Image.fromarray(ref),'Independent 2026 CC0 photo'),(b,'Prior physical lighting'),(v,'2025 geometry-gated material candidate'))):panel.paste(im,(rw*j,0));dr.text((rw*j+4,rh+5),label,fill='white')
 panels.append(panel)
if panels:
 proof=Image.new('RGB',(max(im.width for im in panels),sum(im.height for im in panels)));y=0
 for im in panels:proof.paste(im,(0,y));y+=im.height
 proof.save(d/'comparison-1187-private.jpg',quality=94)
(d/'evaluation-1187-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual offshore camera comparison of fixed regions; both complete 2026 reference images withheld from material fitting. Geometry-only camera fit has independent reserved controls. Exposure, seasonal and lighting state differences not corrected. Not a walkable offshore pose.'},indent=2))
print(rows)
