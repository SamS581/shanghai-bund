"""Measure lighting morphology from original April 2026 CC0 tower photographs.

Manual source-only rectangular samples in 700px-wide display copies; the
actual display animation varies during the river cruise. Estimate crown
color and visible periodic row scale, not calibrated scene radiance. Use
architect SOM published 319.5m and 66 floors only as approximate scale.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
p=Path('quality-pilot-387/north-night-magnolia-1132')
# Each ROI manually placed on actual displayed tower, excluding sky, other
# buildings, road and occupancy; images 6 and 8 are independently positioned.
regions={
6:{'crown':[248,50,437,168],'display':[255,225,304,760],'visibleTopBottom':[47,1008],'bandTopBottomAtCenter':[48,106],'ledBottom':[320,780]},
7:{'crown':None,'display':None},
8:{'crown':[261,75,431,148],'display':[299,270,378,815],'visibleTopBottom':[75,1020],'bandTopBottomAtCenter':[95,148],'ledBottom':[325,865]}}
rows=[];proof=Image.new('RGB',(1400,1300),'#222');dr=ImageDraw.Draw(proof)
for j,k in enumerate([6,8]):
 im=Image.open(p/f'magnolia-{k}.jpg').convert('RGB');W=700;H=round(im.height*W/im.width);im=im.resize((W,H));a=np.asarray(im,'f4')/255
 r=regions[k];x0,y0,x1,y1=r['crown'];cr=a[y0:y1,x0:x1];gold=(cr[...,0]>.65)&(cr[...,1]>.42)&(cr[...,0]>cr[...,2]*1.3)&(cr[...,1]>cr[...,2]*1.1)
 x0,y0,x1,y1=r['display'];disp=a[y0:y1,x0:x1];gray=disp@np.array([.2126,.7152,.0722]);hp=gray-gaussian_filter1d(gray,5,axis=0);ac=[]
 for t in range(5,24):
  x=hp[t:];y=hp[:-t];ac.append(float(np.mean(x*y)/max(np.sqrt(np.mean(x*x)*np.mean(y*y)),1e-8)))
 peak=int(np.argmax(ac))+5
 total=r['visibleTopBottom'][1]-r['visibleTopBottom'][0];band=r['bandTopBottomAtCenter'][1]-r['bandTopBottomAtCenter'][0]
 rows.append({'image':k,'crownGoldPixels':int(gold.sum()),'crownMedianRGB':np.median(cr[gold],axis=0).tolist(),'displayRGBP50':np.median(disp.reshape(-1,3),axis=0).tolist(),'displayRGBP85':np.percentile(disp.reshape(-1,3),85,axis=0).tolist(),'rowPeriodPxAt700':peak,'rowCorrelation':ac[peak-5],'visibleProjectedHeightPx':total,'approxMetricRowPeriodM':float(peak*319.5/total),'approxVisibleCrownBandM':float(band*319.5/total),'approxUnlitLowerZoneM':float((r['visibleTopBottom'][1]-r['ledBottom'][1])*319.5/total),'limits':'Projected length-to-height approximation; unknown camera pitch, bottom may be obscured; source display animation is time-varying.'})
 proof.paste(im.crop((180,30,495,min(H,1050))).resize((410,1250)),(j*700,0));dr.text((j*700+415,15),f'Original # {k}',fill='white');c=im.crop(tuple(r['crown']));c.thumbnail((275,300));proof.paste(c,(j*700+420,50));d=im.crop(tuple(r['display']));d.thumbnail((275,450));proof.paste(d,(j*700+420,380));dr.text((j*700+420,900),f'row scale ~{rows[-1]["approxMetricRowPeriodM"]:.1f}m',fill='white')
proof.save(p/'proof-1133-private.jpg',quality=94)
rep={'sourceViews':rows,'architectHeightM':319.5,'architectFloorCount':66,'architectSource':'https://www.som.com/projects/sinar-mas-centre-formerly-white-magnolia-plaza/','crownMedianRGB':np.median([q['crownMedianRGB'] for q in rows],axis=0).tolist(),'approxCrownBandM':float(np.median([q['approxVisibleCrownBandM'] for q in rows])),'approxLowerUnlitZoneM':float(np.median([q['approxUnlitLowerZoneM'] for q in rows])),'nominalFloorPitchM':319.5/66,'limits':'Real CC0 April 2026 night imagery confirms distinctive golden crown and large variable LED display. Photographic brightness not radiance; row and height scales approximate, not surveyed. No exact time-specific display state or camera-fit claim.'};(p/'report-1133-public.json').write_text(json.dumps(rep,indent=2));print(rep)
