"""Quantify local along/cross-track camera spread from frozen training poses.
PCA residual includes curvature and pose uncertainty; not a designed baseline.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
m=json.load(open('capture/poses.json'));p=np.array([q['cameraLocalM'] for q in m['poses'] if q['role']=='train']);p=p[p[:,2].argsort()];c=np.cumsum(np.r_[0,np.linalg.norm(np.diff(p[:,[0,2]],axis=0),axis=1)])
rows=[]
for i in range(len(p)):
 a=p[abs(c-c[i])<=15][:,[0,2]]
 if len(a)<6:continue
 a-=a.mean(0);_,sv,v=np.linalg.svd(a,full_matrices=False);cross=a@v[1];along=a@v[0];rows.append({'stationIndex':i,'pathM':float(c[i]),'cameraCount':len(a),'crossTrack90m':float(np.percentile(cross,95)-np.percentile(cross,5)),'alongTrack90m':float(np.percentile(along,95)-np.percentile(along,5)),'crossTrackRMSm':float(np.sqrt(np.mean(cross**2)))})
r={'cameraCount':len(p),'localWindows':len(rows),'windowRadiusM':15,'medianCrossTrack90m':float(np.median([q['crossTrack90m'] for q in rows])),'p90CrossTrack90m':float(np.percentile([q['crossTrack90m'] for q in rows],90)),'medianAlongTrack90m':float(np.median([q['alongTrack90m'] for q in rows])),'medianCrossTrackRMSm':float(np.median([q['crossTrackRMSm'] for q in rows])),'source':'Frozen training camera centers only','limits':'PCA local tangent residual includes route curvature and registration uncertainty; it is not actual designed lateral lane separation. Captures are single longitudinal pass. A separate lateral pass is likely useful for close-range disocclusions; no promised quality threshold.','rows':rows};json.dump(r,open('checkpoint-294-capture-baseline-audit.json','w'),indent=2)
W,H=1280,640;o=Image.new('RGB',(W,H),(249,249,246));d=ImageDraw.Draw(o)
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf';bold='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf';f=lambda s:ImageFont.truetype(font,s);b=lambda s:ImageFont.truetype(bold,s)
d.text((55,32),'The capture is long, but the sideways baseline is limited',font=b(32),fill='#17252d');d.text((55,78),'144 frozen training cameras | 30 m local windows | PCA-derived local tangent',font=f(19),fill='#42515b')
x0,x1,y0,y1=72,1210,142,475
def x(g):return x0+(x1-x0)*g/c[-1]
def y(g):return y1-(y1-y0)*g/7
for g in range(8):
 yy=y(g);d.line((x0,yy,x1,yy),fill='#dddeda',width=1);d.text((x0-33,yy-10),str(g)+' m',font=f(14),fill='#46525a')
d.rectangle((x0,y(6.4),x1,y(6.26)),fill='#d0d6db');d.text((x0+14,y(6.4)-28),'Current bounded walking width ≈6.3–6.4 m',font=b(17),fill='#556875')
d.line([(x(q['pathM']),y(q['crossTrack90m'])) for q in rows],fill='#0f817d',width=4)
median=r['medianCrossTrack90m'];d.line((x0,y(median),x1,y(median)),fill='#708c8a',width=2);d.text((x0+14,y(3.1)),'Median cross-track spread ≈1.13 m (teal guide)',font=b(17),fill='#176f6b')
for k in range(0,int(c[-1])+1,100):
 xx=x(k);d.line((xx,y1,xx,y1+8),fill='#4b5a62',width=2);d.text((xx-12,y1+13),str(k),font=f(16),fill='#46525a')
d.text((x0,515),'Distance along capture path (metres)',font=f(18),fill='#46525a')
d.text((55,568),'The local cross-track spread includes registration and path curvature; it is not a deliberate parallel capture.',font=f(17),fill='#46525a');d.text((55,596),'A wider walk can reveal surfaces that never appeared in the original pass.',font=f(17),fill='#46525a')
o.save('Bund-Capture-Baseline-Audit.jpg',quality=94)
print({k:v for k,v in r.items() if k!='rows'})
