"""Show actual baseline against same frozen geometry-registered modern
2026 whole-photo camera. Radial sampling exact to modeled pinhole lens.
No material adjustment or source training."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/modern-west-night-1187');d=p/'actual';Q=json.load(open(p/'registration-1187-private.json'));rows=[];rep=[]
for q in Q:
 k=f"west-{q['index']:02d}";f=d/'base'/(k+'-oidn.png')
 if not f.exists():continue
 b=Image.open(f).convert('RGB');rw,rh=b.size;w,h=q['size'];focal=q['K'][0][0];k1=q['radialK1'];Y,X=np.mgrid[:rh,:rw].astype('f4');x=(X+.5-rw/2)*w/rw/focal;y=(Y+.5-rh/2)*w/rw/focal;r=1+k1*(x*x+y*y);mx=w/2+focal*x*r-.5;my=h/2+focal*y*r-.5;orig=np.asarray(Image.open(p/(k+'.jpg')).convert('RGB').resize((w,h),Image.Resampling.LANCZOS));ref=Image.fromarray(cv2.remap(orig,mx,my,cv2.INTER_LINEAR));ref.save(d/(k+'-ref-undistorted.png'))
 panel=Image.new('RGB',(rw*2,rh+24),'#222');dr=ImageDraw.Draw(panel);panel.paste(ref,(0,0));panel.paste(b,(rw,0));dr.text((4,rh+4),'Independent April 2026 photograph',fill='white');dr.text((rw+4,rh+4),'Actual current physical baseline',fill='white');rows.append(panel)
 rep.append({'view':k,'actualRender':True,'resolution':[rw,rh],'geometryReservedMedianPx1200':q['reservedMedianPx']})
if rows:
 out=Image.new('RGB',(max(x.width for x in rows),sum(x.height for x in rows)));y=0
 for x in rows:out.paste(x,(0,y));y+=x.height
 out.save(d/'baseline-comparison-1192-private.jpg',quality=94)
(d/'baseline-1192-public.json').write_text(json.dumps({'views':rep,'limits':'Actual current baseline at geometry-registered independent 2026 offshore views. Diagnostic not validated walking viewpoint; night illumination and building shapes still mismatched.'},indent=2));print(rep)
