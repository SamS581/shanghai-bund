"""Freeze independent visible body masks after candidate atlas prepared."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent/'peace-body-1022';Q={q['name']:q for q in json.load(open(p/'views-1022-private.json'))};r=json.load(open(p/'peace-east-body-1026-public.json'));O=np.array(r['planeOriginM']);T=np.array(r['axisWorld'])
# Whole-photo reserve source mask polygons, conservative visible body region.
rect={'holdout--139':[(540,428),(770,436),(783,741),(538,752)],'holdout--83':[(576,438),(716,465),(721,718),(574,737)]}
rows=[]
for k,poly in rect.items():
 q=Q[k];assert q['role']=='holdout';H,W=q['shape'];m=Image.new('L',(W,H));d=ImageDraw.Draw(m);d.polygon(poly,fill=255);M=np.array(m)>0
 # Use projected exact interior of texture-supported plane, not other building.
 U=[r['uBoundsM'][0],r['uBoundsM'][1]];Y=[max(5,r['vBoundsM'][0]),min(33,r['vBoundsM'][1])]
 P=np.array([O+T*u+[0,y,0] for u,y in [(U[0],Y[0]),(U[1],Y[0]),(U[1],Y[1]),(U[0],Y[1])]])
 v=(P-q['C'])@np.array(q['R']).T;uv=v[:,:2]/v[:,2:]*q['F']+[W/2,H/2];m=Image.new('L',(W,H));ImageDraw.Draw(m).polygon([tuple(x) for x in uv],fill=255);M&=np.array(m)>0
 Image.fromarray(M.astype('u1')*255).save(p/(k+'-body-roi-1027.png'));rows.append({'case':k,'fixedRoiPixels':int(M.sum()),'sourcePolygon':poly})
(p/'holdout-roi-1027-public.json').write_text(json.dumps({'rows':rows},indent=2));print(rows)
