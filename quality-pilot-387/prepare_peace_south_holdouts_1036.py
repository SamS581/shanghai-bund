import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent/'peace-body-1022';Q={q['name']:q for q in json.load(open(p/'views-1022-private.json'))};r=json.load(open(p/'peace-south-body-1035-public.json'));O=np.array(r['planeOriginM']);T=np.array(r['axisWorld'])
rect={'holdout--139':[(355,554),(497,427),(492,775),(345,788)],'holdout--83':[(230,494),(552,424),(549,716),(220,729)]}
rows=[]
for k,poly in rect.items():
 q=Q[k];H,W=q['shape'];im=Image.new('L',(W,H));ImageDraw.Draw(im).polygon(poly,fill=255);M=np.array(im)>0
 u0,u1=r['uBoundsM'];v0,v1=r['vBoundsM'];P=np.array([O+T*u+[0,y,0] for u,y in [(u0,6),(u1,6),(u1,33),(u0,33)]])
 x=(P-q['C'])@np.array(q['R']).T;uv=x[:,:2]/x[:,2:]*q['F']+[W/2,H/2];im=Image.new('L',(W,H));ImageDraw.Draw(im).polygon([tuple(x) for x in uv],fill=255);M&=np.array(im)>0
 Image.fromarray(M.astype('u1')*255).save(p/(k+'-south-roi-1036.png'));rows.append({'case':k,'fixedRoiPixels':int(M.sum()),'sourcePolygon':poly})
(p/'holdout-south-roi-1036-public.json').write_text(json.dumps({'rows':rows},indent=2));print(rows)
