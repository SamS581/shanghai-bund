"""Frozen roof fit compared against three wholly reserved native photos;
compare original mapped parts and candidate. These are geometric overlays,
not a claim of visible geometry: erroneous foreground shells still occlude."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'hotel-twins-1084';G=json.load(open(p/'actual-north-context-1029-private.json'));R=json.load(open(d/'geometry-1084-private.json'))['towers'];V={q['name']:q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='holdout'}
marks={98:{'holdout--160':[[283,185],[376,176]],'holdout--83':[[289,201],[369,194]],'holdout-121':[[298,233],[360,228]]},99:{'holdout--160':[[393,208],[502,209]],'holdout--83':[[390,219],[487,220]],'holdout-121':[[386,241],[461,242]]}}
def pr(X,q):
 r=(np.asarray(X)-q['C'])@np.asarray(q['R']).T;return r[...,:2]/r[...,2,None]*q['F']+[q['shape'][1]/2,q['shape'][0]/2]
def edge(P,q):
 v=pr(P,q);return np.array([v[np.argmin(v[:,0])],v[np.argmax(v[:,0])]])
rows=[];proof=Image.new('RGB',(3*480,440),'#222');dr=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',15)
for i,(k,q) in enumerate(V.items()):
 im=Image.open(p/(k+'-private.png')).convert('RGB');dd=ImageDraw.Draw(im)
 for a in R:
  id=a['id'];old=np.array(G[id]['V']);old=old[old[:,1]>90];new=np.asarray(a['roofRing']);ref=np.asarray(marks[id][k]);A=edge(old,q);B=edge(new,q);ea=np.linalg.norm(A-ref,axis=1);eb=np.linalg.norm(B-ref,axis=1);rows.append({'case':k,'towerId':id,'baseMeanRoofEdgePx':float(ea.mean()),'candidateMeanRoofEdgePx':float(eb.mean())})
  for P,col in [(old,'#fb6262'),(new,'#4affba')]:
   hull=cv2.convexHull(pr(P,q).astype('f4')).reshape(-1,2);dd.line([tuple(v) for v in hull]+[tuple(hull[0])],fill=col,width=2)
  for x,y in ref:dd.ellipse((x-3,y-3,x+3,y+3),fill='#ffcb58')
 im=im.crop((230,120,555,395));im.thumbnail((470,404));proof.paste(im,(480*i,0));dr.text((480*i+3,414),k+' | red old, green candidate, gold observed',font=font,fill='white')
proof.save(d/'reserve-1085-proof-private.jpg',quality=93);out={'rows':rows,'baseMeanEdgePx':float(np.mean([r['baseMeanRoofEdgePx'] for r in rows])),'candidateMeanEdgePx':float(np.mean([r['candidateMeanRoofEdgePx'] for r in rows])),'limits':'Approximate held-out visible roof edge annotations, independent of fit. Does not establish correct full tower volume or visual occlusion.'};(d/'reserve-1085-public.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
