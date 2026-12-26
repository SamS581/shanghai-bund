"""Triangulate stationary visible construction crane pivot clusters from
same-date long-baseline 2026 dusk views. Boom directions visibly change
between captures, so no exact single orientation claimed. Use close
adjacent-day source only to identify typical luffing-boom construction.
Five training positions fit, two distinct source position checks; no
whole-photo reserve images/colors fit."""
from pathlib import Path
import json,numpy as np,cv2
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'registration-1247-private.json'))['trainingViews'];site=np.asarray(json.load(open(p/'profile-1231-private.json')).get('site',[]))
# Site polygon may reside in original fit record; use known roof profile
# center/radius as bounded stationary mast prior.
r=json.load(open(p/'profile-1231-public.json'));center=np.asarray(r['centerXZ']);top=float(r['estimatedCoreTopY'])
obs={'leftPivot':[[373,298],[373,298],[375,297],[371,298],[377,296],[399,295],[408,293]],'rightPivot':[[409,291],[408,291],[409,290],[404,291],[409,291],[426,290],[434,290]]}
def proj(q,P):
 d=(P-np.array(q['C']))@np.asarray(q['R']).T;h,w=q['shape'];return d[:2]/d[2]*q['F']+[w/2,h/2]
rows=[]
for n,ob in obs.items():
 O=np.asarray(ob,float)
 def fun(P):
  e=np.concatenate([proj(q,P)-o for q,o in zip(Q[:5],O[:5])]);dist=np.linalg.norm(P[[0,2]]-center);return np.r_[e,max(0,dist-38)*.6,max(0,top+4-P[1])*.8]
 x=np.array([center[0],top+21,center[1]]);f=least_squares(fun,x,bounds=([center[0]-55,top,center[1]-55],[center[0]+55,top+70,center[1]+55]),loss='soft_l1',f_scale=2.5,max_nfev=500);P=f.x;pred=np.array([proj(q,P) for q in Q]);e=np.linalg.norm(pred-O,axis=1);row={'pivot':n,'worldXYZ':P.tolist(),'fitMedianPx':float(np.median(e[:5])),'sourceCheckErrorsPx':e[5:].tolist(),'distanceFromCoreCenterM':float(np.linalg.norm(P[[0,2]]-center)),'observed':O.tolist(),'predicted':pred.tolist()};rows.append(row);print(row['pivot'],P,row['fitMedianPx'],row['sourceCheckErrorsPx'],flush=True)
rep={'rows':[{k:v for k,v in z.items() if k not in ['observed','predicted']} for z in rows],'limits':'Stationary crane pivot clusters approximate 2–5 px wide. Boom orientation varies in the actual time sequence, so a representative source-inspired configuration must be explicitly modeled, not presented as exact. Existing site/core prior and known camera control; material not fitted.'};(p/'lot91-crane-pivots-1297-public.json').write_text(json.dumps(rep,indent=2));(p/'lot91-crane-pivots-1297-private.json').write_text(json.dumps(rows,indent=2))
proof=Image.new('RGB',(1600,620*4),'#222')
for i,q in enumerate(Q):
 im=Image.open(p/(q['name']+'-private.png')).convert('RGB');g=ImageDraw.Draw(im)
 for z,c in zip(rows,['lime','orange']):
  a=np.asarray(z['observed'][i]);b=np.asarray(z['predicted'][i]);g.ellipse((a[0]-4,a[1]-4,a[0]+4,a[1]+4),outline='white',width=1);g.line([tuple(a),tuple(b)],fill=c,width=2);g.ellipse((b[0]-2,b[1]-2,b[0]+2,b[1]+2),fill=c)
 x=i%2*800;y=i//2*620;proof.paste(im,(x,y));ImageDraw.Draw(proof).text((x+4,y+602),q['name']+(' check' if i>=5 else ' fit'),fill='white')
proof.save(p/'lot91-crane-pivots-1297-proof-private.jpg',quality=94)
