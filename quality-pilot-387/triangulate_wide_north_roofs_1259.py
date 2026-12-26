"""Triangulate two intermediate roof landmarks from training-only image
tracks. Five views fit; remaining two training views report generalization.
No whole-photo reserves inspected or used. Registration obtained from fixed
mapped East Raffles roof, not these target roofs."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227');Q=json.load(open(p/'registration-1247-private.json'))['trainingViews']
# Manually marked roof midpoint of stepped dark slab and smaller rounded roof.
obs={'darkStepped':[ [593,421],[586,420],[584,412],[575,412],[577,408],[600,401],[599,395]],'smallRounded':[[537,450],[526,449],[516,450],[494,449],[486,444],[497,437],[483,435]]}
def proj(q,P):
 r=(np.array(P)-np.asarray(q['C']))@np.asarray(q['R']).T
 H,W=q['shape'];return r[:2]/r[2]*q['F']+[W/2,H/2]
rows=[]
for name,ob in obs.items():
 O=np.array(ob);fit=least_squares(lambda P:np.concatenate([proj(q,P)-a for q,a in zip(Q[:5],O[:5])]),[1400,175,-1800],bounds=([750,25,-4500],[3500,400,-850]),loss='soft_l1',f_scale=3,max_nfev=500);P=fit.x;pred=np.array([proj(q,P) for q in Q]);e=np.linalg.norm(pred-O,axis=1)
 rows.append({'target':name,'centerXYZ':P.tolist(),'fitMedianPx':float(np.median(e[:5])),'trainingCheckPx':e[5:].tolist(),'observed':O.tolist(),'predicted':pred.tolist(),'limits':'Manual roof midpoint; no exact building identity or envelope chosen.'})
 print(name,'center',P,'fit',np.median(e[:5]),'check',e[5:],flush=True)
(p/'intermediate-roofs-1259-private.json').write_text(json.dumps(rows,indent=2))
out=Image.new('RGB',(1600,620*4),'#222')
for i,q in enumerate(Q):
 im=Image.open(p/(q['name']+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im)
 for c,z in zip(['lime','cyan'],rows):
  a=np.array(z['observed'][i]);b=np.array(z['predicted'][i]);dr.ellipse((a[0]-4,a[1]-4,a[0]+4,a[1]+4),outline='white',width=1);dr.line([tuple(a),tuple(b)],fill=c,width=2);dr.ellipse((b[0]-2,b[1]-2,b[0]+2,b[1]+2),fill=c)
 x=i%2*800;y=i//2*620;out.paste(im,(x,y));ImageDraw.Draw(out).text((x+4,y+602),q['name']+(' check' if i>=5 else ' fit'),fill='white')
out.save(p/'intermediate-roofs-1259-proof-private.jpg',quality=93)
