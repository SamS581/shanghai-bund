"""Triangulate static warm step-light centers and retaining guard corner
from actual frozen training views. Reserve fourth view for a reprojection
diagnostic; no whole-photo holdouts are used to fit."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387/north-plaza-817');M={int(q['name'].split('-')[1]):q for q in json.load(open(p/'sources-private.json'))}
tracks={
'step_light_upper':{3:[664.0,605.7],2:[694.4,572.1],1:[648.9,531.8]},
'step_light_middle':{3:[692.1,639.4],2:[723.4,594.5],1:[668.5,543.1]},
'step_light_lower':{3:[721.2,683.2],2:[755.3,623.1],1:[688.7,556.2]},
'near_retaining_top_corner':{2:[413,835],1:[608,591],0:[612,558]},
'far_outer_rail_cap':{3:[299,418],2:[214,431],1:[196,457]},
}
def ray(k,u):
 q=M[k];R=np.array(q['R']);f=q['focalPx'];r=np.array([(u[0]-500)/f,(u[1]-500)/f,1.])@R;r/=np.linalg.norm(r);return np.array(q['C']),r
def proj(P,k):
 q=M[k];v=(P-np.array(q['C']))@np.array(q['R']).T;return v[:2]/v[2]*q['focalPx']+500
def fit(o):
 I=np.eye(3);A=[];b=[]
 for k,u in o.items():
  C,r=ray(k,u);a=I-np.outer(r,r);A.append(a);b.append(a@C)
 P=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0];return least_squares(lambda P:np.concatenate([proj(P,k)-u for k,u in o.items()]),P,loss='soft_l1',f_scale=3,max_nfev=300).x
rows=[]
for name,o in tracks.items():
 P=fit(o);err=[np.linalg.norm(proj(P,k)-u) for k,u in o.items()];loo=[np.linalg.norm(proj(fit({j:v for j,v in o.items() if j!=k}),k)-u) for k,u in o.items()]
 reserve=proj(P,0).tolist() if 0 not in o else None
 rows.append({'feature':name,'worldM':P.tolist(),'medianPx':float(np.median(err)),'maxPx':float(max(err)),'looMedianPx':float(np.median(loo)),'looMaxPx':float(max(loo)),'reservedView0Prediction':reserve,'observations':o})
for r in rows:print(r['feature'],np.round(r['worldM'],3),r['medianPx'],r['looMedianPx'],r['reservedView0Prediction'])
(p/'tracks-818-private.json').write_text(json.dumps(rows,indent=2))
canvas=Image.new('RGB',(1600,800),'#191b1f');dr=ImageDraw.Draw(canvas)
for i,k in enumerate([3,2,1,0]):
 im=Image.open(p/f'stair-{k}-private.jpg');d=ImageDraw.Draw(im)
 for row in rows:
  P=proj(row['worldM'],k);u=row['observations'].get(k);d.ellipse((P[0]-5,P[1]-5,P[0]+5,P[1]+5),outline='lime',width=3)
  if u:d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=1)
  d.text((P[0]+7,P[1]+4),row['feature'][:20],fill='white',stroke_width=1,stroke_fill='black')
 im=im.resize((400,400));canvas.paste(im,(400*i,0));dr.text((400*i+8,8),f'VIEW {k} '+('RESERVED FOR LIGHTS' if k==0 else 'TRAIN'),fill='white')
 # Zoomed light area for inspection.
 center=proj(rows[1]['worldM'],k);box=(int(center[0]-100),int(center[1]-65),int(center[0]+100),int(center[1]+65));im2=Image.open(p/f'stair-{k}-private.jpg');d2=ImageDraw.Draw(im2)
 for row in rows[:3]:
  P=proj(row['worldM'],k);d2.ellipse((P[0]-4,P[1]-4,P[0]+4,P[1]+4),outline='lime',width=2)
 im2=im2.crop(box).resize((400,260));canvas.paste(im2,(400*i,425))
canvas.save(p/'tracks-818-proof-private.jpg',quality=92)
