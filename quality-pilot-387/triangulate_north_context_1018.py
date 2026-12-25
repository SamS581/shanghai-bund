"""Training-only long-baseline triangulation of distinctive northern roof
corners. Manually measured pixels from native calibrated crops (not exact
survey), robustly fit one metric ray intersection per landmark."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'north-context-1016';Q={q['name']:q for q in json.load(open(p/'views-1016-private.json'))}
# Source pixel picks ordered by station; distinguish front eave from roof top.
keys=['train--189','train--142','train--91','train--21','train-59','train-150','train-250']
picks={
 'tall roof left':[(765,66),(758,70),(754,76),(746,86),(752,92),(765,98),(770,105)],
 'tall roof right':[(822,66),(817,71),(811,77),(798,86),(802,93),(815,99),(817,105)],
 'west twin front roof left':[(291,179),(284,192),(285,202),(277,213),(285,225),(301,236),(305,241)],
 'west twin front roof right':[(380,169),(370,182),(369,194),(350,211),(352,218),(356,230),(357,234)],
 'east twin roof left':[(403,201),(398,209),(394,219),(380,232),(384,242),(391,245),(390,250)],
 'east twin roof right':[(508,199),(495,208),(487,218),(465,231),(465,242),(461,245),(456,249)],
 'arched crown apex':[(106,125),(109,146),(128,164),(125,188),(145,204),(163,218),(172,229)],
}
def project(P,q):
 v=(np.asarray(P)-q['C'])@np.array(q['R']).T;return v[:2]/v[2]*q['F']+np.array(q['shape'][::-1])/2
def fit(obs):
 A=[];b=[]
 for k,uv in obs:
  q=Q[k];assert q['role']=='train';d=np.r_[(np.array(uv)-np.array(q['shape'][::-1])/2)/q['F'],1.]@q['R'];d/=np.linalg.norm(d);M=np.eye(3)-np.outer(d,d);A.append(M);b.append(M@q['C'])
 initial=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0]
 f=lambda P:np.concatenate([project(P,Q[k])-uv for k,uv in obs]);s=least_squares(f,initial,loss='huber',f_scale=2.5,max_nfev=100);err=np.linalg.norm(f(s.x).reshape(-1,2),axis=1)
 return s.x,err
rows=[]
for label,vs in picks.items():
 obs=list(zip(keys,vs));P,e=fit(obs);rows.append({'landmark':label,'worldM':P.tolist(),'trainingMedianReprojectionPx':float(np.median(e)),'trainingMaxReprojectionPx':float(e.max()),'perViewErrorsPx':e.tolist(),'trainingPoints':{k:list(v) for k,v in obs}});print(label,P,round(np.median(e),2),round(e.max(),2))
(p/'roof-fit-1018-public.json').write_text(json.dumps({'rows':rows,'limits':'Manually chosen training roof corners; depth stability depends on parallax and point identity. No heldout reference used, no geometry edits.'},indent=2))
grid=Image.new('RGB',(1800,640*4));colors=['red','yellow','cyan','lime','magenta','orange','white'];font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
for i,k in enumerate(keys):
 im=Image.open(p/(k+'-private.png')).convert('RGB');d=ImageDraw.Draw(im)
 for j,q in enumerate(rows):
  x,y=q['trainingPoints'][k];u,v=project(q['worldM'],Q[k]);col=colors[j];d.ellipse((x-4,y-4,x+4,y+4),outline=col,width=2);d.line((x,y,u,v),fill=col,width=2);d.line((u-5,v,u+5,v),fill=col,width=2);d.line((u,v-5,u,v+5),fill=col,width=2)
 d.text((5,5),k+' circle observed / cross fitted',fill='white',font=font,stroke_width=2,stroke_fill='black');grid.paste(im,(900*(i%2),640*(i//2)))
grid.save(p/'roof-fit-1018-training-private.jpg',quality=91)
