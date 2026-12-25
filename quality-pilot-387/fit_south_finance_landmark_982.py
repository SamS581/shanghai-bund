"""Triangulate native source dome bulb and left parapet edge of the
prominent southern art-deco roof. Fit only designated training marks,
report reserved other training and whole-photo holdout reprojection.
Approximate manual pixel marks; exact roof structure not established."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/south-finance-981');views={q['name']:q for q in json.load(open(p/'views-981-private.json'))}
names=['train-18','train-59','train-100','train-150','train-191','train-235','train-285','holdout-50','holdout-143','holdout-229']
marks={'crownBulb':[(374,217),(376,208),(380,201),(380,187),(377,171.5),(378,155),(375.5,132.5),(375,212),(381,190.5),(378.5,157)],'leftBodyParapet':[(332,286),(330,280),(331.5,274),(328,269),(319.5,260),(313,251),(301,238),(332,282),(329,269),(314,251)],'rightBodyParapet':[(401,279),(403,276),(410,271),(416,263),(416,255),(421,244),(425,230),(403,275),(414,265),(422,244)]}
tr=['train-18','train-59','train-150','train-191','train-285'];reserve=[n for n in names if n not in tr]
def project(X,v):
 V=(X-np.array(v['C']))@np.array(v['R']).T;return V[:2]/V[2]*v['F']+np.array(v['shape'][::-1])/2-.5
results={}
for label,pts in marks.items():
 M=dict(zip(names,pts));cent=np.array([views[k]['C'] for k in tr]);r=[]
 for k in tr:
  v=views[k];R=np.asarray(v['R']);u=(np.array(M[k])+.5-np.array(v['shape'][::-1])/2)/v['F'];x=np.r_[u,1.]@R;r.append(x/np.linalg.norm(x))
 r=np.array(r);Q=np.eye(3)-r[:,:,None]*r[:,None,:];P=np.linalg.lstsq(Q.sum(0),np.einsum('nij,nj->i',Q,cent),rcond=None)[0]
 def res(P):return np.concatenate([project(P,views[k])-M[k] for k in tr])
 P=least_squares(res,P,loss='soft_l1',f_scale=2).x;errors={k:float(np.linalg.norm(project(P,views[k])-M[k])) for k in names}
 results[label]={'worldM':P.tolist(),'trainingMedianPx':float(np.median([errors[k] for k in tr])),'reservedTrainingMedianPx':float(np.median([errors[k] for k in reserve if k.startswith('train')])),'wholePhotoHoldoutMedianPx':float(np.median([errors[k] for k in reserve if k.startswith('holdout')])),'allErrorsPx':errors}
# Holdout figure uses reserve only, no fitting.
grid=Image.new('RGB',(3*800,704),'#222');dr=ImageDraw.Draw(grid)
for i,k in enumerate([k for k in reserve if k.startswith('holdout')]):
 im=Image.open(p/(k+'-private.png'));g=ImageDraw.Draw(im)
 for label,r in results.items():
  u,v=project(np.array(r['worldM']),views[k]);x,y=marks[label][names.index(k)];g.ellipse((x-4,y-4,x+4,y+4),outline='yellow',width=2);g.line((u-6,v,u+6,v),fill='lime',width=2);g.line((u,v-6,u,v+6),fill='lime',width=2)
 grid.paste(im,(i*800,0));dr.text((i*800+5,683),k+' actual source | yellow marked, green projected',fill='white')
grid.save(p/'landmark-holdout-982-private.jpg',quality=95)
rep={'fitTrainingViews':tr,'reservedViews':reserve,'results':results,'controlsAccepted':{k:bool(r['wholePhotoHoldoutMedianPx']<5 and r['trainingMedianPx']<4) for k,r in results.items()},'limits':'Manually matched landmarks, not full facade/crown. World shape and footprint identity require independent actual scene overlap check.'};(p/'fit-982-public.json').write_text(json.dumps(rep,indent=2));print(rep)
