"""Manual multi-view static feature tracks on north-end stair/guard.
Training photo picks only. Triangulate with frozen camera matrices;
explicit reprojection and leave-one-camera checks before geometry."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387/north-plaza-814');M={int(q['name'].split('-')[1]):q for q in json.load(open(p/'sources-private.json'))}
tracks={
 'rail_far_outer_top':{5:[608,455],4:[590,452],3:[519,453],2:[485,456],1:[453,464]},
 'rail_far_outer_foot':{5:[612,479],4:[591,477],3:[520,477],2:[485,482],1:[454,486]},
 'near_u_outer_cap':{5:[216,634],4:[492,724]},
 'near_u_inner_cap':{5:[323,662],4:[674,743]},
 'retaining_light_near':{3:[749,637],2:[836,630],1:[804,568]},
 'retaining_light_middle':{3:[647,590],2:[707,575],1:[701,543]},
 'retaining_light_far':{3:[577,554],2:[619,549],1:[615,529]},
}
def ray(k,uv):
 q=M[k];R=np.array(q['R']);f=q['focalPx'];r=np.array([(uv[0]-500)/f,(uv[1]-500)/f,1.])@R;r/=np.linalg.norm(r);return np.array(q['C']),r
def project(P,k):
 q=M[k];r=(P-np.array(q['C']))@np.array(q['R']).T;return r[:2]/r[2]*q['focalPx']+500
def fit(obs):
 I=np.eye(3);A=[];b=[]
 for k,u in obs.items():
  C,r=ray(k,u);a=I-np.outer(r,r);A.append(a);b.append(a@C)
 P=np.linalg.lstsq(np.concatenate(A),np.concatenate(b),rcond=None)[0]
 res=least_squares(lambda P:np.concatenate([project(P,k)-u for k,u in obs.items()]),P,loss='soft_l1',f_scale=3,max_nfev=300)
 return res.x
rows=[]
for n,obs in tracks.items():
 P=fit(obs);rr=[float(np.linalg.norm(project(P,k)-u)) for k,u in obs.items()];loo=[]
 if len(obs)>=3:
  for k,u in obs.items():loo.append(float(np.linalg.norm(project(fit({j:v for j,v in obs.items() if j!=k}),k)-u)))
 positive=all(((P-np.array(M[k]['C']))@np.array(M[k]['R']).T)[2]>0 for k in obs)
 rows.append({'feature':n,'worldM':P.tolist(),'observations':{str(k):v for k,v in obs.items()},'trainingErrorPx':rr,'medianPx':float(np.median(rr)),'looMedianPx':float(np.median(loo)) if loo else None,'looMaxPx':max(loo) if loo else None,'allPositive':bool(positive)})
r={'features':rows,'limits':'Manual correspondence initial fit; reject uncertain tracks and confirm exact corners before building any surface.'};(p/'tracks-816-private.json').write_text(json.dumps(r,indent=2))
for q in rows:print(q['feature'],np.round(q['worldM'],3),round(q['medianPx'],2),q['looMedianPx'],q['looMaxPx'])
