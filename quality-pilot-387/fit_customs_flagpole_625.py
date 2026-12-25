"""Triangulate actual flagpole top and base from eleven original northern/southern perspective
training crops. Fit one shared horizontal axis and two heights, not a
guessed decorative extension. Flag cloth dimensions approximate."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387/customs-south-clock-592');D={int(a['key'].replace('view-','')):a for a in json.load(open(p/'manifest.json'))['sources']}; D.update({int(a['key'].replace('view-','')):a for a in json.load(open(p.parent/'customs-north-clock-598/manifest.json'))['sources']})
obs={155:{'top':[602,448],'base':[602,506.5]},175:{'top':[597,456.5],'base':[596.5,514]},205:{'top':[595,470.5],'base':[595,521.5]},235:{'top':[593,483.5],'base':[593,530]},265:{'top':[594.5,496],'base':[594,537.5]},285:{'top':[592.5,504.5],'base':[592.5,542.5]}}
obs.update({-20:{'top':[610,474.0],'base':[610,522.1]},0:{'top':[610.5,464.9],'base':[610,516.0]},30:{'top':[610,449.7],'base':[610,507.0]},55:{'top':[608.5,443.5],'base':[608.5,501.9]},75:{'top':[607.5,434.6],'base':[609,498.6]}})
def pred(a,z,k):
 X=np.array([a[0],a[3] if k=='top' else a[2],a[1]]);q=D[z];v=np.array(q['rotationWorldToCamera'])@(X-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsicsNormalized'];w,h=q['imageSize'];return v[:2]/v[2]*[fx*w,fy*h]+[cx*w,cy*h]
def err(a,keys):return np.concatenate([pred(a,z,k)-u for z in keys for k,u in obs[z].items()])
a=least_squares(lambda x:err(x,list(obs)),[-58.8,114.45,68.4,76.],bounds=([-64,109,65,70],[-53,119,72,82]),loss='soft_l1',f_scale=2).x
e=np.linalg.norm(err(a,list(obs)).reshape(-1,2),axis=1);L=[]
for z in obs:
 b=least_squares(lambda x:err(x,[k for k in obs if k!=z]),a,bounds=([-64,109,65,70],[-53,119,72,82]),loss='soft_l1',f_scale=2).x;L.extend(np.linalg.norm(err(b,[z]).reshape(-1,2),axis=1).tolist())
r={'axisXZ':a[:2].tolist(),'baseY':float(a[2]),'topY':float(a[3]),'lengthM':float(a[3]-a[2]),'medianFitPx':float(np.median(e)),'medianLeaveOneCameraOutPx':float(np.median(L)),'observations':obs,'limits':'Measured upright pole from two-sided camera network center and length; flag shape, width and wind phase modeled from observation. Need actual heldout verification.'}
(p/'flagpole-fit-625-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
