"""Focused manual multi-view shade tracks after rejection of ambiguous automatic
bright blob matches. These are point anchors only, not observed lamp topology."""
import json,numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
p=Path(__file__).resolve().parent/'endpoint-native-1044'
V=[q for q in json.load(open(p/'views-1044-private.json')) if q['heading']=='south'];train=[q for q in V if q['role']=='train']
# Fixed manual training picks for the first three distinct visible rail shades
# in closest training image. Other cameras show these progressively farther.
obs=[
 [[510.0385,394.7155],[484.6143,390.5289],[456.9808,387.8319],[393.2634,378.6580],[277.1470,375.0957],[102.9597,364.2791]],
 [[525,395],[494,391],[482,389],[426,383],[355,376],[258.94,367.88]],
 [[540,396],[518,391],[503,390],[448,383],[399,377],[336.41,368.73]]
]
def project(W,q):
 r=(W-np.array(q['C']))@np.array(q['R']).T;return r[:2]/r[2]*q['F']+[700,425]
f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',15);grid=Image.new('RGB',(180*9,140*3),'#111');g=ImageDraw.Draw(grid);rows=[]
for i,(o,seed) in enumerate(zip(obs,[[99,2.05,313],[103,2.05,323],[109,2.05,333]])):
 fun=lambda W:np.concatenate([project(W,q)-u for q,u in zip(train,o)])
 res=least_squares(fun,seed,loss='soft_l1',f_scale=2,max_nfev=100);P=res.x
 errors=np.linalg.norm(fun(P).reshape(-1,2),axis=1)
 row={'anchor':i+1,'worldM':P.tolist(),'trainingViews':len(train),'medianTrainingReprojectionPx':float(np.median(errors)),'maxTrainingReprojectionPx':float(errors.max()),'trainingPoints':o,'reservedProjectedPositions':{}}
 for j,q in enumerate(V):
  u,v=project(P,q);im=Image.open(p/(q['name']+'-private.jpg'));a=int(u)-50;b=int(v)-40;crop=im.crop((a,b,a+100,b+88));d=ImageDraw.Draw(crop);d.ellipse((47,37,53,43),outline='cyan');grid.paste(crop.resize((160,112)),(j*180,i*140));g.text((j*180,i*140+112),q['name'].replace('south-',''),font=f,fill='white')
  if q['role']=='holdout':row['reservedProjectedPositions'][q['name']]=[float(u),float(v)]
 rows.append(row)
grid.save(p/'manual-shade-tracks-1048-private.jpg',quality=95)
(p/'manual-shade-tracks-1048-private.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
