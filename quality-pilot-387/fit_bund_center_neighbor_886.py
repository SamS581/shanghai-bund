"""Train-only multi-view ray fit of the green-glazed upper floor corner
of the neighboring western tower. Reserved source station 220m verifies
both upper/lower corner; side edges less certain, used as estimates only."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/bund-center-871');M={q['key']:q for q in json.load(open(d/'manifest-private.json'))}
tracks={'frontCornerUpperGlass':{160:[496,551],175:[520,551],183:[541,551],199:[577,553],220:[625,550],245:[688,548]},'frontCornerLowerGlass':{160:[496,581],175:[520,581],183:[541,582],199:[577,585],220:[625,585],245:[688,583]},'leftUpperGlass':{175:[443,550],183:[467,554],199:[493,555],220:[539,556],245:[593,554]},'rightUpperGlass':{160:[534,563],175:[555,563],183:[584,566],199:[607,565],220:[655,565],245:[718,564]}}
def project(k,X):
 q=M[k];v=(X-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+384
rows={}
for name,obs in tracks.items():
 train=[k for k in obs if k!=220];A=np.zeros((3,3));b=np.zeros(3)
 for k in train:
  q=M[k];C=np.array(q['cameraWorldM']);v=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(obs[k])-384)/q['focalPx'],1];v/=np.linalg.norm(v);P=np.eye(3)-np.outer(v,v);A+=P;b+=P@C
 X=least_squares(lambda X:np.concatenate([project(k,X)-obs[k] for k in train]),np.linalg.solve(A,b),loss='soft_l1',f_scale=2).x
 e={k:float(np.linalg.norm(project(k,X)-v)) for k,v in obs.items()};rows[name]={'worldM':X.tolist(),'trainingMedianPx':float(np.median([e[k] for k in train])),'reservedPx':e[220],'maxTrainingPx':max(e[k] for k in train),'accepted':bool(max(e[k] for k in train)<5 and e[220]<5),'errors':e}
a=json.load(open(d/'neighbor-audit-883-public.json'))['rows'][0];rep={'genericObject':a['name'],'oldTopM':a['boundsBlenderM'][1][2],'skyContradictionRays':a['skyRays'],'conservativeUpperRoofCapM':a['candidateCapM'],'tracks':rows,'limits':'Two front corner tracks pass a reserved training view. Side endpoints are approximate and not accepted as measurements. Old mapped lower mass retained; upper roof/wing inferred from actual source silhouette, 8m+ height reduction requires actual heldout validation.'};(d/'neighbor-fit-886-public.json').write_text(json.dumps(rep,indent=2));print(rep)
out=Image.new('RGB',(1200,720),'black');g=ImageDraw.Draw(out)
for i,k in enumerate([160,175,183,199,220,245]):
 im=Image.open(d/f'crown-{k}.jpg');dd=ImageDraw.Draw(im)
 for n,obs in tracks.items():
  if k not in obs:continue
  a=np.array(obs[k]);b=project(k,np.array(rows[n]['worldM']));dd.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline='white',width=2);col='lime' if rows[n]['accepted'] else 'red';dd.ellipse((b[0]-3,b[1]-3,b[0]+3,b[1]+3),outline=col,width=2)
 a=np.array(tracks['frontCornerUpperGlass'][k]);ss=(int(a[0]-105),495,int(a[0]+105),630);im=im.crop(ss).resize((400,257));x=i%3*400;y=i//3*340;out.paste(im,(x,y+25));g.text((x+4,y+4),str(k)+'m '+('reserved' if k==220 else 'fit'),fill='white')
out.save(d/'neighbor-fit-886-proof-private.jpg',quality=95)
