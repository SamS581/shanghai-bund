"""Evaluate fixed, independently held-out roof and scene regions. Holdout points solely for evaluation."""
from pathlib import Path
from PIL import Image,ImageDraw
import json,numpy as np
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-south-historic-render-1900'
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};F=json.load(open(J/'signal-south-historic-plan-1901/historic-plan-public.json'));crop=[600,0,1100,420]
regions={74:(820,168,1005,260),76:(843,144,1080,245),80:(890,95,1100,192)}
marks={74:{'apex':[900,182],'left':[824,239],'near':[924,210],'dome':[968,183]},76:{'apex':[927,162],'left':[850,219],'near':[961,188],'dome':[1025,155]},80:{'apex':[994,119],'left':[900,175],'near':[1029,149]}}
P={'apex':F['pyramid']['apexXYZ'],'near':F['pyramid']['cornersXYZ'][0],'left':F['pyramid']['cornersXYZ'][1],'dome':F['dome']['centreXYZ']}
old={'apex':[260.74,50.83,722.54],'near':[249.48,43.56,720.36],'left':[272.75,43.56,722.66]}
def proj(i,X):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=np.array(X)-C;z=d@f;return np.array([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z])
def a(im):return np.asarray(im.convert('RGB'),np.float32)/255
R=[];mont=Image.new('RGB',(1500,3*445),'#20252a');d=ImageDraw.Draw(mont)
for k,i in enumerate(regions):
 assert cams[i]['role']=='local reserve'
 p=Image.open(A/f'{i}-source-private.png').crop(crop);b=Image.open(O/f'{i}-baseline.png');c=Image.open(O/f'{i}-candidate.png');ref,b0,c0=map(a,[p,b,c]);x0,y0,x1,y1=regions[i];sl=(slice(y0,y1),slice(x0-crop[0],x1-crop[0]));eb=np.abs(ref-b0);ec=np.abs(ref-c0)
 r={'row':i,'wholeMAE':[float(eb.mean()),float(ec.mean())],'roofFixedROI':regions[i],'roofMAE':[float(eb[sl].mean()),float(ec[sl].mean())],'landmarks':{}}
 for key,xy in marks[i].items():
  r['landmarks'][key]={'candidateErrorPx':float(np.linalg.norm(proj(i,P[key])-xy)),'oldErrorPx':float(np.linalg.norm(proj(i,old[key])-xy))if key in old else None}
 for key in ['whole','roof']:r[key+'ImprovementPct']=100*(1-r[key+'MAE'][1]/r[key+'MAE'][0])
 R.append(r);y=k*445
 for j,(label,im) in enumerate([('Independent photograph',p),('Before: physical render',b),('Candidate: physical render',c)]):
  d.text((j*500+9,y+4),f'{i} | {label}',fill='white');mont.paste(im,(j*500,y+24))
 print(i,'whole',r['wholeImprovementPct'],'roof',r['roofImprovementPct'],r['landmarks'])
mont.save(O/'holdout-comparison-private.jpg',quality=93)
(O/'historic-eval-public.json').write_text(json.dumps({'limits':'Fixed ROIs and approximate hand-marked independent roof points; no holdout imagery used to fit candidate; nearest roof corner correspondences approximate. Pixel error not photorealism.','results':R},indent=2))
