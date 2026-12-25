"""Locate the two other photographed vendor clusters in three+/training views.
Rectified blue kiosk front panels use only actual unobstructed train crops.
Umbrella geometry and red cart body are repeated estimated style.
"""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1);p=Path('quality-pilot-387/vendor-profile-559');C={q['label']:q for q in json.load(open(p/'cases-private.json'))}
groups=[
 {'label':'northern','views':['79.58','83.01','86.43'],'corners':{'roofL':[[1354,798],[925,784],[447,828]],'roofR':[[1511,788],[1077,778],[633,817]],'counterL':[[1320,925],[899,920],[458,952]],'counterR':[[1447,913],[1061,907],[640,943]],'baseL':[[1311,981],[896,972],[471,1012]],'baseR':[[1434,969],[1058,963],[646,1008]]},'textureSource':'83.01','umbrellaApex':{'76.30':[1410,664],'79.58':[1065,688],'83.01':[586,679],'86.43':[24,706]}},
 {'label':'southern','views':['-55.91','-49.73','-46.43'],'corners':{'roofL':[[1149,697],[652,694],[337,717]],'roofR':[[1243,691],[755,691],[470,710]],'counterL':[[1134,778],[655,778],[356,811]],'counterR':[[1232,772],[760,776],[485,799]],'baseL':[[1128,818],[660,820],[362,851]],'baseR':[[1221,809],[765,812],[490,839]]},'textureSource':'-49.73','umbrellaApex':{'-58.63':[1157,600],'-55.91':[945,610],'-49.73':[380,611]}}]
def tri(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for k,pt in obs.items():
  q=C[k+'-train'];r=np.r_[(np.asarray(pt)+.5-q['size']/2)/q['focalPx'],1]@np.asarray(q['RworldToCamera']);r/=np.linalg.norm(r);N=np.eye(3)-np.outer(r,r);A+=N;b+=N@q['C']
 P=np.linalg.solve(A,b);e=[]
 for k,pt in obs.items():
  q=C[k+'-train'];v=(P-q['C'])@np.asarray(q['RworldToCamera']).T;uv=q['focalPx']*v[:2]/v[2]+q['size']/2-.5;e.append(float(np.linalg.norm(uv-pt)))
 return P,e
rows=[]
for g in groups:
 pos={};err={}
 for k,v in g['corners'].items():pos[k],err[k]=tri(dict(zip(g['views'],v)))
 apex,ae=tri(g['umbrellaApex']);front=(pos['roofR']-pos['roofL']);width=float(np.linalg.norm(front[[0,2]]));center=(pos['roofR']+pos['roofL'])/2
 h=float(center[1]-(pos['baseR'][1]+pos['baseL'][1])/2);i=g['views'].index(g['textureSource'])
 img=np.asarray(Image.open(p/(g['textureSource']+'-train.jpg')).convert('RGB'));src=g['corners']
 for name,keys,size in [('menu',['roofL','roofR','counterR','counterL'],(512,436)),('base',['counterL','counterR','baseR','baseL'],(512,210))]:
  uv=np.asarray([src[k][i] for k in keys],dtype='f4');w,h0=size;dst=np.asarray([[0,0],[w-1,0],[w-1,h0-1],[0,h0-1]],dtype='f4');T=cv2.getPerspectiveTransform(uv,dst);I=cv2.warpPerspective(img,T,size,flags=cv2.INTER_CUBIC);Image.fromarray(I).save(p/f"{g['label']}-{name}-native.png")
 rows.append(dict(label=g['label'],corners={k:v.tolist() for k,v in pos.items()},reprojectionErrors=err,blueFrontWidthM=width,blueVisibleHeightM=h,umbrellaApex=apex.tolist(),umbrellaReprojectionErrors=ae,photoFrontTextures=['menu','base']))
rep={'clusters':rows,'limits':'Two temporary vendor clusters observed in fixed survey. Measured blue kiosk face and red umbrella apex; unseen sides and red body are approximate repeat geometry. Actual static holdouts required; survey-specific, not current occupancy.'};(p/'measurement-private.json').write_text(json.dumps(rep,indent=2))
pub={'clusters':[{k:v for k,v in q.items() if k not in ['corners','umbrellaApex']} for q in rows],'limits':rep['limits']};(p/'measurement-public.json').write_text(json.dumps(pub,indent=2));print(pub)
