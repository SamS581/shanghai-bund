"""Matched independent whole-photo views and walking-position QA for the
localized reconstructed rail. Static masks exclude visible visitors,
and are fixed before any candidate render is made."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
root=Path('near-rail-held-336');out=Path('rail-browser-qa-338');out.mkdir(exist_ok=True)
V=json.load(open(root/'views.json'));r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));S=320;rows=[]
polys={
0:[[(205,410),(330,367),(470,343),(470,397),(335,417),(214,461)],[(533,345),(660,349),(740,364),(806,351),(805,405),(744,426),(660,410),(533,397)],[(930,338),(1010,325),(1034,365),(935,390)]],
1:[[(260,534),(315,490),(430,442),(445,486),(310,544),(260,571)],[(520,398),(630,378),(723,371),(721,431),(630,440),(522,470)],[(802,375),(864,384),(963,400),(1035,380),(1023,425),(966,443),(891,434),(800,428)]]
}
def entry(name,C,R,fov,mode='dusk'):
 q=Rotation.from_matrix(R).as_quat();return {'label':name,'mode':mode,'fov':fov,'view':{'name':name,'cameraWorldM':list(map(float,C)),'quatWXYZ':q[[3,0,1,2]].tolist()}}
for i,v in enumerate(V):
 name=f'rail-held-{i}';f=v['intrinsics'][0];W,H=v['size'];row=entry(name,v['cameraWorldM'],np.array(v['rotationWorldToCamera']),float(np.degrees(2*np.arctan(H/(2*f)))));rows.append(row)
 offset=(W-H)//2;im=Image.open(root/f'rail-{i}.jpg').crop((offset,0,offset+H,H)).resize((S,S),Image.Resampling.LANCZOS);im.save(out/(name+'-ref.png'))
 mask=np.zeros((H,W),'u1')
 for p in polys[i]:cv2.fillPoly(mask,[np.array(p,'i4')],255)
 Image.fromarray(cv2.resize(mask[:,offset:offset+H],(S,S),interpolation=cv2.INTER_NEAREST)).save(out/(name+'-mask.png'))
 (out/(name+'.json')).write_text(json.dumps([row]))
# Walking eye is normal 1.70m, not tall mapping camera. Translate along the
# walking corridor at one local location, looking toward the reconstructed pier.
anc=np.array(sorted([q['pose']['cameraLocalM'] for q in r['views']],key=lambda p:p[2]));z=204.0;x=float(np.interp(z,anc[:,2],anc[:,0]))+.35;a,b,c=r['ground']['planeBands'][-1]['planeYXZ']
C=np.array([x,a*x+b*z+c+1.7,z]);fw=np.array([1.,-.14,.20]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);row=entry('rail-walk',C,R,75.);rows.append(row);(out/'rail-walk.json').write_text(json.dumps([row]))
(out/'cases.json').write_text(json.dumps(rows,indent=2));print('cases',len(rows),'mask pixels',[int((np.array(Image.open(out/f'rail-held-{i}-mask.png'))>0).sum()) for i in range(2)])
