"""Predeclared static rail/pier regions on four actual whole-photo
holdouts, plus a translated normal walking eye at the measured B pier."""
from pathlib import Path
import json,cv2,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
S=256;out=Path('extended-rail-qa-353');out.mkdir(exist_ok=True);cases=[]
regions={
'A':[[(85,437),(318,421),(318,475),(103,500)],[(391,418),(489,413),(489,474),(399,480)],[(493,389),(642,383),(642,494),(500,494)],[(646,406),(735,402),(727,468),(650,464)],[(793,371),(913,339),(925,350),(915,389),(801,420)]],
'B':[[(219,397),(510,380),(505,430),(232,450)],[(565,375),(655,369),(655,429),(575,435)],[(659,351),(790,346),(790,447),(655,447)],[(790,366),(850,362),(845,419),(790,421)]],
'C':[[(0,664),(112,640),(114,700),(0,725)],[(114,595),(390,544),(413,713),(151,760)],[(404,587),(694,520),(684,577),(417,644)],[(765,514),(835,501),(826,549),(765,565)],[(977,476),(1135,443),(1122,487),(977,517)]],
'F':[[(0,575),(391,484),(393,543),(0,655)],[(393,450),(574,421),(575,536),(423,584)],[(573,447),(654,426),(654,478),(574,505)],[(747,365),(864,325),(998,310),(998,365),(860,386),(749,426)]]}
views=[('A','near-rail-held-344',3),('B','near-rail-held-344',4),('C','near-rail-held-344',6),('F','near-rail-held-340',4)]
def entry(name,C,R,fov,mode='dusk'):
 q=Rotation.from_matrix(R).as_quat();return {'label':name,'mode':mode,'fov':fov,'view':{'name':name,'cameraWorldM':list(map(float,C)),'quatWXYZ':q[[3,0,1,2]].tolist()}}
for tag,folder,i in views:
 root=Path(folder);q=json.load(open(root/'views.json'))[i];W,H=q['size'];f=q['intrinsics'][0];name='extended-held-'+tag;r=entry(name,q['cameraWorldM'],np.array(q['rotationWorldToCamera']),float(np.degrees(2*np.arctan(H/(2*f)))));cases.append(r);off=(W-H)//2
 im=Image.open(root/f'rail-{i}.jpg').crop((off,0,off+H,H)).resize((S,S),Image.Resampling.LANCZOS);im.save(out/(name+'-ref.png'))
 mask=np.zeros((H,W),'u1')
 for poly in regions[tag]:cv2.fillPoly(mask,[np.array(poly,'i4')],255)
 Image.fromarray(cv2.resize(mask[:,off:off+H],(S,S),interpolation=cv2.INTER_NEAREST)).save(out/(name+'-mask.png'));print(name,int((mask[:,off:off+H]>0).sum()))
# Normal translated walk at B: 1.7m eye above existing terrain.
from learn_native_rail_evidence_339 import ground,route
anc=np.array(sorted([p['pose']['cameraLocalM'] for p in route['views']],key=lambda p:p[2]));z=69.5;x=float(np.interp(z,anc[:,2],anc[:,0]))+.4;C=np.array([x,float(ground(x,z))+1.7,z]);fw=np.array([1.,-.14,.13]);fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,fw);R=np.stack([right,-up,fw]);cases.append(entry('extended-walk-B',C,R,75.))
(out/'cases.json').write_text(json.dumps(cases,indent=2))
