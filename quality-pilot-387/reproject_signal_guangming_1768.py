"""Actual native source views of the mapped Guangming Financial Building, Jinling East Road 2."""
from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as E
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-south-guangming-1768';O.mkdir(exist_ok=True)
r=E.parse('/tmp/south1767-map.xml').getroot();nodes={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};way=r.find("way[@id='1156865543']");v=(np.array([nodes[x.get('ref')]for x in way.findall('nd')])[:-1]-[121.48613468143118,31.239699856274573])*[95183.2,-111324.7];P=None
h=v[ConvexHull(v).vertices];out=[]
for p,b in zip(h,np.roll(h,-1,axis=0)):
 u=(b-p)/np.linalg.norm(b-p);n=np.array([-u[1],u[0]]);T=np.stack([u,n],1);x=v@T;lo=x.min(0);hi=x.max(0);corners=np.array([lo,[lo[0],hi[1]],hi,[hi[0],lo[1]]])@T.T;out.append((np.prod(hi-lo),None,corners))
best=min(out,key=lambda x:x[0])
d={'limits':'OSM mapped outline and minimum-area rectangle candidate for exact proxy audit. Guangming Financial Building, reported 32 floors above ground by property sources. Actual source triangulation required. No geometry removed.','OSM_way':'1156865543','OSM_license':'ODbL','version':way.get('version'),'actual_polygon_xz':v.tolist(),'prior_rectangle_xz':best[2].tolist(),'prior_rectangle_max_corner_errorM':best[1],'actual_tags':{t.get('k'):t.get('v')for t in way.findall('tag') if t.get('k') in ['name','building','building:levels','addr:housenumber','addr:street']},'references':['https://www.guangmingjinrongdasha.cn/','https://www.blissoffice.com.cn/index/Lists/show_ctbg/catid/1/id/1163.html'],'views':[]}
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));W,H,F=1100,1000,650.;target=np.array([float(v.mean(0)[0]),65.,float(v.mean(0)[1])]);uu,vv=np.meshgrid((np.arange(W)-(W-1)/2)/F,-(np.arange(H)-(H-1)/2)/F)
for i in [59,62,63,67,69,70,73,77,81]:
 f=target-C[i];f/=np.linalg.norm(f);ri=np.cross(f,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,f);ray=f+uu[...,None]*ri+vv[...,None]*up;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'source{i}-guangming-private.jpg',quality=94)
 d['views'].append({'row':i,'C':C[i].tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'role':'train'if i in [59,63,67,73,77,81]else'local reserve'})
(O/'guangming-context-public.json').write_text(json.dumps(d,indent=2));print('exact rectangle error',best[1], 'native views',len(d['views']))
