"""Actual native source views of the mapped Huarong Building (New Bund 15)."""
from pathlib import Path
import numpy as np,json,xml.etree.ElementTree as E
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-south-huarong-1757';O.mkdir(exist_ok=True)
r=E.parse('/tmp/south1757-map.xml').getroot();nodes={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};way=r.find("way[@id='446933520']");v=(np.array([nodes[x.get('ref')]for x in way.findall('nd')])[:-1]-[121.48613468143118,31.239699856274573])*[95183.2,-111324.7];P=np.array([[211.499,687.013],[242.76,663.357],[270.386,764.829],[301.647,741.173]])
h=v[ConvexHull(v).vertices];out=[]
for p,b in zip(h,np.roll(h,-1,axis=0)):
 u=(b-p)/np.linalg.norm(b-p);n=np.array([-u[1],u[0]]);T=np.stack([u,n],1);x=v@T;lo=x.min(0);hi=x.max(0);corners=np.array([lo,[lo[0],hi[1]],hi,[hi[0],lo[1]]])@T.T;dd=np.linalg.norm(P[:,None]-corners[None],axis=2);err=max(dd.min(0).max(),dd.min(1).max());out.append((np.prod(hi-lo),err,corners))
best=min(out,key=lambda x:x[0]);assert best[1]<.01
d={'limits':'OSM mapped outline and exact reconstructed minimum-area rectangular proxy match. No geometry removed; source identity New Bund 15/Huarong. Map not surveyed as-built.','OSM_way':'446933520','OSM_license':'ODbL','version':way.get('version'),'actual_polygon_xz':v.tolist(),'prior_rectangle_xz':best[2].tolist(),'prior_rectangle_max_corner_errorM':float(best[1]),'actual_tags':{t.get('k'):t.get('v')for t in way.findall('tag') if t.get('k') in ['name','building','building:levels','addr:housenumber','addr:street']},'references':['https://www.hkubs.hku.hk/eventsite/idei-conference-jan-2027/wp-content/uploads/2026/11/Hotel-Booking-Guidance.pdf#page=6','https://finance.sina.cn/sa/2006-02-21/detail-ikkntiak9945818.d.html'],'views':[]}
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cams=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));W,H,F=1100,750,900.;target=np.array([float(v.mean(0)[0]),25.,float(v.mean(0)[1])]);uu,vv=np.meshgrid((np.arange(W)-(W-1)/2)/F,-(np.arange(H)-(H-1)/2)/F)
for i in [62,63,64,65,66,67,68,69,70]:
 f=target-C[i];f/=np.linalg.norm(f);ri=np.cross(f,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,f);ray=f+uu[...,None]*ri+vv[...,None]*up;ray/=np.linalg.norm(ray,axis=-1)[...,None];loc=ray@R[i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cams[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];x=th/(2*np.pi)*ww-.5;y=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(y,x),order=1,mode='wrap')for k in range(3)],-1);Image.fromarray(rgb).save(O/f'source{i}-huarong-private.jpg',quality=94)
 d['views'].append({'row':i,'C':C[i].tolist(),'target':target.tolist(),'W':W,'H':H,'F':F,'role':'train'if i in [63,64,66,67,68]else'local reserve'})
(O/'huarong-context-public.json').write_text(json.dumps(d,indent=2));print('exact rectangle error',best[1], 'native views',len(d['views']))
