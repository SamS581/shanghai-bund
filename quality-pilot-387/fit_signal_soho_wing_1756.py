"""Fit only visible roof edge of mapped adjacent Bund SOHO wing to source training marks."""
from pathlib import Path
import json,numpy as np,xml.etree.ElementTree as E
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-bund-soho-context-candidate';O=J/'signal-soho-wing-1756';r=E.parse(O/'osm-way-1287050298.xml').getroot();nodes={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in r.findall('node')};way=r.find("way[@id='1287050298']");P=(np.array([nodes[x.get('ref')]for x in way.findall('nd')])[:-1]-[121.48613468143118,31.239699856274573])*[95183.2,-111324.7]
d=json.load(open(A/'aggregate-audit.json'));C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];fw=np.array(d['conditional_fit']['camera_px']['forward_xyz']);ri=np.cross(fw,[0,1,0]);ri/=np.linalg.norm(ri);up=np.cross(ri,fw)
marks={62:(200,214),64:(200,210),68:(200,205),63:(200,211),65:(200,209),67:(200,207),70:(205,204)};train=[62,64,68];reserve=[63,65,67,70]
def project(P,H,i):
 q=np.column_stack([P[:,0],np.full(len(P),H),P[:,1]])-C[i];dep=q@fw;return np.column_stack([500+580*(q@ri)/dep-380,325-580*(q@up)/dep])
def f(h,i):
 v=project(P,h-3.43,i);x=marks[i][0];a=v[[3,0]];return float(np.interp(x,np.sort(a[:,0]),a[:,1][np.argsort(a[:,0])]))
h=least_squares(lambda x:[f(x[0],i)-marks[i][1] for i in train],[75],bounds=(55,90)).x[0]
out={'limits':'Only visible camera-facing horizontal roof-edge height (vertices 3 and 0) assuming mapped footprint and grade. No lateral fit/verified floor count. Training marks from calibrated source 62/64/68; separate local reserves 63/65/67/70, not newly global holdouts. Use mapped adjacent wing only if unique exact proxy isolation. External architect drawings visual references, not textures.','OSM_way':'1287050298','OSM_license':'ODbL','OSM_source':'https://api.openstreetmap.org/api/0.6/way/1287050298/full','osm_version':way.get('version'),'conditional_fit':{'original_polygon_xz':P.tolist(),'fitted_polygon_xz':P.tolist(),'baseY':-3.43,'heightM':float(h),'roofY':float(h-3.43),'trainRows':train,'reserveRows':reserve},'rows':[{'i':i,'role':'train'if i in train else'local reserve','markLocalXY':list(marks[i]),'predictedY':f(h,i),'errorPx':abs(f(h,i)-marks[i][1])}for i in marks]}
(O/'wing-height-fit-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
