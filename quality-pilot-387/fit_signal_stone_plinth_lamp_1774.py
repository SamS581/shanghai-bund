"""Triangulate nonfunctional visual lamp mast geometry from native photographs."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-south-stone-parapet-1767';C=J/'signal-south-parapet-views-1769';d=json.load(open(C/'parapet-camera-public.json'));cams={q['row']:q for q in d['views']}
train=[71,73,74,75];res=[72]
obs={'base':{71:[360,563],73:[460,601],74:[564,623],75:[900,659],72:[390,586]},'light_center':{71:[360,462],73:[459,465],74:[563,467],75:[891,468],72:[390,463]},'top':{71:[360,438],73:[459,430],74:[563,429],75:[888,421],72:[390,434]}}
def project(i,P):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=P-c;z=v@f;return np.array([549.5+640*v@r/z,424.5-640*v@u/z])
# Common vertical world axis and three distinct elevations, reasonable given the photographed fixed rectangular mast.
def p(x,k):return np.array([x[0],x[2+k],x[1]])
ks=list(obs)
sol=least_squares(lambda x:np.concatenate([project(i,p(x,k))-obs[name][i]for k,name in enumerate(ks)for i in train]),[222.5,573.,-.4,1.6,2.3],loss='soft_l1',f_scale=2).x
out={'limits':'Approximate common vertical mast axis, top, luminous rectangular diffuser and base from 4 training views, one untouched local reserve. Visual dimensions approximate; no engineering or electrical design.','axisXZ':sol[:2].tolist(),'features':{}}
for k,name in enumerate(ks):
 P=p(sol,k);out['features'][name]={'worldXYZ':P.tolist(),'trainResidualPx':[float(np.linalg.norm(project(i,P)-obs[name][i]))for i in train],'reserveResidualPx':[float(np.linalg.norm(project(i,P)-obs[name][i]))for i in res],'marks':obs[name]}
 print(name,np.round(P,3),out['features'][name]['reserveResidualPx'])
out['heightM']=float(sol[4]-sol[2]);(O/'parapet-lamp-fit-public.json').write_text(json.dumps(out,indent=2));print('height',out['heightM'])
