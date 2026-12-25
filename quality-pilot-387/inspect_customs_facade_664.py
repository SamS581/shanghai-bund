"""Inspect exact authored near facade mesh boundaries relative to measured
Customs window-strip plane; do not modify scene."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';r=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));C=np.array(r['planeCenterXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)])
out=[]
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith('landmark 178407318 part ') or o.hide_render:continue
 v=np.array([o.matrix_world@q.co for q in o.data.vertices])
 if not len(v):continue
 XZ=v[:,:2].copy();XZ[:,1]*=-1;ee=(XZ-C)@E;nn=(XZ-C)@N;y=v[:,2];use=(abs(nn)<22)&(abs(ee)<5)&(y>=8)&(y<=29)
 if not use.any() and not o.name.endswith((' 0',' 1')):continue
 out.append({'object':o.name,'vertices':len(v),'faces':len(o.data.polygons),'rangeE':[float(ee.min()),float(ee.max())],'rangeN':[float(nn.min()),float(nn.max())],'height':[float(y.min()),float(y.max())],'inBandVertices':int(use.sum()),'materials':[m.name for m in o.data.materials if m]})
(p/'customs-front-661/existing-facade-inspection-664-private.json').write_text(json.dumps(out,indent=2));print(out)
