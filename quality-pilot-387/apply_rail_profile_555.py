"""Rebuild repeated rail profile from two triangulated training-only posts.
The cap position stays unchanged, the posts lean toward the walkway,
not toward the river. Curb/wires follow the physical profile. Full-route
repeat is a hypothesis; no holdout colors enter this scene.
"""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
from scipy.ndimage import gaussian_filter1d
p=Path.cwd()/'quality-pilot-387';M=json.load(open(p/'rail-profile-554/measurement-private.json'))
def world(o):return np.array([list(o.matrix_world@v.co) for v in o.data.vertices])
def write(o,v,sel=None):
 if o.data.users>1:o.data=o.data.copy()
 inv=o.matrix_world.inverted()
 if sel is None:sel=np.ones(len(v),bool)
 for i in np.flatnonzero(sel):o.data.vertices[int(i)].co=inv@Vector(v[i])
 o.data.update()
cap=bpy.data.objects['solid continuous rail cap'];C=world(cap);z=-C[:,1];grid=np.arange(z.min(),z.max()+.1,.1)
# Robust central cap samples rather than uppermost corner.
cx=np.array([np.mean(C[np.argmin(abs(z-t)):np.argmin(abs(z-t))+1,0]) for t in grid])
cy=np.array([np.mean(C[np.argmin(abs(z-t)):np.argmin(abs(z-t))+1,2]) for t in grid])
# cap cross-section varies, use neighboring vertices and interpolate missing cells
for i,t in enumerate(grid):
 sel=abs(z-t)<.18
 if sel.any():cx[i]=np.median(C[sel,0]);cy[i]=np.median(C[sel,2])
cx=gaussian_filter1d(cx,1.5);cy=gaussian_filter1d(cy,1.0);slope=np.clip(np.gradient(cx,grid),-.75,.75)
# Preserve top cap geometry. Repeated profile slope from actual 2-post fit.
lean=float(-M['medianTopMinusBottomXM']);width=float(M['medianEstimatedWidthM'])
lamps=-np.array([q['lightPosition'][1] for q in json.load(open(p/'lamp-emitter-audit-542-private.json'))['rows']])
def normal(zz):
 a=np.interp(zz,grid,slope);nn=np.sqrt(1+a*a);return 1/nn,a/nn # Blender x,y, with z=-y
def transition(zz):
 # At lamp piers preserve existing interpenetration/abutment and taper curb.
 d=np.min(abs(np.asarray(zz)[:,None]-lamps[None,:]),axis=1);s=np.clip((d-.50)/.60,0,1);return s*s*(3-2*s)
# Input original profile: posts lean outward at top, wires unexpectedly vertical.
posts=[];wires=[];curbs=[];paving=[];seawalls=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 n=o.name
 if n.startswith('leaning steel post'):posts.append(o)
 elif n.startswith('steel tension wire'):wires.append(o)
 elif n.startswith('continuous photo-guided stone river rail curb'):curbs.append(o)
 elif n.startswith('photographic paving band'):paving.append(o)
 elif n.startswith('continuous physical seawall'):seawalls.append(o)
postReport=[]
for o in posts:
 v=world(o);lo=v[v[:,2]<v[:,2].min()+.045];hi=v[v[:,2]>v[:,2].max()-.045];b=lo.mean(0);t=hi.mean(0);h=t[2]-b[2]
 if h<.2:continue
 f=np.clip((v[:,2]-b[2])/h,0,1);oldLine=b+(t-b)*f[:,None];off=v-oldLine
 zz=np.array([-t[1]]);nx,ny=normal(zz);w=float(transition(zz)[0]);target=t.copy();target[:2]+=lean*np.array([nx[0],ny[0]]);target[:2]=b[:2]*(1-w)+target[:2]*w;target[2]=b[2]+.10*w
 # width along tangent: tangent (nx relation) = (-ny,nx)
 tang=np.array([-ny[0],nx[0]]);nrm=np.array([nx[0],ny[0]])
 off[:,:2]=(off[:,:2]@nrm)[:,None]*nrm+(off[:,:2]@tang)[:,None]*tang*(1+w*(width/.052-1))
 v=target+(t-target)*f[:,None]+off
 write(o,v);postReport.append([float(t[0]-target[0]),float(t[2]-target[2])])
for o in wires:
 v=world(o);zz=-v[:,1];nx,ny=normal(zz);w=transition(zz);capY=np.interp(zz,grid,cy);f=np.clip((capY-v[:,2])/.79,0,1);shift=lean*f*w
 v[:,0]+=shift*nx;v[:,1]+=shift*ny;v[:,2]+=.10*f*w;write(o,v)
for o in curbs:
 v=world(o);zz=-v[:,1];nx,ny=normal(zz);w=transition(zz);shift=.45*w;v[:,0]+=shift*nx;v[:,1]+=shift*ny
 # raise top only, leaving ground/seawall contact unchanged
 frac=np.clip((v[:,2]-(np.interp(zz,grid,cy)-1.12))/.32,0,1);v[:,2]+=.10*w*frac;write(o,v)
for o in paving:
 v=world(o);zz=-v[:,1];nx,ny=normal(zz);w=transition(zz);rr=np.interp(zz,grid,cx);f=np.clip((v[:,0]-(rr-2.0))/1.9,0,1);shift=.45*w*f*f*(3-2*f);sel=shift>.002;v[:,0]+=shift*nx;v[:,1]+=shift*ny;write(o,v,sel)
for o in seawalls:
 v=world(o);zz=-v[:,1];nx,ny=normal(zz);w=transition(zz);shift=.45*w*np.clip((v[:,2]+6.5)/4.6,0,1);v[:,0]+=shift*nx;v[:,1]+=shift*ny;write(o,v,shift>.002)
# Observed cap narrow reflective upper strip and tension wires. Mode-independent
# physically reflective materials, not baked illuminated RGB.
def mat(name,color,metal,rough):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Metallic'].default_value=metal;b.inputs['Roughness'].default_value=rough;return m
steel=mat('555 brushed steel rail top',(.29,.31,.32),.87,.30);wire=mat('555 galvanized tension cable',(.24,.25,.26),.83,.28)
cap.data.materials.append(steel)
for poly in cap.data.polygons:
 if poly.normal.z>.59:poly.material_index=len(cap.data.materials)-1
for o in wires:o.data.materials[0]=wire
report={'posts':len(posts),'wires':len(wires),'curbs':len(curbs),'paving':len(paving),'seawalls':len(seawalls),'inferredLeanM':lean,'inferredWidthM':width,'raisedCurbTopM':.10,'movedCurbMaxM':.45,'metalTopFaces':sum(poly.material_index==len(cap.data.materials)-1 for poly in cap.data.polygons),'capPositionChanged':False,'limits':'Repeated profile from two measured posts; material reflectance physically plausible but not measured. Local taper at piers; candidate not selected without actual comparison.'}
(p/'rail-profile-555-scene-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-555-rail-profile-candidate.blend'))
