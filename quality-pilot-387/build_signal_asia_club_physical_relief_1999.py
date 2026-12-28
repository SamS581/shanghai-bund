"""Source-constrained shallow upper-facade relief on a previously flat
textured wall. Two columns, horizontal stone bands, three arched trim rings.
Actual source aperture locations are corrected within the retained wall
plane; relief depth/trim profile inferred from visible forms, not surveyed.
Use existing sharp archival atlas as material, not blurry new photo."""
from pathlib import Path
import bpy,bmesh,numpy as np,json,math,sys
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];q=np.load(R/'asia-club-wall0-relief-compact-warp-private.npz');O=q['origin'];du=q['du'];dv=q['dv'];normal=q['normal'];flow=q['flow'];W=np.linalg.norm(du);H=np.linalg.norm(dv);a=json.loads((R/'asia-club-wall0-atlas-landmark-marks-private.json').read_text());marks=a['marks'];pw,ph=a['previewSize']
planes=json.loads((R/'asia-club-wall-planes-private.json').read_text());matname='1651 178410323 wall2 observed dusk atlas';plane=next(x for x in planes if x['material']==matname);outward=np.array(plane['outwardToCamera']);outward/=np.linalg.norm(outward)
if outward@normal<0:normal=-normal
# New physical geometry is fully determined by the same compact texture warp.
def mapped(xy):
 uv=np.array([xy[0]/pw,1-xy[1]/ph]);g=uv*256;x,y=np.clip(np.floor(g).astype(int),0,255);f=g[0]-x;t=g[1]-y;d=(flow[y,x]*(1-f)+flow[y,x+1]*f)*(1-t)+(flow[y+1,x]*(1-f)+flow[y+1,x+1]*f)*t;return (uv+d)*[W,H]
P={k:mapped(xy)for k,xy in marks.items()}
V=[];F=[];uvlist=[];parts=[]
def vertex(x,y,z):
 u=x/W;v=y/H;V.append(O+du*u+dv*v+normal*z);uvlist.append((u,v));return len(V)-1
def prism(x0,x1,y0,y1,z0,z1,name):
 if x1<=x0 or y1<=y0:return
 k=len(V)
 for zz in (z0,z1):
  for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1)):vertex(x,y,zz)
 F.extend([tuple(k+i for i in q)for q in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]]);parts.append(name)
def arch(cx,cy,radius,band,name):
 # Exterior shallow ring spans only actual observed arched upper contour.
 # cy = apex of actual dark opening, arc center = cy - radius.
 y0=cy-radius;k=len(V);steps=24;d0=.022;d1=.18
 for z in (d0,d1):
  for rad in (radius,radius+band):
   for a in np.linspace(0,np.pi,steps+1):
    vertex(cx+rad*np.cos(a),y0+rad*np.sin(a),z)
 s=steps+1;inner0=k;outer0=k+s;inner1=k+2*s;outer1=k+3*s
 for i in range(steps):
  F.extend([(inner1+i,outer1+i,outer1+i+1,inner1+i+1),(inner0+i+1,outer0+i+1,outer0+i,inner0+i),(outer0+i,outer0+i+1,outer1+i+1,outer1+i),(inner0+i+1,inner0+i,inner1+i,inner1+i+1)])
 F.extend([(inner0,outer0,outer1,inner1),(outer0+steps,inner0+steps,inner1+steps,outer1+steps)]);parts.append(name)
# Two central square-section column shafts and restrained capitals/bases.
for label,L,Rmark in [('left','centerLeftPillarTop','centerLeftPillarBottom'),('right','centerRightPillarTop','centerRightPillarBottom')]:
 top=P[L];bottom=P[Rmark];x=(top[0]+bottom[0])/2;lo=bottom[1];hi=top[1];width=.82
 prism(x-width/2,x+width/2,lo+.20,hi-.20,.02,.27,label+' shaft')
 prism(x-.49,x+.49,lo,lo+.24,.02,.34,label+' lower plinth')
 prism(x-.52,x+.52,hi-.27,hi,.02,.35,label+' upper capital')
# Horizontal top/bottom course across colonnade. Existing image retains
# actual arches/windows; no opaque new window faces are introduced.
L=P['leftColonnadeTop'];RR=P['rightColonnadeTop'];lo=min(L[0],RR[0]);hi=max(L[0],RR[0]);z=(L[1]+RR[1])/2
prism(lo-.13,hi+.13,z-.10,z+.22,.02,.24,'upper horizontal course')
L=P['leftColonnadeBottom'];RR=P['rightColonnadeBottom'];lo=min(L[0],RR[0]);hi=max(L[0],RR[0]);z=(L[1]+RR[1])/2
prism(lo-.13,hi+.13,z-.20,z+.12,.02,.22,'lower horizontal course')
for name in ('leftArchApex','middleArchApex','rightArchApex'):
 c=P[name];arch(c[0],c[1],1.32,.16,name+' raised stone arch rim')
mesh=bpy.data.meshes.new('1999 measured colonnade shallow dimensional stone relief');mesh.from_pydata([tuple(p)for p in V],[],F);mesh.update()
o=bpy.data.objects.new('1999 source-aligned central facade physical relief',mesh);bpy.context.scene.collection.objects.link(o)
mat=bpy.data.materials[matname];mesh.materials.append(mat)
# Assign texture coordinates AFTER recalc so vertex loop order follows mesh.
bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free();mesh.update()
uv=mesh.uv_layers.new(name='Projected historic stone atlas')
for loop in mesh.loops:
 co=np.array(mesh.vertices[loop.vertex_index].co);rel=co-O;u=rel@du/(du@du);v=rel@dv/(dv@dv);uv.data[loop.index].uv=(u,v)
bpy.context.view_layer.update()
rep={'limits':'Actual source landmark in-plane placement and existing sharp mode texture; shallow inferred depths 0.18–0.35m, columns width.82m, arch rim.16m. No wall plane shift or exact unseen structure claim.','physicalComponents':parts,'vertices':len(mesh.vertices),'faces':len(mesh.polygons),'maxReliefDepthM':.35,'mode':mode}
(R/f'asia-club-wall0-physical-relief-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-asia-club-physical-relief-1999-trial.blend'))
