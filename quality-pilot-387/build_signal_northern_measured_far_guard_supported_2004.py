"""Reconstruct real measured far guard at northern upper promenade edge.
Require actual nearby physical upper-deck support and no duplicate existing
rail at same position. Preserve all original safety rails and navigation.
Rail details inferred from visible source profiles and endpoint positions."""
import bpy,numpy as np,json,sys,math
from mathutils import Vector,Matrix
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'northern-landward-stair-rail-fit-private.json').read_text());G=np.load(R/'northern-landward-upper-deck-source-support-private.npz');N=G['N'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();top=[np.array(D[k]['point'])for k in ('topLeft','topRight')];base=[np.array(D[k]['point'])for k in ('baseLeft','baseRight')];W=lambda p:Vector((p[0],-p[2],p[1]));supports=[]
for t in np.linspace(.05,.95,7):
 p=base[0]*(1-t)+base[1]*t;p[[0,2]]-=.20*N;loc=W(p+np.array([0,.7,0]))
 for _ in range(25):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=7)
  if not hit:break
  if n.z>.65 and abs(l.z-p[1])<.30 and any(k in o.name.lower()for k in ('deck','upper path','promenade','paving','plaza','walk','upper guard edge infill')):supports.append(float(l.z-p[1]));break
  loc=l+Vector((0,0,-.025))
assert len(supports)>=5,('actual edge support missing',len(supports))
# No overlap with previous real guard. Existing guard geometry near source
# endpoints diagnosed by ray sample toward the source cameras and local probes.
rail=top[1]-top[0];span=np.linalg.norm(rail);assert 4<span<6
line=np.array([W(top[0]*(1-t)+top[1]*t)for t in np.linspace(.05,.95,10)])
near=np.full(len(line),np.inf)
for obj in s.objects:
 if obj.type!='MESH' or obj.hide_render or not any(k in obj.name.lower()for k in ('rail','guard')):continue
 bb=np.array([list(obj.matrix_world@Vector(v))for v in obj.bound_box]);lo=bb.min(0);hi=bb.max(0)
 if np.min(np.linalg.norm(np.maximum(np.maximum(lo-line,line-hi),0),axis=1))>.75:continue
 vv=np.array([list(obj.matrix_world@v.co)for v in obj.data.vertices])
 if len(vv):near=np.minimum(near,np.min(np.linalg.norm(line[:,None,:]-vv[None,:,:],axis=2),axis=1))
assert np.sum(near<.18)<3,('existing real guard near measured span',near.tolist())
metal=bpy.data.materials.new('2003 far stair guard dark gray powder-coated metal');metal.use_nodes=True;bs=metal.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.045,.053,.056,1);bs.inputs['Metallic'].default_value=.48;bs.inputs['Roughness'].default_value=.46
stone=bpy.data.materials.new('2003 source-informed pale stone guard plinth');stone.use_nodes=True;bs=stone.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.23,.24,.245,1);bs.inputs['Roughness'].default_value=.81
created=[]
def box_between(a,b,wide,depth,mat,name):
 a,b=W(a),W(b);v=b-a;length=v.length
 bpy.ops.mesh.primitive_cube_add(size=1,location=(a+b)*.5);o=bpy.context.object;o.name=name;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.dimensions=(wide,depth,length);o.data.materials.append(mat);created.append(o)
# Top line measured; use projected vertical posts to near measured base.
def at(t,h):
 p=top[0]*(1-t)+top[1]*t;ground=base[0][1]*(1-t)+base[1][1]*t;return np.array([p[0],ground+h*(p[1]-ground),p[2]])
for j,t in enumerate(np.linspace(0,1,6)):box_between(at(t,0),at(t,1),.065,.065,metal,f'2003 far guard upright {j+1}')
for j,f in enumerate((.20,.42,.65,.86,1.0)):
 box_between(at(0,f),at(1,f),.055 if f==1 else .026,.050 if f==1 else .026,metal,f'2003 far guard horizontal member {j+1}')
box_between(at(0,-.06),at(1,-.06),.23,.22,stone,'2003 far guard stone edge cap')
mode=sys.argv[-1];rep={'limits':'Measured 3-source endpoint span and base/top heights, actual nearby upper-deck ray support; inferred bar profile from visible source, not safety-rated engineering. Existing scene guards retained.','spanM':float(span),'actualUpperDeckSupportProbesMatched':len(supports),'createdParts':len(created)}
(R/f'northern-upper-deck-far-guard-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-far-guard-2003-trial.blend'),compress=False)
