"""Two source-confirmed decorative streetlight heads with actual supported
off-carriageway bases and inferred scenic poles/arms. Physical scene only:
no claim exact fixture design, real wattage, or engineering certification."""
import bpy,numpy as np,json,sys,math
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'northern-road-lamp-base-candidates-private.json').read_text());mode=sys.argv[-1];assert mode in ('day','dusk','night')
s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
def W(v):return Vector((v[0],-v[2],v[1]))
def mat(name,c,metallic,rough):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Metallic'].default_value=metallic;b.inputs['Roughness'].default_value=rough;return m
metal=mat('2004 measured streetlight dark decorative coat',(.029,.032,.034),.52,.42)
glass=bpy.data.materials.new('2004 measured streetlight amber-white diffuser');glass.use_nodes=True;bs=glass.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.76,.66,.45,1);bs.inputs['Roughness'].default_value=.38
bs.inputs['Emission Color'].default_value=(1,.68,.35,1);bs.inputs['Emission Strength'].default_value=0 if mode=='day'else(4.0 if mode=='dusk'else 9.0)
created=[]
def cone(a,b,r0,r1,material,name,vertices=16):
 v=b-a;assert v.length>.01;bpy.ops.mesh.primitive_cone_add(vertices=vertices,radius1=r0,radius2=r1,depth=v.length,location=(a+b)*.5);o=bpy.context.object;o.name=name;o.rotation_euler=v.to_track_quat('Z','Y').to_euler();o.data.materials.append(material);created.append(o);return o
def ellipsoid(p,scale,material,name):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=20,ring_count=12,location=p);o=bpy.context.object;o.name=name;o.scale=scale;o.data.materials.append(material)
 for q in o.data.polygons:q.use_smooth=True
 created.append(o);return o
rep=[]
for k,name in [('head11','A'),('head28','B')]:
 q=next(x for x in D[k]['baseCandidates'] if not x['onCarriageway'])
 base=W(q['baseLocal']);head=W(q['headLocal']);span=Vector((head.x-base.x,head.y-base.y,0));L=span.length;assert L<3.8 and 8.5<head.z-base.z<12;direction=span.normalized();prefix='2004 source-confirmed streetlight '+name
 # Recheck modest base footprint and original physical ground in selected mode.
 support=[]
 for dx,dy in ((0,0),(.10,0),(-.10,0),(0,.10),(0,-.10)):
  loc=base+Vector((dx,dy,.4))
  for _ in range(20):
   hit,l,n,i,o,m=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=5)
   if not hit:break
   if n.z>.65 and abs(l.z-base.z)<.16 and any(t in o.name.lower()for t in ('terrain','paving','ground','plaza','footway','walk','land')):
    j=o.data.polygons[i].material_index if 0<=i<len(o.data.polygons)else -1;mat0=o.data.materials[j]if 0<=j<len(o.data.materials)else None
    if mat0 and 'carriageway' not in mat0.name.lower() and 'road marking' not in mat0.name.lower():support.append(float(l.z));break
   loc=l+Vector((0,0,-.025))
 assert len(support)==5,(k,support)
 # A tall tapered dark pole; decorative curved arm reaches the measured
 # actual glowing head. Base and arm dimensions inferred, not source exact.
 p0=base;p1=base+Vector((0,0,.40));p2=Vector((base.x,base.y,head.z-1.15));p3=Vector((base.x,base.y,head.z-.38))
 cone(p0,p1,.145,.11,metal,prefix+' grounded plinth')
 cone(p1,p2,.078,.042,metal,prefix+' tapered pole')
 cone(p2,p3,.042,.035,metal,prefix+' upper pole')
 # Curved arm varies vertical height smoothly toward measured head.
 pts=[p3 + direction*(L*f)+Vector((0,0,.44*math.sin(math.pi*f*.83)+.10*f))for f in np.linspace(0,1,9)]
 pts[-1]=head+Vector((0,0,.065))
 for j,(a,b)in enumerate(zip(pts[:-1],pts[1:])):cone(a,b,.034-.012*j/8,.034-.012*(j+1)/8,metal,prefix+f' decorative arm {j+1}',12)
 housing=ellipsoid(head+Vector((0,0,.055)),(.27,.125,.095),metal,prefix+' oval lamp housing');housing.rotation_euler.z=math.atan2(direction.y,direction.x)
 diffuser=ellipsoid(head-Vector((0,0,.018)),(.215,.092,.028),glass,prefix+' measured head diffuser');diffuser.rotation_euler.z=housing.rotation_euler.z
 light=None
 if mode=='night':
  # Model parameter, not actual wattage. Local physically downward pool only.
  ld=bpy.data.lights.new(prefix+' local area illumination','AREA');ld.shape='ELLIPSE';ld.size=.43;ld.size_y=.19;ld.energy=1450.;ld.color=(1,.76,.50);light=bpy.data.objects.new(prefix+' local area illumination',ld);s.collection.objects.link(light);light.location=head-Vector((0,0,.075));light.rotation_euler=(Vector((0,0,-1))+.12*direction).to_track_quat('-Z','Y').to_euler()
 rep.append({'fixture':name,'sourceConfirmedHead':k,'actualSupportProbes':5,'heightM':q['heightM'],'inferredArmHorizontalSpanM':L,'inferredBaseOffCarriageway':True,'routeClearanceM':q['routeClearanceM'],'modeledLocalEnergy':float(light.data.energy)if light else 0.})
out={'mode':mode,'fixtureCount':len(rep),'geometryParts':len(created),'fixtures':rep,'limits':'Measured dusk luminous heads; bases/arms and shade cross section inferred. Actual off-carriageway support. Modeled night light values are not real lamp wattages; no global exposure/sky edit.'}
(R/f'northern-confirmed-road-lamps-{mode}-public.json').write_text(json.dumps(out,indent=2));print(out,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-confirmed-road-lamps-2004-trial.blend'),compress=False)
