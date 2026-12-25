"""Sinar Mas Center (White Magnolia Plaza) physical nighttime candidate.

Actual 2026 CC0 river photos confirm distinctive undulating golden roof bands
and large animated LED facade. Model a representative blue show state, not
a reproduction of any specific advertising/text or measured radiance. Existing
OSM-based 442978949 solid footprint and published floor pitch anchor the mesh.
Night candidate is reversible; shared crown geometry remains optional until
independent dusk/day skyline validation. No source billboard projection.
"""
import bpy,math,json,numpy as np,os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'north-night-magnolia-1132';stats=json.load(open(d/'report-1133-public.json'));G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'))[85]
assert G['object']=='solid north context 442978949';o=bpy.data.objects[G['object']];assert o.type=='MESH' and len(o.data.vertices)==len(G['V'])
old_data=o.data;o.data=old_data.copy();me=o.data;old_coords=np.asarray([v.co[:] for v in me.vertices],dtype='f4');world=np.array([(o.matrix_world@v.co)[:] for v in me.vertices],dtype='f8');assert world[:,2].max()>310
top=float(world[:,2].max());bottom=float(world[:,2].min());pitch=float(stats['nominalFloorPitchM']);bandH=float(stats['approxCrownBandM']);lower=bottom+float(stats['approxLowerUnlitZoneM']);amplitude=6.0;crownBase=top-bandH-amplitude-1.5
# Native OSM-based perimeter points, preserve actual footprint and body.
topPts=np.unique(np.round(world[world[:,2]>top-.05,:2],5),axis=0);center=topPts.mean(0);T=topPts-center;angle=np.arctan2(T[:,1],T[:,0]);rad=np.linalg.norm(T,axis=1)
phase=float(np.angle(np.sum((rad-rad.mean())*np.exp(-4j*angle))))
def cap_z(xy):
 a=math.atan2(xy[1]-center[1],xy[0]-center[0]);return top-amplitude*(.5-.5*math.cos(4*a+phase))
# The original top was a flat extruded roof. Preserve all body vertices, only
# lower old top to the authored crown base; an actual new closed shell fills it.
changed=old_coords.copy();inv=o.matrix_world.inverted()
for i,w in enumerate(world):
 if w[2]>crownBase:
  v=w.copy();v[2]=crownBase;changed[i]=inv@Vector(v)
build=[];M=bpy.data.materials
def srgb(c):
 a=np.asarray(c);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def material(name,color,rough,metal=0,em=None,strength=0):
 m=M.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em is not None:b.inputs['Emission Color'].default_value=(*em,1);b.inputs['Emission Strength'].default_value=strength
 return m
crownMat=material('1134 physically shaded sculpted crown',(.045,.057,.067),.34,.44)
goldRGB=srgb(stats['crownMedianRGB']);bandMat=material('1134 source-anchored golden crown bands',(.40,.27,.08),.38,.25,goldRGB,1.9)
roofMat=material('1134 inferred recessed crown roof',(.035,.037,.040),.62,.15)
# Connect every existing perimeter side. Shared top curve depends on world XY,
# so adjoining segments meet even where original prism duplicates vertices.
edges=[]
for poly in me.polygons:
 vv=world[list(poly.vertices)]
 if np.ptp(vv[:,2])<20:continue
 vv=vv[vv[:,2]>top-.05]
 if len(vv)!=2:continue
 a,b=vv[0,:2],vv[1,:2]
 if np.linalg.norm(a-b)>.4:edges.append((a,b))
assert len(edges)>=8,len(edges)
V=[];F=[];Gv=[];Gf=[];roofPts=[]
for a,b in edges:
 L=np.linalg.norm(b-a);N=np.array([b[1]-a[1],a[0]-b[0]])/L
 if np.dot(N,(a+b)/2-center)<0:N=-N
 steps=max(4,int(math.ceil(L/2.0)));q=np.linspace(a,b,steps+1);z=np.array([cap_z(x) for x in q]);start=len(V)
 for x,h in zip(q,z):V.extend([(x[0],x[1],crownBase),(x[0],x[1],h)])
 for j in range(steps):F.append((start+2*j,start+2*j+2,start+2*j+3,start+2*j+1))
 roofPts.extend([(x[0],x[1],h) for x,h in zip(q,z)])
 # Six thin curved LED bands, actual photos show warm upper crown lighting.
 offsets=np.linspace(1.1,bandH-.9,6)
 for k,off in enumerate(offsets):
  K=len(Gv);wid=.80 if k<4 else .65
  for x,h in zip(q+N*.10,z-off):
   Gv.extend([(x[0],x[1],h-wid/2),(x[0],x[1],h+wid/2)])
  for j in range(steps):Gf.append((K+2*j,K+2*j+2,K+2*j+3,K+2*j+1))
def mesh(name,v,f,mat):
 m=bpy.data.meshes.new(name);m.from_pydata(v,[],f);m.update();x=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(x);m.materials.append(mat);build.append(x);return x
mesh('1134 Magnolia crown shell',V,F,crownMat);bands=mesh('1134 Magnolia actual-style six golden crown bands',Gv,Gf,bandMat)
# Recessed top closure, not a horizontal luminous billboard.
roof=np.unique(np.round(np.asarray(roofPts),5),axis=0);theta=np.arctan2(roof[:,1]-center[1],roof[:,0]-center[0]);roof=roof[np.argsort(theta)];rv=roof.tolist()+[[float(center[0]),float(center[1]),float(top-amplitude-.35)]];rf=[(i,(i+1)%len(roof),len(roof)) for i in range(len(roof))];mesh('1134 Magnolia inferred crown roof',rv,rf,roofMat)
# Night-only display is on actual vertical tower faces, with metric UV.
# Real #6 and #8 show floor-line LED matrix with dynamic images; represent
# a stable non-text blue/light pattern and sparse lower occupied windows.
uv=me.uv_layers.new(name='1134 metric tower facade');old_mi=[q.material_index for q in me.polygons];new_mi=old_mi.copy();nightMat=material('1134 physically lit blue LED curtain wall',(.018,.030,.056),.36,.38);n=nightMat.node_tree.nodes;l=nightMat.node_tree.links;b=n.get('Principled BSDF')
def scalar(op,a,c=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,c)):
  if isinstance(v,(float,int,np.floating,np.integer)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def mult(a,c):return scalar('MULTIPLY',a,c)
def add(a,c):return scalar('ADD',a,c)
def mix(a,c,f):
 q=n.new('ShaderNodeMixRGB');l.new(f,q.inputs[0])
 for i,v in enumerate((a,c),1):
  if isinstance(v,(tuple,list,np.ndarray)):q.inputs[i].default_value=(*v,1) if len(v)==3 else v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;sep=n.new('ShaderNodeSeparateXYZ');l.new(t.outputs[0],sep.inputs[0]);X=sep.outputs['X'];Y=sep.outputs['Y'];row=scalar('DIVIDE',scalar('SUBTRACT',Y,bottom),pitch);col=scalar('DIVIDE',X,1.65);r=scalar('FRACT',row);c=scalar('FRACT',col)
rows=scalar('GREATER_THAN',r,.82);mull=mult(scalar('LESS_THAN',c,.14),mult(scalar('GREATER_THAN',r,.12),scalar('LESS_THAN',r,.82)));grid=scalar('MAXIMUM',rows,mult(mull,.50))
window=mult(mult(scalar('GREATER_THAN',c,.14),scalar('LESS_THAN',c,.86)),mult(scalar('GREATER_THAN',r,.17),scalar('LESS_THAN',r,.72)))
cell=n.new('ShaderNodeCombineXYZ');l.new(scalar('FLOOR',col),cell.inputs['X']);l.new(scalar('FLOOR',row),cell.inputs['Y']);cell.inputs['Z'].default_value=85.;rand=n.new('ShaderNodeTexWhiteNoise');rand.noise_dimensions='3D';l.new(cell.outputs[0],rand.inputs['Vector'])
field=mult(scalar('GREATER_THAN',Y,lower),scalar('LESS_THAN',Y,crownBase));bodyWindows=mult(mult(window,scalar('LESS_THAN',rand.outputs['Value'],.075)),scalar('SUBTRACT',1.,field))
# Blue show-state palette anchored to actual #6 display RGB quantiles.
blue=srgb(stats['sourceViews'][0]['displayRGBP50']);pale=srgb(stats['sourceViews'][0]['displayRGBP85']);phaseDisplay=add(mult(Y,.056),mult(X,.071));stripe=scalar('GREATER_THAN',scalar('SINE',phaseDisplay),.68);second=scalar('SINE',add(mult(Y,.029),mult(X,-.045)));whitePattern=mult(stripe,scalar('GREATER_THAN',second,.02))
ledColor=mix(np.clip(blue*2.5,0,1),np.clip(pale*1.12,0,1),whitePattern)
stage=mult(field,add(mult(grid,1.65),mult(window,add(.18,mult(whitePattern,.82)))));strength=add(stage,mult(bodyWindows,1.25));cFinal=mix((.81,.64,.39),ledColor,field);l.new(cFinal,b.inputs['Emission Color']);l.new(strength,b.inputs['Emission Strength'])
mi=len(me.materials);me.materials.append(nightMat);count=0
for poly in me.polygons:
 vv=world[list(poly.vertices)]
 if len(vv)<3 or np.ptp(vv[:,2])<20:continue
 pair=max(((np.linalg.norm(a[:2]-c[:2]),a,c) for a in vv for c in vv),key=lambda x:x[0]);L,a,c=pair
 if L<.4:continue
 T=(c[:2]-a[:2])/L
 for li in poly.loop_indices:
  v=world[me.loops[li].vertex_index];uv.data[li].uv=(float(np.dot(v[:2]-a[:2],T)),float(v[2]))
 new_mi[poly.index]=mi;count+=1
assert count>=8,count
prev=bpy.app.driver_namespace['apply_selected_923'];geom_test=os.getenv('BUND_MAGNOLIA_GEOM_TEST')=='1';shared=geom_test and os.getenv('BUND_MAGNOLIA_SHARED_CROWN')=='1'
def mode(mode):
 prev(mode);shape=geom_test and (mode=='night' or shared);me.vertices.foreach_set('co',(changed if shape else old_coords).ravel());me.polygons.foreach_set('material_index',new_mi if mode=='night' else old_mi);me.update()
 for a in build:
  visible=mode=='night' if a==bands else shape
  a.hide_render=not visible;a.hide_viewport=not visible
 # Shared-mode geometry candidate has gold metal strips but no lights in day.
 bandMat.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value=1.9 if mode=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'buildingObject':o.name,'originalHeightM':top-bottom,'architectHeightM':stats['architectHeightM'],'physicalCrownBaseM':crownBase,'inferredPeakToTroughM':amplitude,'goldBandCount':6,'sourceCrownBandApproxM':bandH,'approxLEDStartM':lower,'floorPitchM':pitch,'bodyLEDWallFaces':count,'crownShellFaces':len(F),'goldRibbonFaces':len(Gf),'roofClosureTriangles':len(rf),'crownGeometryActive':geom_test,'sharedGeometryExperimental':shared,'silhouetteGate':'1136 inferred shape worsened all three native roof-edge medians; default keeps original envelope','limits':'Physical night model guided by actual April 2026 CC0 source photos, approximate crown profile and illustrative non-text blue LED display. No exact animated display/photometric measurement. Default preserves original mapped envelope in all modes after independent silhouette rejection; physical gold ribbons and LED pattern are night-only. Actual reserve/translated view evaluation required.'};(d/'scene-1134-public.json').write_text(json.dumps(rep,indent=2));print('1134 physical Magnolia',rep,flush=True)
