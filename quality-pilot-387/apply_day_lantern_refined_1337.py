"""Source-observed near-field Bund lantern silhouette, black metal
collar/frame and neutral granite caps. Actual old pole anchors preserved.
Day-only candidate. 'anchored' uses old shaft-top join; 'lowered' explores
metric source-fit head elevation, shortening top of old shaft reversibly.
No exact other-fixture survey or night geometry change."""
import bpy,os,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/active-day-1104/near-lamp-stone-1320';A=json.load(open(p/'measure-1320-public.json'));B=json.load(open(p/'profile-1321-public.json'));palette=A['paletteSRGB'];profile=np.asarray(A['medianNormalizedHeadWidth']);ts=np.asarray(A['normalizedHeightBottomToTop']);H=float(B['candidateHeightM']);W=float(B['candidateWidthM']);OFF=float(B['medianBottomRelativeToShaftTopM'])
assert .50<H<.90 and .20<W<.50 and -.50<OFF<-.15
def lin(c):
 a=np.asarray(c);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def mat(name,c,rough,metal=0.):
 m=bpy.data.materials.new('1337 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=tuple(c)+(1.,);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal;bs.inputs['IOR'].default_value=1.46;return m
glass=mat('unlit gray-green frosted lantern glass',np.clip(lin(palette['glass'])*1.54,.15,.86),.29);bs=glass.node_tree.nodes.get('Principled BSDF');bs.inputs['Specular IOR Level'].default_value=.28;bs.inputs['Transmission Weight'].default_value=.04
# Small source-observed mottled diffuser contrast, not exact dirt texture.
n=glass.node_tree.nodes;l=glass.node_tree.links;tx=n.new('ShaderNodeTexNoise');tx.inputs['Scale'].default_value=14.;tx.inputs['Detail'].default_value=2.;tx.inputs['Roughness'].default_value=.58;uv=n.new('ShaderNodeTexCoord');l.new(uv.outputs['Generated'],tx.inputs['Vector']);r=n.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=tuple(np.clip(lin(palette['glass'])*1.26,0,.87))+(1.,);r.color_ramp.elements[1].color=tuple(np.clip(lin(palette['glass'])*1.68,0,1))+(1.,);l.new(tx.outputs['Fac'],r.inputs[0]);l.new(r.outputs['Color'],bs.inputs['Base Color'])
frame=mat('dark coated frame and tapered collar',np.clip(lin(palette['frame'])*.48,.018,.09),.40,.22);cap=mat('charcoal cap finish',np.clip(lin(palette['frame'])*.57,.025,.10),.52,.16)
allmesh=[o for o in bpy.data.objects if o.type=='MESH'];shades=[o for o in allmesh if o.name.startswith('luminous lamp shade')];poles={o.name:o for o in allmesh if o.name.startswith('lamp pole')};rows=[];used=set()
def bounds(o):
 a=np.array([list(o.matrix_world@Vector(v)) for v in o.bound_box]);return a.min(0),a.max(0)
# All head geometry built around measured axis from actual original objects.
# Same full head shape normalized by the three independent train silhouettes.
levels=np.r_[0,ts,1.];radii=np.r_[.23,profile,.17]*W/2.;K=64
verts=[];faces=[];idx=[]
for j,(t,rr) in enumerate(zip(levels,radii)):
 for k in range(K):
  a=2*math.pi*k/K;verts.append((rr*math.cos(a),rr*math.sin(a),float(t*H)))
for j in range(len(levels)-1):
 t=(levels[j]+levels[j+1])*.5
 for k in range(K):
  faces.append([j*K+k,j*K+(k+1)%K,(j+1)*K+(k+1)%K,(j+1)*K+k])
  th=2*math.pi*(k+.5)/K
  # Two modest outer rim joints at +/-90 degrees from front panel.
  # Local front azimuth inferred from training views and transported
  # along the measured pole tangent; shape remains visually estimated.
  rib=abs((th%(math.pi))-math.pi/2)<.075
  idx.append(2 if t>.845 else 1 if t<.225 or rib else 0)
faces.extend([list(range(K))[::-1],list(range((len(levels)-1)*K,len(levels)*K))]);idx.extend([1,2])
me=bpy.data.meshes.new('1337 source-profile actual lantern style');me.from_pydata(verts,[],faces);me.materials.append(glass);me.materials.append(frame);me.materials.append(cap);me.update()
for f,i in zip(me.polygons,idx):f.material_index=i;f.use_smooth=True
# Train views looked through the actual broad uninterrupted front pane.
# Orient it from their camera azimuth relative to the actual railing tangent.
Q=json.load(open(p.parent.parent.parent/'day-train-pose-1140/source-poses-1140-private.json'))
def pcenter(o):
 a,b=bounds(o);return (a[:2]+b[:2])*.5
ordered=sorted([o for o in poles.values()],key=lambda o:pcenter(o)[1]);coords=np.asarray([pcenter(o) for o in ordered]);tangent={}
for j,o0 in enumerate(ordered):
 v=coords[min(j+1,len(coords)-1)]-coords[max(0,j-1)];tangent[o0.name]=math.atan2(v[1],v[0])
refpole=poles['lamp pole.006'];x0,y0=pcenter(refpole);cam=np.mean([[Q[str(i)]['C'][0],-Q[str(i)]['C'][2]] for i in [3,4,5]],axis=0);vec=cam-[x0,y0];relative=math.atan2(vec[1],vec[0])-tangent[refpole.name]
for old in shades:
 suffix=old.name[len('luminous lamp shade'):];pole=poles.get('lamp pole'+suffix)
 if pole is None:continue
 sl,sh=bounds(old);pl,ph=bounds(pole);xy=(sl[:2]+sh[:2])*.5;pxy=(pl[:2]+ph[:2])*.5
 if np.linalg.norm(xy-pxy)>.13:continue
 # Locate only a tiny companion cap at the same world position, excluding
 # all long pole or rail meshes and unrelated scenery.
 cc=[]
 for ob in allmesh:
  if ob in (old,pole) or ob.name in used:continue
  if not ('cap' in ob.name.lower() or 'lamp' in ob.name.lower() or 'lantern' in ob.name.lower()):continue
  a,b=bounds(ob);c=(a+b)*.5;dim=b-a
  if np.linalg.norm(c[:2]-xy)<.06 and .20<max(dim[:2])<.68 and dim[2]<.26 and sh[2]-.13<c[2]<sh[2]+.28:cc.append((abs(c[2]-sh[2]),ob))
 hood=min(cc,key=lambda z:z[0])[1] if cc else None
 if hood:used.add(hood.name)
 # New body includes cap; old shade/cap hidden in candidate. Original shaft
 # is kept at old position in anchored variant, only top ring shortened in
 # lower variant. Prevent changing an unrelated multi-part pole.
 pole.data=pole.data.copy();verts0=[v.co.copy() for v in pole.data.vertices];w0=np.asarray([list(pole.matrix_world@v.co) for v in pole.data.vertices]);top=float(w0[:,2].max());ring=np.flatnonzero(w0[:,2]>top-.075);assert len(ring)>=4,(pole.name,len(ring));lower=pole.matrix_world.inverted().to_3x3()@Vector((0,0,OFF))
 ob=bpy.data.objects.new('1337 source profile lantern '+(suffix or '000'),me);bpy.context.collection.objects.link(ob);ob.hide_render=True;ob.rotation_euler.z=tangent[pole.name]+relative
 rows.append((old,pole,hood,ob,xy,top,verts0,ring,lower,old.hide_render,hood.hide_render if hood else True))
assert len(rows)>=25,len(rows)
# Stone top caps and repeated pier sides: neutral source palette instead of
# ochre. Preserve old bump/photo nodes; clone only selected pier material
# slots and apply bounded color tint on day. No unrelated wall materials.
stone=[]
for ob in allmesh:
 if ob.type!='MESH' or not ob.name.startswith(('493 stone cap','493 lamp anchored inferred pier','493 measured pier','measured granite pier','inferred pier cap')):continue
 ob.data=ob.data.copy();slots=list(ob.data.materials);orig=[f.material_index for f in ob.data.polygons];new=orig.copy();cache={}
 for po in ob.data.polygons:
  k=orig[po.index];old=slots[k] if k<len(slots) else None
  if not old or not old.use_nodes:continue
  iscap='cap' in ob.name.lower()
  if k not in cache:
   m=old.copy();m.name='1337 neutral day stone '+ob.name+' '+str(k);n=m.node_tree.nodes;l=m.node_tree.links;bs=next((x for x in n if x.type=='BSDF_PRINCIPLED'),None)
   if not bs:continue
   # Preserve the observed photo texture & material relief, but neutralize
   # its ochre bias. Source display radiance is not measured albedo.
   c=np.clip(lin(palette['cap' if iscap else 'body'])*(1.60 if iscap else 2.35),.035,.30)
   q=n.new('ShaderNodeMixRGB');q.blend_type='MIX';q.inputs[0].default_value=.80 if iscap else .38;q.inputs[2].default_value=tuple(c)+(1.,)
   if bs.inputs['Base Color'].is_linked:l.new(bs.inputs['Base Color'].links[0].from_socket,q.inputs[1])
   else:q.inputs[1].default_value=bs.inputs['Base Color'].default_value
   l.new(q.outputs[0],bs.inputs['Base Color']);mi=len(ob.data.materials);ob.data.materials.append(m);cache[k]=mi
  new[po.index]=cache[k]
 if cache:stone.append((ob,orig,new))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);style=os.getenv('BUND_LANTERN_SHAPE','off');on=m=='day' and style in ('anchored','lowered');lowered=style=='lowered';st=m=='day' and os.getenv('BUND_PIER_DAY_NEUTRAL','0')=='1'
 for old,pole,hood,ob,xy,top,verts0,ring,lower,origHide,hoodHide in rows:
  for j in ring:pole.data.vertices[int(j)].co=verts0[int(j)]+lower if on and lowered else verts0[int(j)]
  pole.data.update()
  old.hide_render=True if on else origHide
  if hood:hood.hide_render=True if on else hoodHide
  ob.location=(float(xy[0]),float(xy[1]),top+(OFF if lowered else .005));ob.hide_render=not on
 for ob,old,new in stone:ob.data.polygons.foreach_set('material_index',new if st else old);ob.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
report={'heads':len(rows),'matchedSeparateCaps':sum(q[2] is not None for q in rows),'stoneObjects':len(stone),'profileHeightM':H,'profileWidthM':W,'loweredCandidateOffsetM':OFF,'limits':'Original measured pole axes, only observed lantern style approximated across legacy identical fixture names. Source-based physical silhouette and neutral stone candidate. Two thinner outer frame joints oriented by the actual training-view azimuth relative to rail tangent. Source glass brighter nonemissive frosted candidate; not a measured photometric calibration. Original night/dusk retained, independent day actual tests required.'};(p/'scene-1337-public.json').write_text(json.dumps(report,indent=2));print('1337 head frame, cap and granite',report,flush=True)
