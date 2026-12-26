"""Mode-safe physically shaded north-bank fallback using source-derived
day color palettes and existing measured/mapped envelopes. Keep strongly
corroborated corrected source projector where it supplies actual appearance;
else render coherent per-building curtain wall or masonry, not a blurry
projected foreground fragment. All other modes and geometry unchanged."""
import bpy,json,os,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016';src=p/'active-day-1104/corrected-day-1141';D=json.load(open(src/'report-1141-public.json'));sty={q['objectId']:q for q in json.load(open(p/'geometry-audit-1061/clean-facades-1076/style-1081/style-1081-public.json'))['styles']};G=json.load(open(p/'joint-bank-1091/geometry-1091-private.json'));rows=[]
def lin(c):
 a=np.asarray(c);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if isinstance(x,(int,float)):q.inputs[i].default_value=float(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
def mix(n,l,a,b,w):
 q=n.new('ShaderNodeMixRGB');l.new(w,q.inputs[0])
 for i,x in enumerate([a,b],1):
  if isinstance(x,(tuple,list,np.ndarray)):q.inputs[i].default_value=tuple(x)+(1.,) if len(x)==3 else tuple(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
for r in D['palette']:
 if r['sampleCount']<180 or r['sourceGroups']<2:continue
 ob=bpy.data.objects.get(r['object'])
 if not ob or ob.type!='MESH':continue
 # Keep exact prior source projector on supported pixels, new physical
 # fallback on the weak or absent parts only. Earlier 1316 applies the
 # corrected source visibility/poses and corrected vertices in day.
 ob.data=ob.data.copy();me=ob.data;original=[q.material_index for q in me.polygons];new=original.copy();uv=me.uv_layers.new(name='1319 metric day wall UV');supported=0;faces=0;cache={}
 if str(r['objectId']) in G:
  V=np.asarray(G[str(r['objectId'])]['V']);assert len(V)==len(me.vertices),(ob.name,len(V),len(me.vertices));V=V[:,[0,2,1]]*[1,-1,1]
 else:V=np.asarray([list(ob.matrix_world@q.co) for q in me.vertices])
 st=sty.get(r['objectId'],{});hp=st.get('horizontal',{}).get('pitchM',3.25);vp=st.get('vertical',{}).get('pitchM',3.6)
 # Glass classification follows previous source-style physical experiment.
 glassy=r['objectId'] in (76,78,82,84,85,90,92,97,98,99,110,143,235)
 glassratio=.80 if glassy else .62;minu=(1-glassratio)*.5;minv=.12 if glassy else .20
 mid=lin(r['medianDayRGB']);dark=lin(r['p20RGB']);light=lin(r['p80RGB']);frame=np.clip((.65*mid+.35*light)*1.15,.035,.55);glass=np.clip((.73*dark+.27*mid)*1.06,.025,.42)
 for poly in me.polygons:
  vv=V[np.asarray(list(poly.vertices))];height=np.ptp(vv[:,2])
  if len(vv)<3 or height<2.2:continue
  pair=max(((np.linalg.norm(a[:2]-b[:2]),a,b) for a in vv for b in vv),key=lambda t:t[0]);W,A,B=pair
  if W<.6:continue
  T=(B[:2]-A[:2])/W
  for j in poly.loop_indices:
   a=V[me.loops[j].vertex_index];uv.data[j].uv=(float((a[:2]-A[:2])@T),float(a[2]))
  oldidx=original[poly.index];old=me.materials[oldidx]
  if not old or not old.use_nodes:continue
  if oldidx not in cache:
   m=old.copy();m.name=f"1319 source-informed north day {r['objectId']} {oldidx}";n=m.node_tree.nodes;l=m.node_tree.links;o=next(x for x in n if x.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket
   u=n.new('ShaderNodeUVMap');u.uv_map=uv.name;sp=n.new('ShaderNodeSeparateXYZ');l.new(u.outputs[0],sp.inputs[0]);X=sc(n,l,'DIVIDE',sp.outputs['X'],hp);Y=sc(n,l,'DIVIDE',sp.outputs['Y'],vp);fx=sc(n,l,'FRACT',X);fy=sc(n,l,'FRACT',Y)
   wx=sc(n,l,'MULTIPLY',sc(n,l,'GREATER_THAN',fx,minu),sc(n,l,'LESS_THAN',fx,1-minu));wy=sc(n,l,'MULTIPLY',sc(n,l,'GREATER_THAN',fy,minv),sc(n,l,'LESS_THAN',fy,.90));window=sc(n,l,'MULTIPLY',wx,wy)
   cell=n.new('ShaderNodeCombineXYZ');l.new(sc(n,l,'FLOOR',X),cell.inputs[0]);l.new(sc(n,l,'FLOOR',Y),cell.inputs[1]);cell.inputs[2].default_value=float(r['objectId']%97);no=n.new('ShaderNodeTexWhiteNoise');no.noise_dimensions='3D';l.new(cell.outputs[0],no.inputs[0]);glassVar=mix(n,l,glass*.94,np.minimum(glass*1.07,.5),no.outputs['Value']);cl=mix(n,l,frame,glassVar,window)
   bs=n.new('ShaderNodeBsdfPrincipled');l.new(cl,bs.inputs['Base Color']);bs.inputs['IOR'].default_value=1.46;bs.inputs['Specular IOR Level'].default_value=.42;l.new(sc(n,l,'SUBTRACT',.64,sc(n,l,'MULTIPLY',window,.34)),bs.inputs['Roughness']);l.new(sc(n,l,'MULTIPLY',window,.08),bs.inputs['Metallic'])
   bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.16;bump.inputs['Distance'].default_value=.065;l.new(sc(n,l,'SUBTRACT',1.,window),bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal']);cur=bs.outputs[0]
   group=next((q for q in n if q.type=='GROUP' and q.node_tree and q.node_tree.name=='403 exact source visibility north-day-472'),None)
   if group and group.outputs.get('Supported weight'):
    # Only strong corrected projector coverage survives. The smooth gate
    # is not an artificial edge-mask; it is the renderer's ID/depth/alpha
    # support. Keep source colors where corroborated.
    k=n.new('ShaderNodeMapRange');k.clamp=True;k.interpolation_type='SMOOTHSTEP';k.inputs['From Min'].default_value=.28;k.inputs['From Max'].default_value=.82;l.new(group.outputs['Supported weight'],k.inputs['Value']);mx=n.new('ShaderNodeMixShader');l.new(k.outputs[0],mx.inputs[0]);l.new(cur,mx.inputs[1]);l.new(prior,mx.inputs[2]);cur=mx.outputs[0];supported+=1
   gate=n.new('ShaderNodeValue');gate.name='1319 physical fallback day gate';gate.outputs[0].default_value=0.;mx=n.new('ShaderNodeMixShader');l.new(gate.outputs[0],mx.inputs[0]);l.new(prior,mx.inputs[1]);l.new(cur,mx.inputs[2]);l.new(mx.outputs[0],o.inputs['Surface']);mi=len(me.materials);me.materials.append(m);cache[oldidx]=(mi,gate)
  new[poly.index]=cache[oldidx][0];faces+=1
 if faces:rows.append((ob,original,new,[x[1] for x in cache.values()],faces,supported,r,hp,vp))
assert len(rows)>10,len(rows)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);on=m=='day' and os.getenv('BUND_NORTH_PHYSICAL_FALLBACK','0')=='1'
 for ob,old,new,g,faces,sup,r,hp,vp in rows:
  ob.data.polygons.foreach_set('material_index',new if on else old);ob.data.update()
  for n in g:n.outputs[0].default_value=float(on)
bpy.app.driver_namespace['apply_selected_923']=mode
(src/'scene-1319-public.json').write_text(json.dumps({'objects':len(rows),'verticalFaces':sum(q[4] for q in rows),'materialsWithObservedProjectionGate':sum(q[5] for q in rows),'rows':[{'objectId':q[6]['objectId'],'sourcePixels':q[6]['sampleCount'],'faces':q[4],'pitchM':[q[7],q[8]]}for q in rows],'limits':'Corrected day source projector retained only where its actual support is strong. Physical material fallback from multi-source day palette, window pitches partly inferred. Shared metric UV and geometry, day only. Actual validation required.'},indent=2));print('1319 physical day fallback objects',len(rows),'faces',sum(q[4] for q in rows),flush=True)
