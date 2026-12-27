"""Smooth source-informed curb extension with current elevation retained.
A connected strip overlaps existing stone with vertex alpha fade; inferred
4.5m terminal transitions toward old border avoid stair-step asphalt seams.
No source-unknown height claim or main walkway navigation edit."""
import bpy,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';g=np.load(O/'lower-plaza-curb-taper-audit-private.npz');f=np.load(O/'lower-plaza-curb-fit-private.npz');oldgrid=np.load(O/'lower-plaza-visibility-native-private.npz');s=bpy.context.scene;k=g['kind'];Y=g['groundY'];occ=g['occupied'];off=g['offsets'];tt=g['along'];target=g['desiredOffsets'];H=len(tt);p=f['ends'];N=f['normal']
old=np.full(H,np.nan)
for i,row in enumerate(k):
 b=np.where((row[:-1]==1)&(row[1:]==2))[0]
 if len(b):old[i]=.5*(off[b[-1]]+off[b[-1]+1])
M=int(np.ceil(np.nanmax(target-old+.6)/.16))+1;V=[];alpha=[];good=[];boundary=[]
for i,t in enumerate(tt):
 center=p[0]*(1-t)+p[1]*t;active=np.isfinite(old[i]) and np.isfinite(target[i]) and (target[i]-old[i]>.12)
 a=old[i]-.58 if active else 0.;b=target[i]-.055 if active else 0.
 for d in np.linspace(a,b,M):
  c=center+N*d;ix=int(np.clip(np.rint((d-off[0])/.2),0,len(off)-1));valid=active and np.isfinite(Y[i,ix]) and k[i,ix] in [1,2] and not occ[i,ix]
  inds=np.isfinite(Y[i]);h=np.interp(d,off[inds],Y[i,inds]) if inds.any() else -8.
  V.append((c[0],-c[2],h+.026));u=np.clip((d-a)/.58,0,1) if active else 0;alpha.append(u*u*(3-2*u));good.append(valid)
 boundary.append((active,center,a,b))
V=np.array(V,float);good=np.array(good).reshape(H,M);F=[]
for i in range(H-1):
 for j in range(M-1):
  if not good[i:i+2,j:j+2].all():continue
  a=i*M+j;inds=[a,a+M,a+M+1,a+1]
  if np.ptp(V[inds,2])>.20:continue
  F.append(tuple(inds))
F=np.array(F,np.int32);sel,inv=np.unique(F,return_inverse=True);v=V[sel];mesh=bpy.data.meshes.new('1992 continuous inferred plaza extension current terrain');mesh.from_pydata(v.tolist(),[],inv.reshape(-1,4).tolist());mesh.update();ob=bpy.data.objects.new('1992 source-informed lower plaza curb extension',mesh);s.collection.objects.link(ob)
# Preserve paver mapping on the same physical material coordinates and
# use a separate vertex-color opacity to fade the old material boundary.
orig=s.objects['1990 lower plaza calibrated observed surface'];ov=np.array([orig.matrix_world@a.co for a in orig.data.vertices]);ox=ov[:,0].min();oz=(-ov[:,1]).min();theta=np.deg2rad(139);vx=v[:,0];vz=-v[:,1];xx=vx-ox;zz=vz-oz
co=np.c_[((xx*np.cos(theta)+zz*np.sin(theta))/1.5),((-xx*np.sin(theta)+zz*np.cos(theta))/1.5)]
q=mesh.uv_layers.new(name='Rotated physical 1.5m scanned pavement')
for i,l in enumerate(mesh.loops):q.data[i].uv=co[l.vertex_index]
x0=oldgrid['gridX'].min();x1=oldgrid['gridX'].max();z0=oldgrid['gridZ'].min();z1=oldgrid['gridZ'].max();co=np.c_[(vx-x0)/(x1-x0),1-(vz-z0)/(z1-z0)]
q=mesh.uv_layers.new(name='Current terrain XZ native atlas')
for i,l in enumerate(mesh.loops):q.data[i].uv=co[l.vertex_index]
col=mesh.color_attributes.new(name='CurbOverlapAlpha',type='FLOAT_COLOR',domain='POINT');a=np.array(alpha)[sel];rgba=np.c_[a,a,a,np.ones(len(a))].astype(np.float32);col.data.foreach_set('color',rgba.ravel())
m=orig.data.materials[0].copy();m.name='1992 lower plaza inferred physical extension';n=m.node_tree.nodes;L=m.node_tree.links;b=next(t for t in n if t.type=='BSDF_PRINCIPLED');out=next(t for t in n if t.type=='OUTPUT_MATERIAL');n['Source-inspired broad variation'].extension='EXTEND'
attr=n.new('ShaderNodeVertexColor');attr.layer_name='CurbOverlapAlpha';tr=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');L.new(attr.outputs['Color'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(b.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);mesh.materials.append(m)
# Continuous source-informed curb; rounded top lips and lengthwise terminal
# height transition are inferred, original road elevations retained.
V2=[];F2=[]
for i in range(H-1):
 if not boundary[i][0] or not boundary[i+1][0] or not good[i,-1] or not good[i+1,-1]:continue
 pts=[]
 for j in [i,i+1]:
  center=boundary[j][1];d=target[j];c=center+N*d;inds=np.isfinite(Y[j]);h=np.interp(d,off[inds],Y[j,inds])+.025;rise=.105*np.clip((target[j]-old[j])/.9,0,1)
  a=c-N*.080;b=c+N*.085;pts.append((a,b,h,rise))
 a,b,h,rise=pts[0];A,B,Hh,Rise=pts[1];base=len(V2)
 V2.extend([(a[0],-a[2],h),(A[0],-A[2],Hh),(B[0],-B[2],Hh),(b[0],-b[2],h),(a[0],-a[2],h+rise),(A[0],-A[2],Hh+Rise),(B[0],-B[2],Hh+Rise),(b[0],-b[2],h+rise)])
 F2.extend([tuple(base+j for j in x)for x in [(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]])
me=bpy.data.meshes.new('1992 smooth inferred low curb');me.from_pydata(V2,[],F2);me.update();c=bpy.data.objects.new('1992 source-informed low stone curb',me);s.collection.objects.link(c);cm=bpy.data.materials.new('1992 worn curb stone');cm.use_nodes=True;b=cm.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(.33,.32,.29,1);b.inputs['Roughness'].default_value=.87;me.materials.append(cm)
areas=np.array([p.area for p in mesh.polygons]);rep={'limits':'Existing model roadway grade unchanged plus 26mm overlay and representative 105mm curb. 0.58m overlapping stone feather; inferred terminal blend each 4.5m outside training line. Unknown-area scan physically shaded; no observed-source claim or navigation edit.','extensionMeshAreaM2':float(areas.sum()),'extensionQuads':len(F),'curbQuads':len(F2),'sourceLineLengthM':float(np.linalg.norm(p[1]-p[0])),'terminalBlendEachM':4.5}
(O/'lower-plaza-curb-taper-build-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-lower-plaza-curb-taper-1992-trial.blend'))
