"""Diagnostic source-constrained front guard + sloping rear metal panel and
observed sign. Remove only the positively identified local overlapping
bounded straight inferred guard spans, retain retaining wall, deck and
adjacent posts. Non-selected trial: end connections and physical deck edge
still need source validation before integrating as walkable geometry."""
import bpy,numpy as np,math,json,runpy,bmesh,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build_panel():
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_mid_balcony_curved_rail_2004.py'));report=mod['build']()
 s=bpy.context.scene
 front=bpy.data.objects['2004 curved mid balcony front guard diagnostic']
 # Local new material variants only; do not alter any original/shared material.
 for j,rough,metal,col in [(0,.27,.38,(.032,.039,.046,1)),(1,.31,.60,(.15,.17,.18,1))]:
  orig=front.data.materials[j];m=orig.copy();m.name='2004 curved local '+orig.name
  if m.use_nodes:
   p=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');p.inputs['Roughness'].default_value=rough;p.inputs['Metallic'].default_value=metal
   if not p.inputs['Base Color'].is_linked:p.inputs['Base Color'].default_value=col
  front.data.materials[j]=m
 # Source-referenced removal limited to local old straight guard spans. No retaining surfaces.
 old=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];m=old.data
 ids=set()
 rows0=json.loads((R/'mid-balcony-guard-components-private.json').read_text()); rows1=json.loads((R/'cd-straight-guard-connected-receiver-private.json').read_text())['components']; rows=list({r['root']:r for r in rows0+rows1}.values()); ids={r['root'] for r in rows if 3868<=r['root']<=4668 and all('iron rail' in k or 'cable rail' in k for k in r['materials'])}; assert len(ids)>45
 sel=[r for r in rows if r['root'] in ids];assert len(sel)==len(ids)
 faces=sorted({i for r in sel for i in r['faces']});assert len(faces)>100
 assert all('iron rail' in m.materials[m.polygons[i].material_index].name or 'cable rail' in m.materials[m.polygons[i].material_index].name for i in faces)
 before=len(m.polygons);bm=bmesh.new();bm.from_mesh(m);bm.faces.ensure_lookup_table();bmesh.ops.delete(bm,geom=[bm.faces[i]for i in faces],context='FACES');bm.to_mesh(m);bm.free();m.update();assert before-len(m.polygons)==len(faces)
 # Approximate observed sloping secondary metal panel. Upper line is fitted
 # with robust multi-view line geometry; exact ends and front attachment modeled.
 line=json.loads((R/'mid-balcony-rear-panel-line-fit-private.json').read_text());fit=json.loads((R/'mid-balcony-curved-rail-fit-private.json').read_text());sign=json.loads((R/'mid-balcony-sign-plane-fit-private.json').read_text());W=lambda p:np.array([p[0],-p[2],p[1]],np.float64)
 P=np.array(line['linePoint']);D=np.array(line['direction']);rear=np.array([W(P+t*D)for t in np.linspace(-2.2,2.75,28)])
 B,C=[W(fit[k]['point'])for k in ('lowerLeftCurveEnd','lowerRightEnd')];axis=C-B;axis[2]=0;axis/=np.linalg.norm(axis);outward=np.array([axis[1],-axis[0],0.])
 # Select outward offset toward positive east; lower edge attaches on curb interior.
 if outward[0]<0:outward=-outward
 lower=np.linspace(B,C,len(rear));lower+=outward*.16;lower[:,2]-=.80
 V=[];F=[]
 def tube(points,r,n=10):
  points=np.asarray(points);st=len(V);tg=np.gradient(points,axis=0);tg/=np.linalg.norm(tg,axis=1,keepdims=True)
  for p,t in zip(points,tg):
   a=np.cross(t,np.array([0.,0.,1.])if abs(t[2])<.90 else np.array([1.,0.,0.]));a/=np.linalg.norm(a);b=np.cross(t,a)
   for ph in np.linspace(0,2*np.pi,n,endpoint=False):V.append(tuple(p+r*(math.cos(ph)*a+math.sin(ph)*b)))
  for k in range(len(points)-1):
   for j in range(n):F.append((st+k*n+j,st+k*n+(j+1)%n,st+(k+1)*n+(j+1)%n,st+(k+1)*n+j))
  F.append(tuple(st+j for j in range(n-1,-1,-1)));F.append(tuple(st+(len(points)-1)*n+j for j in range(n)))
 tube(rear,.022,12);tube(lower,.018,10)
 for j in np.linspace(0,len(rear)-1,16).round().astype(int):
  tube(np.vstack([lower[j],rear[j]]),.012,8)
 # Source end triangular braces, deliberately simple rather than invented exact hardware.
 tube(np.vstack([lower[0],rear[0],rear[3]]),.022,10);tube(np.vstack([lower[-1],rear[-1],rear[-4]]),.022,10)
 me=bpy.data.meshes.new('2004 source measured rear panel mesh');me.from_pydata(V,[],F);me.update();ob=bpy.data.objects.new('2004 sloping rear panel diagnostic',me);s.collection.objects.link(ob)
 mat=bpy.data.materials.new('2004 weathered gray steel rear panel');mat.diffuse_color=(.18,.19,.18,1);mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(.17,.18,.17,1);p.inputs['Metallic'].default_value=.55;p.inputs['Roughness'].default_value=.36;me.materials.append(mat)
 for polygon in me.polygons:polygon.use_smooth=True
 # Actual sign quadrilateral and private source-derived texture; no generated wording.
 corners=np.array([W(p)for p in sign['corners']]);normal=np.cross(corners[1]-corners[0],corners[3]-corners[0]);normal/=np.linalg.norm(normal);normal*=np.sign(normal[2]);corners+=normal*.006
 sm=bpy.data.meshes.new('2004 source sign plane mesh');sm.from_pydata(corners.tolist(),[],[(0,1,2,3)]);sm.update();so=bpy.data.objects.new('2004 source rectified rear panel sign diagnostic',sm);s.collection.objects.link(so)
 uv=sm.uv_layers.new(name='Source sign');coords=[(0,1),(1,1),(1,0),(0,0)]
 for j,ix in enumerate(sm.polygons[0].loop_indices):uv.data[ix].uv=coords[j]
 signmat=bpy.data.materials.new('2004 source sign plate');signmat.use_nodes=True;nt=signmat.node_tree;nd=nt.nodes;bs=nd.get('Principled BSDF');bs.inputs['Roughness'].default_value=.72;tx=nd.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(R/'mid-balcony-sign-rectified-private.png'),check_existing=True);tx.image.pack();nt.links.new(tx.outputs['Color'],bs.inputs['Base Color']);sm.materials.append(signmat)
 sha=hashlib.sha256(np.asarray(V,dtype='<f4').tobytes()+np.asarray([j for f in F for j in f],dtype='<i4').tobytes()).hexdigest()
 return {**report,'oldGeometryChanged':True,'frontGuardGeometryPreserved':True,'localOldGuardFacesRemoved':len(faces),'oldGuardMaterialScope':'guard only; no wall/deck material removed','rearPanelGeometrySHA256':sha,'rearPanelFaces':len(F),'signCornersSourceFit':True,'limits':'Nonselected diagnostic. Front measured guard added with modeled rear panel/observed sign, overlapping local inferred outer rail runs removed. Walking surfaces and retaining wall preserved; adjacent end joins and actual ground edge still require evaluation.'}
if __name__=='__main__':
 report=build_panel();print(json.dumps(report),flush=True);(R/'mid-balcony-rear-panel-trial-public.json').write_text(json.dumps(report,indent=2))

