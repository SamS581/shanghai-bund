"""Actual night/day render pilot using independently observed local dusk
silhouette and alternate real training photo radiance. Local 2.5D proxy,
not a global city mesh. Solid city retained in unsupported areas.
"""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Quaternion,Matrix
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split("\nargs=sys.argv")[0],'route_quality_shared','exec'))
args=sys.argv[sys.argv.index('--')+1:];mode=args[0];z=float(args[1]);lat=float(args[2]);res=int(args[3]);qdir=p/'alternate-proxy-548';qa=p/'alternate-proxy-550-actual';qa.mkdir(exist_ok=True)
name=f'{mode}-{z:g}';a=np.load(qdir/(name+'-geometry-private.npz'));C=np.array(a['origin']);X=a['worldX'];H,W=X.shape;f=float(a['focal']);cy=float(a['cy'])
mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
cam=s.camera;P=Vector(C);P.x+=lat;P.y=gy(P.x,z)+1.65;q=refs['east'];R=Quaternion(q['quatWXYZ']).to_matrix();cam.location=M@P;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
s.render.use_persistent_data=True;s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.04;s.render.resolution_x=s.render.resolution_y=res;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
U,V=np.meshgrid(np.r_[np.arange(0,W,3),W-1],np.r_[np.arange(90,int(cy)+16,3),int(cy)+16]);xx=X[V,U];d=xx-C[0];pos=np.stack([xx,C[1]+(cy-V-.5)/f*d,C[2]+(U+.5-W/2)/f*d],-1).reshape(-1,3);g=np.arange(U.size).reshape(U.shape);T=np.concatenate([np.stack([g[:-1,:-1],g[1:,:-1],g[:-1,1:]],-1).reshape(-1,3),np.stack([g[1:,:-1],g[1:,1:],g[:-1,1:]],-1).reshape(-1,3)])
me=bpy.data.meshes.new('550 local alternate depth proxy');me.from_pydata(np.stack([pos[:,0],-pos[:,2],pos[:,1]],-1).tolist(),[],T.tolist());me.update();o=bpy.data.objects.new(me.name,me);s.collection.objects.link(o);o.hide_render=True
# Use identical camera-domain coordinates on the actual geometry.
def image_node(n,l):
 sr={'C':C.tolist(),'nativeTextureSize':[W,H]};uv,u,v,depth,_=project(n,l,sr);im=tx(n,l,qdir/(name+'-rgba.png'),uv);return im,depth
ma=bpy.data.materials.new('550 real alternate radiance');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;n.clear();out=n.new('ShaderNodeOutputMaterial');im,_=image_node(n,l);em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(im.outputs['Alpha'],mx.inputs[0]);l.new(tr.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface']);me.materials.append(ma)
r=[]
for variant in ('baseline','candidate'):
 if variant=='candidate':
  o.hide_render=False
  for ma in bpy.data.materials:
   if not ma.name.startswith('407 east '+mode+' ') or not ma.use_nodes:continue
   n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');old=out.inputs['Surface'].links[0].from_socket;im,depth=image_node(n,l);gate=sc(n,l,'MULTIPLY',im.outputs['Alpha'],sc(n,l,'GREATER_THAN',depth,300.));tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(gate,mx.inputs[0]);l.new(old,mx.inputs[1]);l.new(tr.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface'])
 mname=f'{name}-lat{lat:g}-{variant}';fout=qa/(mname+'.png');s.render.filepath=str(fout);pass_path(outnodes,qa/mname);t=time.time();bpy.ops.render.render(write_still=True);assert fout.stat().st_size>10000;r.append(dict(mode=mode,z=z,lateral=lat,variant=variant,actualRender=True,resolution=[res,res],seconds=time.time()-t,limits='Local proxy with actual alternate-light training colors; no heldout ground-truth accuracy claim.'));(qa/(name+f'-lat{lat:g}-report.json')).write_text(json.dumps(r,indent=2));print(r[-1],flush=True)
