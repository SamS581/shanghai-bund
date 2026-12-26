import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-west-native-facade-1674'
q=json.load(open(O/'west-source-mask-public.json'));basis=np.array(q['cameraBasisBlender']);C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
# Use actual near coherent physical façade object only. Other objects
# preserved, source mask rejects occluding foreground classes.
ob=bpy.data.objects['1665 physical coherent near-context facade bodies']
me=ob.data;me.calc_loop_triangles();v=np.array([tuple(obmatrix@q.co)for q in me.vertices]) if False else np.array([tuple(ob.matrix_world@q.co)for q in me.vertices]);F=np.array([tuple(t.vertices)for t in me.loop_triangles]);world=v[F]
for i in(65,60,73):
 c=np.array([C[i,0],-C[i,2],C[i,1]]);q=(world-c)@basis;good=(q[:,:,2].min(1)>1.);q=q[good];q.astype('<f4').tofile(O/f'source{i}-west-triangles-private.f32')
 D={'sourceCamera':i,'cameraWorldBlender':c.tolist(),'cameraBasisBlender':basis.tolist(),'width':1800,'height':1200,'focalPixels':1200,'exportedTriangles':len(q),'actualTarget':ob.name};(O/f'source{i}-west-depth-export-public.json').write_text(json.dumps(D,indent=2)); print(D)
