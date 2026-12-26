# Optional Blender integration helper for parent. NOT executed by this agent.
# Apply AFTER CP1719 world-space affine. All named polygons must match exact private source geometry.
import json
import numpy as np
from mathutils import Vector
from itertools import product
def apply_panes(scene,coordinate_path):
    specs=json.load(open(coordinate_path));plan=[]
    for name,sp in specs.items():
        ob=scene.objects.get(name)
        if ob is None or ob.type!='MESH':raise RuntimeError('Missing pane object '+name)
        mesh=ob.data;world=ob.matrix_world;inv=world.inverted();verts=np.array([tuple(world@v.co)for v in mesh.vertices]);bins={}
        for vid,xyz in enumerate(verts):bins.setdefault(tuple(np.floor(xyz/.012).astype(int)),[]).append(vid)
        prescribed={};matched=0
        for q in sp['paneQuads']:
            old=np.array(q['cornersBlenderXYZ']);new=np.array(q['candidateCornersBlenderXYZ']);d=[];idx=[]
            for xyz in old:
                cell=np.floor(xyz/.012).astype(int);choices=[j for offset in product((-1,0,1),repeat=3) for j in bins.get(tuple(cell+offset),[])]
                if not choices:raise RuntimeError(f'{name}: no nearby pane corner')
                dist=np.linalg.norm(verts[choices]-xyz,axis=1);k=int(np.argmin(dist));d.append(dist[k]);idx.append([choices[j] for j in np.where(dist<=.012)[0]])
            if max(d)>0.012 or any(not l for l in idx) or len(set(j for l in idx for j in l))!=sum(len(l)for l in idx):raise RuntimeError(f'{name}: mismatched quad vertex positions {max(d)}')
            for ids,target in zip(idx,new):
                for j in ids:
                    if int(j)in prescribed and np.linalg.norm(prescribed[int(j)]-target)>.001:raise RuntimeError('Conflicting pane vertex destinations')
                    prescribed[int(j)]=target
            matched+=1
        # verify every affected mesh polygon is all-pane. If topology shared with structural face, reject.
        changed=set(prescribed);faces=[p for p in mesh.polygons if changed.intersection(p.vertices)]
        if any(not set(p.vertices).issubset(changed) for p in faces):raise RuntimeError('Pane geometry shares structural vertex '+name)
        if matched!=sp['count']:raise RuntimeError('Unmatched pane geometry')
        materials={ob.data.materials[p.material_index].name if p.material_index<len(ob.data.materials) and ob.data.materials[p.material_index] else '<none>' for p in faces}
        plan.append((ob,inv,prescribed,sorted(materials)))
    # atomic planning done above, only scoped pane vertices now move.
    for ob,inv,coords,materials in plan:
        if ob.data.users>1:ob.data=ob.data.copy()
        for idx,xyz in coords.items():ob.data.vertices[idx].co=inv@Vector(xyz)
        ob.data.update()
    return {'objects':len(plan),'vertices':sum(len(p[2])for p in plan),'materialsByObject':{p[0].name:p[3]for p in plan}}
