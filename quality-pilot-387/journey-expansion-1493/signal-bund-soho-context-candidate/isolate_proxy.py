"""Read-only Blender audit for precise Bund SOHO proxy isolation.
Run in parent's already loaded selected scene: runpy.run_path(path).
Never edits objects, does not save or render. Exact disconnected footprint only.
"""
import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-bund-soho-context-candidate'
target=np.asarray(json.load(open(D/'aggregate-audit.json'))['conditional_fit']['original_polygon_xz'])
NAME='1651 mapped city proxy context'
tol=.75  # sub-meter source registration tolerance; do not relax automatically.
def audit(o):
    if o is None or o.type!='MESH':return {'object':NAME,'status':'not found'}
    me=o.data
    # Blender scene convention X=east, Y=north, Z=up; source scene X=east,Y=up,Z=south.
    v0=np.asarray([tuple(o.matrix_world@q.co) for q in me.vertices])
    v=v0[:,[0,2,1]];v[:,2]*=-1
    xz=v[:,[0,2]]
    # A precise spatial prefilter, then examine topology; never delete from this prefilter.
    lo=target.min(0)-tol;hi=target.max(0)+tol
    inbounds=np.all((xz>=lo)&(xz<=hi),axis=1)
    nearfaces=[f.index for f in me.polygons if all(inbounds[j] for j in f.vertices)]
    # Mesh components might have separate vertex IDs at a material seam. Exact same XYZ
    # nodes are considered joined only inside the spatial prefilter.
    parent={i:i for i in nearfaces};owner={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        x,y=root(i),root(j)
        if x!=y:parent[x]=y
    for i in nearfaces:
        for vi in me.polygons[i].vertices:
            q=tuple(np.round(v[vi]/.001).astype('i8'))
            if q in owner:union(i,owner[q])
            else:owner[q]=i
    groups={}
    for i in nearfaces:groups.setdefault(root(i),[]).append(i)
    report=[];valid=[]
    for group in groups.values():
        ids=np.unique([j for i in group for j in me.polygons[i].vertices]);vv=v[ids];xx=vv[:,[0,2]]
        dif=np.linalg.norm(xx[:,None]-target[None],axis=2)
        ylo,yhi=vv[:,1].min(),vv[:,1].max();H=yhi-ylo
        top=np.abs(vv[:,1]-yhi)<.1;bottom=np.abs(vv[:,1]-ylo)<.1
        # every mapped corner matched in both top and bottom at surveyed tolerance
        cornerTop=float(dif[top].min(0).max()) if top.any() else float('inf')
        cornerBottom=float(dif[bottom].min(0).max()) if bottom.any() else float('inf')
        # all geometry strictly lies either on edges or interior of the same mapped convex polygon.
        edges=np.roll(target,-1,axis=0)-target
        rel=xx[:,None,:]-target[None,:,:]
        c=edges[None,:,0]*rel[:,:,1]-edges[None,:,1]*rel[:,:,0]
        norm=np.linalg.norm(edges,axis=1)
        outside=np.minimum(np.maximum(c/norm,0).max(1),np.maximum(-c/norm,0).max(1))
        # orientation fixed from target vertex order, not fitted per vertex
        sign=np.sign(np.sum(target[:,0]*np.roll(target[:,1],-1)-target[:,1]*np.roll(target[:,0],-1)))
        maxOutside=float(np.maximum(-sign*c/norm,0).max())
        # Connectivity: if any unselected face shares a vertex in candidate, do not isolate.
        # Index-connected is conservative; same XYZ from different objects not removed.
        iset=set(int(j) for j in ids);fs=set(group);joined=False
        for f in me.polygons:
            if f.index not in fs and any(j in iset for j in f.vertices):joined=True;break
        # Check proper extruded sides contain both vertical endpoints and one adjacent pair.
        wallEdges=[]
        for i in range(4):
            edgeMatched=False
            for fi in group:
                q=v[list(me.polygons[fi].vertices)]
                dd=np.linalg.norm(q[:,[0,2]][:,None,:]-target[None],axis=2)
                if q[:,1].max()-q[:,1].min()>.9*H and dd[:,i].min()<tol and dd[:,(i+1)%4].min()<tol:
                    edgeMatched=True;break
            wallEdges.append(edgeMatched)
        roof=any(np.all(np.abs(v[list(me.polygons[fi].vertices),1]-yhi)<.1) for fi in group)
        ismatch=cornerTop<tol and cornerBottom<tol and maxOutside<tol and all(wallEdges) and roof and not joined and 5<H<160
        info={'faces':len(group),'vertices':len(ids),'cornerTopMaxM':cornerTop,'cornerBottomMaxM':cornerBottom,'outsideMaxM':maxOutside,'baseY':float(ylo),'roofY':float(yhi),'heightM':float(H),'edgeWalls':wallEdges,'roof':roof,'joinedOutsideComponent':joined,'match':bool(ismatch)}
        report.append(info)
        if ismatch:valid.append((group,ids.tolist()))
    out={'object':o.name,'prefilter_faces':len(nearfaces),'components':report,'status':'unique exact disconnected proxy' if len(valid)==1 else 'no unique match; DO NOT REMOVE'}
    if len(valid)==1:
        out['face_indices']=valid[0][0];out['vertex_indices']=valid[0][1]
    return out
result=audit(bpy.data.objects.get(NAME))
(D/'proxy-isolation-audit-private.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
# Only in parent's explicitly selected candidate copy, after this exact successful result:
# assert result['status']=='unique exact disconnected proxy'
# o=bpy.data.objects[result['object']]
# if o.data.users>1:o.data=o.data.copy()
# import bmesh
# bm=bmesh.new();bm.from_mesh(o.data);bm.faces.ensure_lookup_table()
# target_faces=[bm.faces[i] for i in result['face_indices']]
# bmesh.ops.delete(bm,geom=target_faces,context='FACES_ONLY')
# bm.to_mesh(o.data);bm.free();o.data.update()
# Do not delete any bounding-box-only matches, pooled neighboring city, or unknown overlap.
