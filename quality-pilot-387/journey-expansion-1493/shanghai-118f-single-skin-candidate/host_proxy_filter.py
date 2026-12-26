"""Pure numpy helper for scoped 118F host-proxy classification.
Use only on explicitly known OLD Shanghai Tower shell or combined measured upperLandmarks.
Pass world x east,y up,z south, not Blender native axes.
No scene edits. Audit selected faces and render before deciding.
"""
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
NAV=np.load(D/'shanghai-118f-nav-candidate.npz')
C=NAV['outer_boundary'].mean(0)
Y=float(NAV['walk_floor_y'])
TOP=546.82
def select_host_faces(vertices_xyz,triangles,all_host=False):
    """Mask only triangles wholly within host-neighborhood XZ and intersecting
    118F height band. all_host=True returns broader proxy mask for controlled
    elevated-scene comparison. Other nearby towers are ~189m/203m away.
    This is not a survey; inspect world bounds for unexpected geometry first.
    """
    T=np.asarray(vertices_xyz)[np.asarray(triangles)]
    radial=np.linalg.norm(T[:,:,[0,2]]-C,axis=2)
    host=np.max(radial,axis=1)<80
    if all_host:return host
    return host & (np.max(T[:,:,1],axis=1)>=Y-.25) & (np.min(T[:,:,1],axis=1)<=TOP+.25)

def clip_triangle_to_halfspace(tri,level,keep_above):
    """Candidate polygon clipping. If preserving texture, caller must interpolate
    UVs/normals/attributes with same barycentric weights. Returns vertex positions
    and weights; call for lower and upper portions independently.
    """
    vv=np.array(tri,float); uv=np.eye(3); new=[];weights=[]
    def inside(v):return v[1]>=level if keep_above else v[1]<=level
    for i in range(3):
       j=(i-1)%3; a,b=vv[j],vv[i]; aw,bw=uv[j],uv[i]; ia,ib=inside(a),inside(b)
       if ia!=ib:
          t=(level-a[1])/(b[1]-a[1]);new.append(a+t*(b-a));weights.append(aw+t*(bw-aw))
       if ib:new.append(b);weights.append(bw)
    if len(new)<3:return np.empty((0,3)),np.empty((0,3))
    return np.asarray(new),np.asarray(weights)

if __name__=='__main__':
    # Synthetic tests for one host intersecting candidate band, one Jin Mao region,
    # host below and host above. No real scene mesh inspection claimed.
    c=np.array([C[0],Y,C[1]]); verts=np.array([c+[-2,-5,0],c+[2,8,0],c+[2,5,8],c+[0,-10,0],c+[1,-5,0],c+[1,-4,1]])
    v=np.concatenate([verts,verts+np.array([0,0,-190]),verts+np.array([0,20,0])]);f=np.array([[0,1,2],[6,7,8],[3,4,5],[12,13,14]])
    assert select_host_faces(v,f).tolist()==[True,False,False,False]
    assert select_host_faces(v,f,True).tolist()==[True,False,True,True]
    p,w=clip_triangle_to_halfspace(v[f[0]],Y-.25,False);assert len(p)==3 and np.allclose(w.sum(1),1) and np.all(p[:,1]<=Y-.25+1e-9)
    p,w=clip_triangle_to_halfspace(v[f[0]],TOP+.25,True);assert len(p)>=3 and np.allclose(w.sum(1),1) and np.all(p[:,1]>=TOP+.25-1e-9)
    print('synthetic scope and clipping tests passed')
