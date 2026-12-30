"""Private CP959 study of the tower immediately right of Aurora Plaza."""
from pathlib import Path
import runpy
import bpy
import bmesh


def apply(frame):
    scene=bpy.context.scene
    aurora=runpy.run_path(str(Path(__file__).with_name('aurora_1406.py')))
    legacy=scene.objects['measured eastFacadeLandmarks']
    assert len(legacy.data.polygons)==994
    # Retire only the overlapping fragment cluster above the mapped shell.
    bm=bmesh.new()
    bm.from_mesh(legacy.data)
    verts=[v for v in bm.verts if 880<(legacy.matrix_world@v.co).x<954
           and -470<(legacy.matrix_world@v.co).y<-362]
    print('corner fragment vertices',len(verts),flush=True)
    assert len(verts)==581
    region=set(verts)
    assert all(e.other_vert(v) in region for v in verts for e in v.link_edges)
    bmesh.ops.delete(bm,geom=verts,context='VERTS')
    legacy.data=legacy.data.copy()
    bm.to_mesh(legacy.data)
    bm.free()
    legacy.data.update()

    tower=scene.objects['solid east context 520990202']
    mesh=tower.data=tower.data.copy()
    assert len(mesh.vertices)==30 and len(mesh.polygons)==7
    # The legacy crown reached 171 m in scene coordinates. Reconcile
    # the shell roof with it, leaving the mapped footprint intact.
    for v in mesh.vertices:
        v.co.z=-3.4+(v.co.z+3.4)*174.4/155.4
    mat=aurora['material'](frame)
    mat.name='East corner silver glazing'
    scale=next(n for n in mat.node_tree.nodes if n.type=='VECT_MATH')
    scale.inputs[1].default_value=(1.42,1.22,1.13)
    # The front plane extends behind Aurora. Keep the obscured region
    # unlettered by adding a vertical seam where it emerges into view.
    bm=bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    wall=bm.faces[0]
    start,end=wall.verts[:2]
    first=start.co.copy()
    edges=[e for e in wall.edges if abs(e.verts[0].co.z-e.verts[1].co.z)<.01]
    assert len(edges)==2
    split=[]
    for edge in edges:
        a=min(edge.verts,key=lambda v:v.co.x)
        split.append(bmesh.utils.edge_split(edge,a,.32)[1])
    bmesh.utils.face_split(wall,*split)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    # Build UVs by vertex position so the split loop order is immaterial.
    layer=mesh.uv_layers.new(name='IFC Surface')
    mesh.materials.append(mat)
    mesh.materials[0]=bpy.data.materials['Aurora shadow return']
    count=0
    for face in mesh.polygons:
        pts=[mesh.vertices[k].co for k in face.vertices]
        if len(pts)!=4 or face.index!=4 and not any((p-first).length<.01 for p in pts):
            continue
        count+=1
        face.material_index=1
        for loop,p in zip(face.loop_indices,pts):
            base=p.z<0
            if (p.xy-first.xy).length<.02:
                x,y=(617,812) if base else (540,144)
            elif p.y<first.y:
                # The silver return spans two faces, meeting at the
                # shallow change in bearing near the logo.
                if p.y < -450:
                    x,y=(663,813) if base else (600,168)
                else:
                    x,y=(630,812) if base else (556,150)
            else:
                x,y=(567,810) if base else (490,151)
            layer.data[loop].uv=((3970+x)/5712,1-(2020+y)/4284)
    assert count==3
    mesh.update()

    glazing=runpy.run_path(str(Path(__file__).with_name('context_glass_1396.py')))
    glazing['apply']([('964405392',1.65,3.8,(.141,.163,.185)),
                      ('964405398',1.75,3.8,(.124,.143,.165))])
