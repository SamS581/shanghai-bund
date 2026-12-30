"""Private CP959 sector. Rectify the Aurora curtain wall on the mapped arc."""
from pathlib import Path
import runpy
import bpy


def material(frame):
    image=bpy.data.images.load(str(frame),check_existing=True)
    assert tuple(image.size)==(5712,4284)
    finish=runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish']
    return finish(image)


def map_wall(mesh,indices,edges,mat):
    assert len(edges)==len(indices)+1
    layer=mesh.uv_layers.get('IFC Surface') or mesh.uv_layers.new(name='IFC Surface')
    mesh.materials.append(mat)
    for j,index in enumerate(indices):
        face=mesh.polygons[index]
        z=[mesh.vertices[k].co.z for k in face.vertices]
        assert len(z)==4 and z[0]==z[1]<z[2]==z[3]
        face.material_index=len(mesh.materials)-1
        for loop,k,level in zip(face.loop_indices,(j,j+1,j+1,j),(1,1,0,0)):
            x,y=edges[k][level]
            layer.data[loop].uv=((3970+x)/5712,1-(2020+y)/4284)
    mesh.update()


def apply(frame):
    obj=bpy.context.scene.objects['solid east context 164970992']
    mesh=obj.data=obj.data.copy()
    assert len(mesh.polygons)==26
    mat=material(frame)
    mat.name='Aurora curved gold glass'
    # Clockwise from the bright edge. Inset the source to exclude sky,
    # trees and the adjacent darker tower. Keep drift in both endpoints.
    angles=[]
    for f in mesh.polygons[:8]:
        p=obj.matrix_world@mesh.vertices[f.vertices[0]].co
        angles.append(-(p.y+208)/(p.x-52.4))
    assert all(a>b for a,b in zip(angles,angles[1:]))
    edges=[]
    for angle in angles:
        t=(angle-angles[-1])/(angles[0]-angles[-1])
        edges.append(((252+227*t,99+9*(1-t)**2+5*t**3),
                      (339+217*t,805-6*t)))
    map_wall(mesh,list(range(7)),edges,mat)
    backing=bpy.data.materials.new('Aurora shadow return')
    backing.use_nodes=True
    backing.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.105,.125,.146,1)
    mesh.materials[0]=backing
