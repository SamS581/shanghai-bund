"""CP959 rear facade candidate. Preserve mapped geometry and localize changes."""
import bpy
from pathlib import Path
import runpy


def apply(source):
    scene = bpy.context.scene
    image = bpy.data.images.load(source, check_existing=True)
    assert tuple(image.size) == (5712,4284)
    finish = runpy.run_path(str(Path(__file__).with_name('ifc_shell_1390.py')))['finish']
    tower = scene.objects['solid east context 448242492']
    assert len(tower.data.polygons)==42 and len(tower.data.vertices)==205
    mesh = tower.data = tower.data.copy()
    uv = mesh.uv_layers.new(name='IFC Surface')
    material = finish(image)
    material.name = 'Mirae curved glass upper trial'
    # Preserve the observed crown lettering aspect. Fold only an unlettered
    # strip down the lower, occluded portion instead of stretching signage.
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    uv_node = next(n for n in nodes if n.type == 'UVMAP')
    texture = next(n for n in nodes if n.type == 'TEX_IMAGE')
    split = nodes.new('ShaderNodeSeparateXYZ')
    link(uv_node.outputs[0],split.inputs[0])
    def math_node(op, a, b):
        node = nodes.new('ShaderNodeMath')
        node.operation = op
        for i, val in enumerate([a,b]):
            if isinstance(val,float):
                node.inputs[i].default_value = val
            else:
                link(val,node.inputs[i])
        return node.outputs[0]
    limit = 1-(2115+143)/4284
    distance = math_node('SUBTRACT',limit,split.outputs[1])
    fold = math_node('PINGPONG',distance,92/4284)
    folded = math_node('SUBTRACT',limit,fold)
    result = math_node('MAXIMUM',split.outputs[1],folded)
    combine = nodes.new('ShaderNodeCombineXYZ')
    link(split.outputs[0],combine.inputs[0])
    link(result,combine.inputs[1])
    link(combine.outputs[0],texture.inputs[0])
    mesh.materials.append(material)
    # Angular seam spacing preserves curvature at the diagnostic view.
    # Keep the unwrap fixed in object space when the camera moves.
    def bearing(i):
        p = mesh.vertices[mesh.polygons[i%41].vertices[0]].co
        return -(p.y+208)/(p.x-55.5)
    arc = [bearing(i) for i in range(30,49)]
    assert all(a < b for a,b in zip(arc,arc[1:]))
    for j in range(len(arc)-1):
        face = mesh.polygons[(30+j)%41]
        face.material_index = len(mesh.materials)-1
        for loop,k,base in zip(face.loop_indices,(j,j+1,j+1,j),(1,1,0,0)):
            t = (arc[k]-arc[0])/(arc[-1]-arc[0])
            x = 36 + 230*t + 19*base
            y = 680 if base else 43+26*(1-t)**3+8*t**4
            uv.data[loop].uv = ((3680+x)/5712,1-(2115+y)/4284)
    mesh.update()

    # Adjacent uncertain infill: suppress unrelated projected fragments with
    # neutral vertical glazing sampled from an unlettered band of the wing.
    filler = scene.objects['solid east context ovt-2fafa651-04d7-4699-a814-ad6885fe877f']
    assert len(filler.data.polygons)==7
    mesh = filler.data = filler.data.copy()
    uv = mesh.uv_layers.new(name='IFC Surface')
    mesh.materials.append(finish(image))
    for face in list(mesh.polygons)[:6]:
        face.material_index = len(mesh.materials)-1
        length = (mesh.vertices[face.vertices[0]].co-mesh.vertices[face.vertices[1]].co).length
        for loop,end,base in zip(face.loop_indices,(0,1,1,0),(1,1,0,0)):
            uv.data[loop].uv = ((3070+446+min(length*3,68)*end+13*base)/5712,
                                1-(2160+134+225*base)/4284)
    mesh.update()
