"""CP959 local substitute for misregistered context projections.
Bays are inferred in metres. No observed interiors or lit windows are claimed.
"""
import bpy
from mathutils import Vector

# ID, bay width, floor pitch, glazing tint
BLOCKS = [
    ('164971470', 1.55, 4.05, (.101,.14,.185)),
    ('165166855', 2.25, 3.8, (.12,.128,.145)),
    ('165166856', 1.6, 3.9, (.082,.112,.129)),
    ('165166858', 2.0, 3.7, (.124,.139,.145)),
    ('165166871', 2.0, 3.7, (.092,.116,.132)),
]


def glazing(name, tint, rib=.075):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes = m.node_tree.nodes
    link = m.node_tree.links.new
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'Bays'
    split = nodes.new('ShaderNodeSeparateXYZ')
    link(uv.outputs[0],split.inputs[0])

    def calc(op,a,b=0.0):
        n = nodes.new('ShaderNodeMath')
        n.operation = op
        for i,v in enumerate((a,b)):
            if isinstance(v,float):
                n.inputs[i].default_value = v
            else:
                link(v,n.inputs[i])
        return n.outputs[0]

    u,v = split.outputs[:2]
    fin = calc('LESS_THAN',calc('FRACT',u),rib)
    sill = calc('LESS_THAN',calc('FRACT',v),.065)
    band = calc('LESS_THAN',calc('FRACT',v),.25)
    frame = calc('MAXIMUM',fin,sill)
    noise = nodes.new('ShaderNodeTexWhiteNoise')
    cell = nodes.new('ShaderNodeCombineXYZ')
    link(calc('FLOOR',u),cell.inputs[0])
    link(calc('FLOOR',v),cell.inputs[1])
    link(cell.outputs[0],noise.inputs[0])
    gain = calc('ADD',.73,calc('MULTIPLY',noise.outputs[0],.38))
    gain = calc('MULTIPLY',gain,calc('SUBTRACT',1.,calc('MULTIPLY',band,.32)))
    tint_node = nodes.new('ShaderNodeVectorMath')
    tint_node.operation = 'SCALE'
    tint_node.inputs[0].default_value = tint
    link(gain,tint_node.inputs['Scale'])
    mix = nodes.new('ShaderNodeMixRGB')
    link(frame,mix.inputs[0])
    link(tint_node.outputs[0],mix.inputs[1])
    mix.inputs[2].default_value = (.24,.233,.211,1)
    glass = nodes.get('Principled BSDF')
    link(mix.outputs[0],glass.inputs['Base Color'])
    link(mix.outputs[0],glass.inputs['Emission Color'])
    glass.inputs['Emission Strength'].default_value = .35
    glass.inputs['Metallic'].default_value = .3
    glass.inputs['Roughness'].default_value = .33
    glass.inputs['Specular IOR Level'].default_value = .16
    return m


def apply(blocks=BLOCKS):
    scene = bpy.context.scene
    for uid,width,pitch,tint in blocks:
        obj = scene.objects['solid east context '+uid]
        mesh = obj.data = obj.data.copy()
        assert not mesh.uv_layers.get('Bays')
        uv = mesh.uv_layers.new(name='Bays')
        mesh.materials.append(glazing('Dusk bays '+uid,tint))
        bottom = min(v.co.z for v in mesh.vertices)
        for face in mesh.polygons:
            if len(face.vertices)!=4 or abs(face.normal.z)>.01:
                continue
            pts = [mesh.vertices[i].co for i in face.vertices]
            length = (pts[0]-pts[1]).length
            assert abs(pts[0].z-pts[1].z)<.001
            face.material_index = len(mesh.materials)-1
            count = max(1,round(length/width))
            for loop,point,end in zip(face.loop_indices,pts,[0,1,1,0]):
                uv.data[loop].uv = (count*end,(point.z-bottom)/pitch)
        mesh.update()
