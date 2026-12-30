"""Optional CP1414 daytime look for the east-facing walkthrough."""
import bpy
import math
from mathutils import Vector


def apply(scene):
    world=scene.world=scene.world.copy()
    world.name='Bund late morning'
    tree=world.node_tree
    def node(t):
        return tree.nodes.new('ShaderNode'+t)
    link=tree.links.new
    def calc(op,a,b):
        n=node('Math')
        n.operation=op
        for input,value in zip(n.inputs,(a,b)):
            if isinstance(value,(int,float)):
                input.default_value=value
            else:
                link(value,input)
        return n.outputs[0]
    # World texture coordinates track the outgoing ray.
    split=node('SeparateXYZ')
    link(node('TexCoord').outputs['Generated'],split.inputs[0])
    elev=calc('MAXIMUM',0,calc('MULTIPLY',split.outputs['Z'],1))
    falloff=calc('POWER',2.71828,calc('MULTIPLY',elev,-4.7))
    sun=Vector((.49,-.74,.46)).normalized()
    dot=node('VectorMath')
    dot.operation='DOT_PRODUCT'
    link(node('TexCoord').outputs['Generated'],dot.inputs[0])
    dot.inputs[1].default_value=sun
    glow=calc('POWER',calc('MAXIMUM',dot.outputs['Value'],0),3.7)
    sky=node('MixRGB')
    link(falloff,sky.inputs[0])
    sky.inputs[1].default_value=(.042,.118,.24,1)
    sky.inputs[2].default_value=(.45,.568,.645,1)
    aureole=node('MixRGB')
    aureole.blend_type='ADD'
    link(glow,aureole.inputs[0])
    link(sky.outputs[0],aureole.inputs[1])
    aureole.inputs[2].default_value=(.69,.67,.59,1)
    for name in ('Camera sky radiance','Glossy physical sky','World illumination'):
        bg=tree.nodes[name]
        link(aureole.outputs[0],bg.inputs['Color'])
        bg.inputs['Strength'].default_value=.79 if name=='World illumination' else 1.
    key=scene.objects['Sun']
    key.data=key.data.copy()
    key.data.energy=2.35
    key.data.angle=math.radians(1.2)
    key.data.color=(1,.945,.86)
    key.rotation_euler=(-sun).to_track_quat('-Z','Y').to_euler()
    # Aerial perspective on camera and glossy paths only. Keep the
    # original surfaces on diffuse bounce and shadow rays.
    materials=set()
    for obj in scene.objects:
        if obj.type!='MESH' or obj.hide_render:
            continue
        if min((obj.matrix_world@Vector(p)).x for p in obj.bound_box)<350:
            continue
        materials.update(m for m in obj.data.materials if m and m.use_nodes)
    count=0
    for m in materials:
        tree=m.node_tree
        output=next((n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output),None)
        if not output or not output.inputs[0].is_linked:
            continue
        link=tree.links.new
        path=node('LightPath')
        weight=calc('ADD',path.outputs['Is Camera Ray'],path.outputs['Is Glossy Ray'])
        d=node('CameraData').outputs['View Distance']
        tau=calc('MULTIPLY',calc('MAXIMUM',0,calc('SUBTRACT',d,300)),-.00027)
        haze=calc('SUBTRACT',1,calc('POWER',2.71828,tau))
        light=node('Emission')
        light.inputs[0].default_value=(.272,.369,.441,1)
        mix=node('MixShader')
        link(output.inputs[0].links[0].from_socket,mix.inputs[1])
        link(light.outputs[0],mix.inputs[2])
        link(calc('MULTIPLY',weight,haze),mix.inputs[0])
        link(mix.outputs[0],output.inputs[0])
        count+=1
    print('aerial materials',count,flush=True)
