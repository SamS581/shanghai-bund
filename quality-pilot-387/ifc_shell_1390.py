"""Experimental CP959 upper-facade materials. Use the private native-size
daylight frame, never distribute the packed output. Shells remain unchanged.
"""
import bpy
import bmesh

# Ordered side indices and shared vertical seams in two source windows.
# Coordinates are top left pixel x,y and horizontal drift per 1000 image rows.
WALLS = {
    '164968674': (4, 2990, [(45,90,16),(70,74,27),(210,48,128),(234,65,112)]),
    '423304682': (5, 2750, [(43,90,6),(72,86,10),(136,86,73),
                             (204,112,18),(228,143,54),(230,145,54)])
}


def finish(image):
    mat = bpy.data.materials.new('IFC photographic upper glass trial')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    uv = nodes.new('ShaderNodeUVMap')
    uv.uv_map = 'IFC Surface'
    tex = nodes.new('ShaderNodeTexImage')
    tex.image = image
    link(uv.outputs[0], tex.inputs[0])
    # Cool daylight observation under a warmer dusk sky. Appearance trial only.
    scale = nodes.new('ShaderNodeVectorMath')
    scale.operation = 'MULTIPLY'
    scale.inputs[1].default_value = (1.95,1.26,1.05)
    link(tex.outputs[0], scale.inputs[0])
    glass = nodes.get('Principled BSDF')
    link(scale.outputs[0], glass.inputs['Base Color'])
    link(scale.outputs[0], glass.inputs['Emission Color'])
    glass.inputs['Emission Strength'].default_value = .08
    glass.inputs['Roughness'].default_value = .32
    glass.inputs['Metallic'].default_value = .18
    emit = nodes.new('ShaderNodeEmission')
    link(scale.outputs[0],emit.inputs[0])
    mix = nodes.new('ShaderNodeMixShader')
    mix.inputs[0].default_value = .13
    link(emit.outputs[0],mix.inputs[1])
    link(glass.outputs[0],mix.inputs[2])
    link(mix.outputs[0],nodes.get('Material Output').inputs[0])
    return mat


def apply(source):
    scene = bpy.context.scene
    image = bpy.data.images.load(source, check_existing=True)
    assert tuple(image.size) == (5712,4284)
    legacy = scene.objects['measured eastFacadeLandmarks']
    assert len(legacy.data.polygons) == 3612
    bm = bmesh.new()
    bm.from_mesh(legacy.data)
    removed = []
    for face in bm.faces:
        x,y,z = legacy.matrix_world @ face.calc_center_median()
        if (985 < x < 1030 and -150 < y < -100) or (1070 < x < 1110 and -70 < y < -25):
            removed.append(face)
    assert len(removed) == 1726
    bmesh.ops.delete(bm, geom=removed, context='FACES')
    legacy.data = legacy.data.copy()
    bm.to_mesh(legacy.data)
    bm.free()
    legacy.data.update()
    mat = finish(image)
    for uid,(first, left, seams) in WALLS.items():
        tower = scene.objects['solid east context '+uid]
        tower.data = mesh = tower.data.copy()
        sides = len(mesh.polygons)-1
        assert sides in (8,9) and len(mesh.vertices)==sides*5
        uv = mesh.uv_layers.new(name='IFC Surface')
        mesh.materials.append(mat)
        for j in range(len(seams)-1):
            face = mesh.polygons[(first+j)%sides]
            assert len(face.loop_indices)==4
            face.material_index = len(mesh.materials)-1
            for loop,k,bottom in zip(face.loop_indices,(j,j+1,j+1,j),(1,1,0,0)):
                x,y,drift = seams[k]
                # Keep each floor level, excluding background above the sloping roof.
                if uid == '164968674':
                    upper = 92 if j == 0 else 71
                else:
                    upper = 115 if j < 3 else 151
                row = 572 if bottom else upper
                u = (left + x + drift*(row-y)/1000)/5712
                uv.data[loop].uv = (u,1-(1950+row)/4284)
        mesh.update()
