"""Private CP959 riverfront podium appearance study."""
from pathlib import Path
import runpy
import bpy

# Only blocks hit by the waterline and roof-gap probes. Overture prefixes
# must resolve uniquely in the sector.
BLOCKS="""448072315 160074088 160074079 160074074 964420099
ovt-866e5257 ovt-32c1d1ad 160074076 964420100 964420073 ovt-1365bdb1
964420090 ovt-5bc95ed0 1518555763 964405397 ovt-dd437da3 ovt-4ce3b66e
ovt-2e604c2b 964446762 ovt-1179cd1a ovt-23eb4ba8 ovt-7893b80d
ovt-9bd59776 ovt-b3561e3b ovt-d5d0bb0a ovt-84fdab85""".split()


def apply(frame):
    scene=bpy.context.scene
    blocks=[]
    palette=[(.065,.086,.092),(.097,.109,.118),(.108,.105,.098),(.068,.073,.081)]
    for i,uid in enumerate(BLOCKS):
        obj,=[o for o in scene.objects if o.name.startswith('solid east context '+uid)]
        height=obj.dimensions.z
        pitch=height/max(1,round(height/4.5))
        blocks.append((obj.name[19:],1.72+.28*(i%4),pitch,palette[i%4]))
    runpy.run_path(str(Path(__file__).with_name('context_glass_1396.py')))['apply'](blocks)
    # Replace projected roof fragments and add a stone coping, modelled
    # either side of the plan to tolerate reversed face winding.
    stone=bpy.data.materials.new('Pale podium coping')
    stone.use_nodes=True
    stone.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.32,.30,.275,1)
    vertices,faces=[],[]
    for uid,*_ in blocks:
        obj=scene.objects['solid east context '+uid]
        mesh=obj.data
        mesh.materials[0]=stone
        if obj.dimensions.z>50:
            continue
        for f in mesh.polygons:
            if abs(f.normal.z)>.01 or len(f.vertices)!=4:
                continue
            a,b=sorted([obj.matrix_world@mesh.vertices[k].co for k in f.vertices],
                       key=lambda p:p.z)[-2:]
            if (a-b).length<.2:
                continue
            n=(obj.matrix_world.to_3x3().inverted().transposed()@f.normal).normalized()
            k=len(vertices)
            for p in (a,b):
                for w,z in ((-.36,-.52),(.36,-.52),(.36,.08),(-.36,.08)):
                    q=p+w*n
                    q.z+=z
                    vertices.append(q)
            for j in range(4):
                t=k+(j+1)%4
                faces.append((k+j,t,t+4,k+j+4))
    mesh=bpy.data.meshes.new('South podium roof edges')
    mesh.from_pydata(vertices,[],faces)
    assert faces and not mesh.validate()
    mesh.update()
    mesh.materials.append(stone)
    scene.collection.objects.link(bpy.data.objects.new('South podium edges',mesh))
    print('coping sections',len(faces)//4,flush=True)
