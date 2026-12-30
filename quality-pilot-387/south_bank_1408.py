"""Appearance study using fixed strips of private 4236 for the south cluster."""
import bpy
import runpy
from pathlib import Path

# Source bounds top left, top right, bottom left, bottom right in a local
# crop. Associations are visual proxies, not surveyed building identities.
BANDS={
    '964405395':(21,62,351,72,114,795),
    '964405399':(110,208,395,165,258,797),
    '964405390':(231,280,451,269,339,794),
    '961322843':(315,370,517,354,405,795),
    '961322860':(417,442,590,451,478,780),
    '961322844':(603,654,601,629,665,779),
}


def apply(frame):
    module=runpy.run_path(str(Path(__file__).with_name('aurora_1406.py')))
    mat=module['material'](frame)
    mat.name='Southern bank residential glazing'
    scale=next(n for n in mat.node_tree.nodes if n.type=='VECT_MATH')
    scale.inputs[1].default_value=(1.34,1.08,.94)
    for uid,(l,r,y,L,R,Y) in BANDS.items():
        obj=bpy.context.scene.objects['solid east context '+uid]
        mesh=obj.data=obj.data.copy()
        mesh.materials[0]=bpy.data.materials['Aurora shadow return']
        mesh.materials.append(mat)
        uv=mesh.uv_layers.new(name='IFC Surface')
        points=[obj.matrix_world@v.co for v in mesh.vertices]
        angles=[-(p.y+208)/(p.x-52.4) for p in points]
        left,right=min(angles),max(angles)
        bottom,top=min(p.z for p in points),max(p.z for p in points)
        assert top-bottom>45 and right-left>.005
        mapped=0
        for face in mesh.polygons:
            if abs(face.normal.z)>.01 or len(face.vertices)!=4:
                continue
            face.material_index=1
            mapped+=1
            for loop,k in zip(face.loop_indices,face.vertices):
                t=(angles[k]-left)/(right-left)
                h=(points[k].z-bottom)/(top-bottom)
                x=h*(l+t*(r-l))+(1-h)*(L+t*(R-L))
                uv.data[loop].uv=((4580+x)/5712,1-(2040+h*y+(1-h)*Y)/4284)
        assert mapped>=4
        print('southern walls',uid,mapped,flush=True)
        mesh.update()
