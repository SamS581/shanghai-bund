"""Private CP1414. Correct the museum frontage and the east quay overlap."""
from pathlib import Path
import runpy
import bpy
import numpy as np


def apply(scene):
    stage=lambda n:runpy.run_path(str(Path(__file__).with_name(n+'.py')))
    mapper=stage('luminaries_1416')
    pearl=stage('pearl_1415')
    museum=scene.objects['solid east context 803292747']
    assert len(museum.data.polygons)==17
    mat=pearl['photo'](scene)
    mat.name='Museum framed river window'
    x,y,z=mapper['points'](museum).T
    t=np.clip((87.8-y)/54.5,0,1)
    h=(z-z.min())/np.ptp(z)
    u=278+445*t
    v=367-179*h-11*t
    mapper['assign'](museum,np.ones(len(x),dtype=bool),
                     np.column_stack(((2110+u)/5712,1-(2580+v)/4284)),mat)
    m=museum.data
    m.materials.append(pearl['finish']('Museum pale stone',(.32,.33,.31)))
    for f in m.polygons:
        if f.index!=0:
            f.material_index=len(m.materials)-1
    m.update()
    # Return the arched window strip to the conference building.
    hall=scene.objects['solid east context 40778072']
    m=hall.data
    m.materials.append(bpy.data.materials['Northern bank observed surfaces'])
    uv=m.uv_layers.new(name='IFC Surface')
    west=list(m.polygons[21:25])
    lengths=[(m.vertices[f.vertices[0]].co-m.vertices[f.vertices[1]].co).length for f in west]
    start=0
    for f,width in zip(west,lengths):
        f.material_index=len(m.materials)-1
        for loop,dx,top in zip(f.loop_indices,(0,width,width,0),(0,0,1,1)):
            a=(start+dx)/sum(lengths)
            uv.data[loop].uv=((510+2*(333+225*a))/5712,1-(2100+2*(398-74*top))/4284)
        start+=width
    m.update()
    # CP1412's new profile coincided with the original retaining face.
    # Stand the cladding 8 cm proud of the substrate.
    edge=scene.objects['East promenade retaining edge']
    original=scene.objects['actual far east retaining shoreline']
    assert len(edge.data.vertices)==370*13 and len(original.data.vertices)==2584
    for i in range(370):
        row=edge.data.vertices[i*13:i*13+3]
        assert all(abs(v.co.x-row[0].co.x)<.001 for v in row)
        for v in row:
            v.co.x-=.08
    edge.data.update()
    # Residual isolated colour fragments identified by camera ray casts.
    stage('context_glass_1396')['apply']([
        ('520990197',1.45,3.98,(.10,.136,.16)),
        ('ovt-98ac8459-19dd-4183-841a-e46a8adc43c9',2.45,4.1,(.105,.108,.103)),
        ('ovt-28929817-000a-4ba2-99d2-7b21ec4b2941',2.2,4.2,(.11,.105,.10))])
