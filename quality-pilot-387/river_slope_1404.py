"""Private CP1401 sector. Filter small wave slopes with viewing distance."""
from pathlib import Path
import runpy
import sys


def apply(scene):
    river=scene.objects['extended physical Huangpu water']
    river.active_material=river.active_material.copy()
    tree=river.active_material.node_tree
    nodes=tree.nodes
    link=tree.links.new
    def add(kind,x,y):
        node=nodes.new('ShaderNode'+kind)
        node.location=x,y
        return node

    # Metre-space coordinates keep wave crests anchored during translation.
    point=add('NewGeometry',-1800,-1000).outputs['Position']
    distance=add('CameraData',-1800,-1250).outputs['View Distance']
    def band(y,scale,height,near,far,tail):
        coord=add('VectorMath',-1530,y)
        coord.operation='MULTIPLY'
        coord.inputs[1].default_value=scale
        link(point,coord.inputs[0])
        noise=add('TexNoise',-1290,y)
        link(coord.outputs[0],noise.inputs['Vector'])
        noise.inputs['Scale'].default_value=1
        noise.inputs['Detail'].default_value=1.2
        noise.inputs['Roughness'].default_value=.43
        fade=add('MapRange',-1290,y-400)
        fade.interpolation_type='SMOOTHERSTEP'
        link(distance,fade.inputs[0])
        for i,value in enumerate((near,far,1.,tail),1):
            fade.inputs[i].default_value=value
        bump=add('Bump',-980,y)
        link(noise.outputs['Fac'],bump.inputs['Height'])
        link(fade.outputs[0],bump.inputs['Strength'])
        bump.inputs['Distance'].default_value=height
        return bump

    broad=band(-1000,(.72,.135,1),.064,65,430,.32)
    short=band(-1750,(3.8,1.05,1),.009,12,100,0)
    link(broad.outputs[0],short.inputs['Normal'])
    bsdf=nodes['Principled BSDF']
    link(short.outputs[0],bsdf.inputs['Normal'])
    # Transfer unresolved slopes into a wider reflection lobe at distance.
    gloss=add('MapRange',-720,-1210)
    link(distance,gloss.inputs[0])
    for i,value in enumerate((20,350,.095,.16),1):
        gloss.inputs[i].default_value=value
    link(gloss.outputs[0],bsdf.inputs['Roughness'])


if __name__=='__main__':
    frame,dest,samples,*indices=sys.argv[sys.argv.index('--')+1:]
    dest=Path(dest).resolve()
    dest.mkdir(exist_ok=False)
    rail=runpy.run_path(str(Path(__file__).with_name('rail_detail_1403.py')))
    driver=rail['stage']('walk_eye_1401')
    s=driver['prepare'](Path(frame).resolve())
    track=driver['stations'](s)
    rail['apply'](s)
    apply(s)
    s.cycles.samples=int(samples)
    for i in map(int,indices):
        driver['render'](s,track[i],dest/f'eye{i}.png')
