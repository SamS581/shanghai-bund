"""Reversible visual night trial. Reduce localized clipping and excessive
hard-shadow contrast caused by the reconstructed near-fixture illumination.
No fixture geometry, inferred light position, sky, or architectural material
changes; light intensities and source dimensions are appearance parameters,
not physical photometric measurements."""
import bpy

def build():
    out=[]
    for o in bpy.context.scene.objects:
        if o.type!='LIGHT' or o.hide_render or o.data.type!='AREA': continue
        if not (o.name.startswith('2004 source-confirmed streetlight') or o.name.startswith('2004 source-reassociated lantern') or o.name.startswith('2004 forward lantern')): continue
        d=o.data; old=(d.energy,d.size,d.size_y); d.energy*=.58; d.size=max(.65,d.size);d.size_y=max(.65,d.size_y)
        out.append(dict(name=o.name,energyScale=.58,priorSize=old[1],size=d.size,priorSizeY=old[2],sizeY=d.size_y))
    assert len(out)>=4,len(out)
    return dict(lightCount=len(out),lights=out,geometryChanged=False,limits='Visual-only fixture softening; no claim of surveyed photometry.')
