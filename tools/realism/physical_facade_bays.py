"""Source-independent physical façade panel builder.

Use externally validated footprint edges and observed opening coordinates.
No image assets or source-photo RGB are used by this mesh generator.
Aperture positions and dimensions are supplied in metres; architectural
accuracy depends on the source evidence used by the calling scene.
"""
from dataclasses import dataclass
from math import cos, sin, pi

@dataclass(frozen=True)
class Aperture:
    left: float
    right: float
    bottom: float
    top: float
    arch: bool = False
    divisions: int = 1

@dataclass
class Face:
    points: list
    material: str

def physical_bay(length, bottom, top, apertures, reveal=0.28):
    """Mesh faces in local (along-wall, outward, height) coordinates.
    Front wall is outward=0; negative outward is physical setback.
    Apertures must form one nonoverlapping row, within the wall.
    Arch tops are semicircular. Stone, glass and metallic frame are
    separate material regions. Returns actual triangles/quads/n-gons.
    """
    if length<=0 or top<=bottom or reveal<=0:
        raise ValueError("invalid bay dimensions")
    out=[]
    def face(coords, material, offset=0):
        out.append(Face([(x,offset,z) for x,z in coords],material))
    def rect(x0,x1,z0,z1,material="stone",offset=0):
        if x1>x0 and z1>z0:
            face([(x0,z0),(x1,z0),(x1,z1),(x0,z1)],material,offset)
    def side(a,b,depth,mat="stone_reveal"):
        out.append(Face([(a[0],0,a[1]),(b[0],0,b[1]),(b[0],-depth,b[1]),(a[0],-depth,a[1])],mat))
    if not apertures:
        rect(0,length,bottom,top)
        return out
    first=apertures[0]
    zlo,zhi=first.bottom,first.top
    if not bottom<=zlo<zhi<=top:
        raise ValueError("invalid opening height")
    rect(0,length,bottom,zlo);rect(0,length,zhi,top)
    prev=0.0
    for a in sorted(apertures,key=lambda a:a.left):
        x0,x1,z0,z1=a.left,a.right,a.bottom,a.top
        if not prev<=x0<x1<=length or (z0,z1)!=(zlo,zhi):
            raise ValueError("overlapping or misaligned apertures")
        rect(prev,x0,zlo,zhi)
        upper=z1
        if a.arch:
            r=(x1-x0)/2;upper=z1-r
            if upper<=z0:
                raise ValueError("arch too wide for height")
            c=(x0+x1)/2
            arc=[(c+r*cos(pi*i/16),upper+r*sin(pi*i/16)) for i in range(17)]
            face([(x0,z0),(x1,z0)]+arc,"opaque_reflective_glass",-reveal)
            for p,q in zip(arc[:-1],arc[1:]):
                face([p,q,(q[0],z1),(p[0],z1)],"stone")
                side(p,q,reveal)
        else:
            rect(x0,x1,z0,z1,"opaque_reflective_glass",-reveal)
            side((x1,z1),(x0,z1),reveal)
        side((x0,z0),(x0,upper),reveal);side((x1,upper),(x1,z0),reveal)
        side((x1,z0),(x0,z0),reveal)
        for i in range(1,max(1,a.divisions)):
            x=x0+(x1-x0)*i/a.divisions
            rect(x-.065,x+.065,z0,upper,"dark_frame",-reveal+.035)
        prev=x1
    rect(prev,length,zlo,zhi)
    return out

if __name__=="__main__":
    a=physical_bay(10,0,5,[Aperture(1,3,.3,3.8,True,2),Aperture(6,8,.3,3.8,True,2)])
    assert len(a)>30 and any(f.material=="opaque_reflective_glass" for f in a)
    assert all(-.28<=p[1]<=0 for f in a for p in f.points)
    print(f"validated {len(a)} source-independent physical faces")
