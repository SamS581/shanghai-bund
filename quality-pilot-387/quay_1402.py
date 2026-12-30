"""Private CP959 local alignment candidate. Keep both stone piers and
every station outside the 30 m feather interval in place."""
from pathlib import Path
import runpy
import sys
import bpy
import numpy as np


def weight(y):
    a = min(1.,max(0.,min((-y-188)/6,(y+218)/6)))
    return a*a*(3-2*a)


def apply(scene,thin=False):
    def midpoint(name):
        o=scene.objects[name]
        return np.mean([tuple(o.matrix_world @ v.co) for v in o.data.vertices],0)
    p,q = (midpoint('measured granite pier'+s) for s in ('','.001'))
    slope=(q[0]-p[0])/(q[1]-p[1])
    assert -.35<slope<-.27
    def axis(y):
        return p[0]+slope*(y-p[1])
    def capz(y):
        return -.731+.00165*(y+197)
    def mesh(name):
        o=scene.objects[name]
        assert np.allclose(np.array(o.matrix_world),np.eye(4))
        o.data=o.data.copy()
        return o.data

    def tube(name,n,offset,drop,scale=1.):
        m=mesh(name)
        points=np.array([v.co[:] for v in m.vertices]).reshape(-1,n,3)
        assert len(points)==1102
        old=points.mean(1)
        for group,center in zip(points,old):
            y=center[1]
            w=weight(y)
            if not w:
                continue
            target=np.array([axis(y)+offset,y,capz(y)-drop])
            group += w*((target-center)+(group-center)*(scale-1))
        m.vertices.foreach_set('co',points.astype(np.float32).ravel())
        m.update()
        inner=(old[:,1]>=-212)&(old[:,1]<=-194)
        for data in [old,points.mean(1)]:
            line=data[inner,:2]
            residual=line[:,0]-axis(line[:,1])-offset
            print(name,'station count',len(line),'rms',round(np.sqrt(np.mean(residual**2)),5),
                  'max',round(max(abs(residual)),5),flush=True)

    tube('solid continuous rail cap',8,-.35,0)
    for i in range(8):
        drop=.774-.089*i
        tube('steel tension wire '+str(i),6,-.35+.35*drop/1.02,drop,.48 if thin else 1.)
    for o in list(scene.objects):
        if not o.name.startswith('leaning steel post'):
            continue
        if not weight(midpoint(o.name)[1]):
            continue
        m=mesh(o.name)
        assert len(m.vertices)==16
        points=np.array([v.co[:]for v in m.vertices]).reshape(2,8,3)
        for end,group in enumerate(points):
            center=group.mean(0)
            y=center[1]
            drop=.015 if end else 1.02
            group+=weight(y)*(np.array([axis(y)-.35+.35*drop/1.02,y,capz(y)-drop])-center)
        m.vertices.foreach_set('co',points.astype(np.float32).ravel())
        m.update()

    # Lock adjoining edge to the same horizontal trace. Keep the landward
    # edge of the paving, water datum, stone heights and material UVs intact.
    for name,n in [('continuous physical seawall',2),
                   ('continuous photo-guided stone river rail curb',4),
                   ('photographic paving band tile-10',2)]:
        m=mesh(name)
        pts=np.array([v.co[:]for v in m.vertices]).reshape(-1,n,3)
        for group in pts:
            if name.startswith('photographic'):
                edge=group[np.argmax(group[:,0])]
                edge[0]+=weight(edge[1])*(axis(edge[1])-edge[0])
            else:
                y=group[:,1].mean()
                group[:,0]+=weight(y)*(axis(y)-group[:,0].mean())
        m.vertices.foreach_set('co',pts.astype(np.float32).ravel())
        m.update()


if __name__=='__main__':
    driver=runpy.run_path(str(Path(__file__).with_name('walk_eye_1401.py')))
    frame,dest=[Path(x).resolve() for x in sys.argv[sys.argv.index('--')+1:]]
    dest.mkdir(exist_ok=False)
    s=driver['prepare'](frame)
    track=driver['stations'](s)
    apply(s)
    new=driver['stations'](s)
    print('max eye change',max((a-b).length for a,b in zip(track,new)),flush=True)
    for i in (0,48):
        driver['render'](s,track[i],dest/f'eye{i}.png')
