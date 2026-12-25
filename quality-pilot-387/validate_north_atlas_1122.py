"""Fail early on incorrect atlas report/texture paths before Blender starts.

Run from any working directory: python validate_north_atlas_1122.py 1118
(or 1121). Inputs are owner-only recovered artifacts. Logs aggregate counts,
not photographs, private camera coordinates or paths to individual photos.
"""
import argparse,json,math
from pathlib import Path
from PIL import Image

def load(path):
    return json.loads(path.read_text())

def preflight(root, version):
    joint=root/'north-context-1016'/'joint-bank-1091'
    atlas=joint/f'facade-atlas-{version}'
    report=load(atlas/f'report-{version}-private.json')
    G=load(joint.parent/'actual-north-context-1029-private.json')
    C=load(joint/'geometry-1091-private.json')
    rows=report['faces']
    assert len(rows)==report['qualifiedFaces'] and len(rows)>0
    assert len({(q['objectId'],q['face']) for q in rows})==len(rows)
    names=set(); total=0; new=0; geometries=0
    for q in rows:
        i=int(q['objectId']); fi=int(q['face'])
        obj=C.get(str(i),G[i]); verts=obj['V']; faces=obj['F']
        ids=[int(k) for k in faces[fi]]; assert len(ids)==4
        assert sorted(ids)==sorted(q['vertexIndices'])
        corners=q['cornersWorld']
        assert len(corners)==4 and all(len(v)==3 and all(math.isfinite(a) for a in v) for v in corners)
        nearest=[min(ids,key=lambda k:sum((verts[k][j]-v[j])**2 for j in range(3))) for v in corners]
        assert sorted(nearest)==sorted(ids)
        assert all(math.dist(verts[k],v)<1e-3 for k,v in zip(nearest,corners))
        geometries+=1
        W,H=q['shape'][1],q['shape'][0]
        name=q['texture']; assert Path(name).name==name and name.endswith(f'-{version}-rgba-private.png')
        assert name not in names; names.add(name)
        with Image.open(atlas/name) as im:
            assert im.size==(W,H) and im.mode=='RGBA' and im.format=='PNG'
            im.verify()
        n=q['denseQualifiedTexels'];k=q['densePreviouslyLowAlphaTexels']
        assert 0<=k<=n<=W*H
        total+=n;new+=k
    assert total==report['denseQualifiedTexels']
    assert new==report['densePreviouslyLowAlphaTexels']
    return {'atlasVersion':version,'faceCount':len(rows),'matchedCorrectedQuadGeometry':geometries,
            'validRGBAImages':len(names),'denseQualifiedTexels':total,'newLowAlphaTexels':new,
            'limits':'Structural asset check only, not rendered visual validation or source-accuracy claim.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('version',choices=['1118','1121'])
    args=parser.parse_args()
    print(json.dumps(preflight(Path(__file__).resolve().parent,args.version),indent=2))
