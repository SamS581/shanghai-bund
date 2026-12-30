"""Bounded public Overture acquisition. No private input or coordinates."""
from pathlib import Path
import pyarrow.parquet as pq
import concurrent.futures as cf
import urllib.request, struct, json, os, sys, time
P=Path(__file__).resolve().parent
B=(121.482,31.239,121.528,31.267)
RELEASE='2026-12-16.0'
def overlap(b):
    return b['xmin']<B[2] and b['xmax']>B[0] and b['ymin']<B[3] and b['ymax']>B[1]
def part(item):
    a=item['assets']['azure']; url=a['href']; size=a['file:size']
    role=item['collection']; n=url.split('/')[-1].split('-')[1]
    name=f'overture-{role}-{n}'
    dst=P/(name+'-public-wkb.json')
    if dst.exists(): return print('existing',dst)
    def get_range(a,b):
        r=f'bytes={a}-{b}'
        for retry in range(3):
            try:
                req=urllib.request.Request(url,headers={'Range':r,'x-ms-range':r})
                with urllib.request.urlopen(req,timeout=60) as resp:
                    assert resp.status==206 and resp.headers['Content-Range']==f'bytes {a}-{b}/{size}'
                    data=resp.read(b-a+2)
                    assert len(data)==b-a+1
                return a,data
            except Exception:
                if retry==2: raise
                time.sleep(2**retry)
    _,tail=get_range(size-8,size-1); assert tail[-4:]==b'PAR1'
    footerlen=struct.unpack('<I',tail[:4])[0]
    start=size-8-footerlen
    _,footer=get_range(start,size-1)
    tmp=P/(name+'.sparse')
    with tmp.open('wb') as f:
        f.write(b'PAR1'); f.seek(start); f.write(footer)
    pf=pq.ParquetFile(tmp)
    chosen={'id','geometry','bbox','sources','subtype','class','names'}
    chosen|={'height','num_floors','roof_shape','has_parts'} if role=='building' else {'is_intermittent','level'} if role=='water' else {'subclass'} if role=='segment' else set()
    chosen=sorted(chosen & set(pf.schema_arrow.names))
    rg=[]; ranges=[]
    for i in range(pf.metadata.num_row_groups):
        g=pf.metadata.row_group(i)
        cs=[g.column(j) for j in range(g.num_columns)]
        d={c.path_in_schema:c.statistics for c in cs}
        limits={k:d['bbox.'+k] for k in ['xmin','ymin','xmax','ymax']}
        if not all(s and s.has_min_max for s in limits.values()): raise RuntimeError('Missing spatial stats')
        if not overlap({'xmin':limits['xmin'].min,'ymin':limits['ymin'].min,'xmax':limits['xmax'].max,'ymax':limits['ymax'].max}): continue
        rg.append(i)
        for c in cs:
            if c.path_in_schema.split('.')[0] not in chosen: continue
            a0=min(x for x in [c.dictionary_page_offset,c.data_page_offset] if x is not None and x>0)
            b0=a0+c.total_compressed_size-1
            ranges.append((a0,b0))
    merged=[]
    for a0,b0 in sorted(ranges):
        if merged and a0<=merged[-1][1]+262144: merged[-1]=(merged[-1][0],max(b0,merged[-1][1]))
        else: merged.append((a0,b0))
    total=sum(b-a+1 for a,b in merged); assert total<=64*1024**2
    print(role,n,rg,len(merged),total,'bytes',flush=True)
    with tmp.open('r+b') as f,cf.ThreadPoolExecutor(max_workers=3) as ex:
        for a,data in ex.map(lambda t:get_range(*t),merged):
            f.seek(a);f.write(data)
    pf.close()
    pf=pq.ParquetFile(tmp)
    rows=[]
    for i in rg:
        for row in pf.read_row_group(i,columns=chosen).to_pylist():
            if overlap(row['bbox']):
                row['geometry']=row['geometry'].hex(); rows.append(row)
    result=dict(release=RELEASE,source_url=url,total_file_bytes=size,bbox=B,row_groups=rg,downloaded_chunk_bytes=total,footer_bytes=len(footer),columns=chosen,features=rows)
    dst.write_text(json.dumps(result,separators=(',',':'),default=str))
    tmp.unlink()
    print(role,n,len(rows),'features',flush=True)
if __name__=='__main__':
    rows=[r for r in pq.read_table(P/'collections.parquet').to_pylist() if r['collection'] in ('building','water','land','segment') and overlap(r['bbox'])]
    (P/'overture-stac-bounded-items.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='geometry'} for r in rows],default=str))
    for item in rows:
        if len(sys.argv)==1 or item['collection'] in sys.argv[1:]: part(item)
