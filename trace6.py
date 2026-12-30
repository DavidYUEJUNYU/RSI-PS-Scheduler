"""Build a standalone, read-only, Chinese-language reader for the online training grids."""
from pathlib import Path
import json,hashlib,gzip,argparse
from src.six import splits as cfg
from src.six.io import read,sha,arrays
from src.six.experiment import is_complete
from src.six.bench import utility
from src.six.evidence import choose
import numpy as np

def one(x):
    rows=[]
    for q in x['history']:
        mat=np.asarray(q['stats'])
        assert list(choose(mat))==q['selected']
        value=utility(mat)
        # Two independent input panels, no thresholding or truncating the input measurements.
        small=np.stack([mat[...,0],value,mat[...,2],mat[...,3],mat[...,5]],-1)
        cells=small.transpose(1,2,0,3).reshape(-1,2,5)
        validation=[]
        for gap,a,b,c,d,role in q['evidence']['cross']:
            validation.append([a,b,c,d,role,gap])
        rows.append(dict(grid=q['grid'],pick=q['selected'],pair=q['train'],cross=validation,
                  cells=cells.tolist(),seed=q['code_seed'],prediction=q['idea']['raw'].strip(),
                  field=q['idea']['field'],before=q['before'],after=q['after'],norm=q['gradient']['norm'],
                  lr=q['gradient']['lr'],change=q['parent']!=q['child']))
    return dict(panels=x['panels'],seed=x['seed'],rows=rows)

def build(root,out,tasks):
    data={}
    for t in tasks:
        records=[]
        for i in range(cfg.REPS):
            f=cfg.folders(root,t,i)/'online'
            assert is_complete(f)
            path=f/'history.json.gz'
            z=one(read(path))
            held=Path(root)/t/'diagnosis_test'
            assert is_complete(held)
            saved=held/f'r{i:02}.npz'
            raw=arrays(saved)
            check=read(Path(root)/t/'diagnosis'/f'r{i:02}'/'diagnosis.json.gz')
            assert check['source']==sha(path) and len(check['rounds'])==len(z['rows'])
            for j,(row,q) in enumerate(zip(z['rows'],check['rounds'])):
                assert q['step']==j+1 and q['official']==row['after']
                row['audit']=raw['replay'][j,:,:,:2].transpose(1,0,2).tolist()
                row['verified']=bool(q['exact_update'] and q['tokens_equal'] and q['exact_codes']==12)
                row['error']=q['weight_max_error']
            z['held']=raw['seeds'].tolist()
            z['sha']=sha(path)
            z['record']=sha(saved)
            records.append(z)
        print(t,len(records),sum(len(a['rows']) for a in records),flush=True)
        data[t]=records
    text=(cfg.ROOT/'src/six/trace.html').read_text(encoding='utf-8')
    # No generated text is interpreted as markup or used to construct a URL.
    block=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    block=block.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    assert text.count('@@DATA@@')==1
    out=Path(out);out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(text.replace('@@DATA@@',block).encode('utf-8'))
    print('Saved',out,out.stat().st_size,sha(out),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=cfg.ARCHIVE)
    p.add_argument('--out',type=Path,default=Path('replay/six/rounds.html'))
    p.add_argument('--tasks',nargs='+',choices=cfg.TASKS,default=cfg.TASKS)
    a=p.parse_args()
    build(a.source,a.out,a.tasks)
