"""One launcher. Archived data stay read-only, including during full local retraining."""
from pathlib import Path
import subprocess,sys,os,time,argparse,json,hashlib
from datetime import datetime,timezone
HOME=Path(__file__).resolve().parent
TASKS=['gpu','cache','pack']

def run(args,folder):
    def step(*cmd):
        command=[sys.executable,'-B','-X','utf8','-u',*map(str,cmd)]
        print('RUN',*cmd,flush=True)
        start=time.perf_counter()
        proc=subprocess.run(command,cwd=HOME,env={**os.environ,'PYTHONNOUSERSITE':'1',
                            'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
        row={'time':datetime.now(timezone.utc).isoformat(),'argv':[str(x) for x in cmd],
             'exit':proc.returncode,'seconds':time.perf_counter()-start}
        with (folder/'checks.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(row)+'\n')
        proc.check_returncode()
        print('PASS',str(cmd[0]),round(row['seconds'],1),'seconds',flush=True)
    def stage(k,tasks=TASKS,*extra):
        paths=['--out',str(folder),'--workers',str(args.workers)]
        if args.action in ('local','pilot'):paths.extend(['--source',str(folder)])
        if args.model:paths.extend(['--model',str(args.model.resolve())])
        step('entry6.py',k,'--tasks',*tasks,*paths,*extra)
    def flat(k):
        command=['-m','src.six.nolm',k,'--out',str(folder/'nonlanguage'),'--workers',str(args.workers)]
        if args.action=='local':command.extend(['--source',str(folder)])
        step(*command)
    def compose(phase):
        command=['-m','src.six.rewrite',phase,'--out',str(folder/'composition'),'--workers',str(args.workers)]
        if args.action=='local':
            command.extend(['--source',str(folder)])
            if phase=='draw':command.extend(['--model',str(args.model.resolve())])
        step(*command)
    def distill(phase):
        command=['-m','src.six.distill',phase,'--out',str(folder/'distillation'),'--workers',str(args.workers)]
        if args.action=='local':
            command.extend(['--source',str(folder),'--examples',str(folder/'composition')])
        if phase in ('train','audit-model'):command.extend(['--model',str(args.model.resolve())])
        step(*command)
    def rollout(phase):
        command=['-m','src.six.rollout',phase,'--out',str(folder/'rollout'),'--workers',str(args.workers)]
        if args.action=='local':command.extend(['--source',str(folder),'--base',str(folder)])
        if phase=='train':command.extend(['--model',str(args.model.resolve())])
        step(*command)
    def first_error(phase):
        command=['-m','src.six.first_error',phase,'--out',str(folder/'first_error')]
        if args.action=='local': command.extend(['--base',str(folder)])
        step(*command)
    def request(phase,prefix=False):
        command=['-m','src.six.request',phase,'--out',str(folder/('prefix' if prefix else 'request')),'--workers',str(args.workers)]
        if prefix:command.append('--prefix')
        if args.action=='local':command.extend(['--source',str(folder)])
        step(*command)
    def accounting(phase):
        command=['-m','src.six.accounting',phase,'--out',str(folder/'accounting'),'--workers',str(args.workers)]
        if args.action=='local':command.extend(['--source',str(folder)])
        step(*command)
    def latency(phase):
        command=['-m','src.six.latency',phase,'--out',str(folder/'latency'),'--workers',str(args.workers)]
        if args.action=='local':command.extend(['--source',str(folder)])
        step(*command)
    def results():
        stage('report')
        gold=json.loads((HOME/'study6/analysis/results.json').read_text(encoding='utf-8'))
        now=json.loads((folder/'results.json').read_text(encoding='utf-8'))
        import math
        def compare(a,b):
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for key in a:compare(a[key],b[key])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b):compare(x,y)
            elif isinstance(a,(float,int)):
                assert math.isclose(a,b,rel_tol=5.e-10,abs_tol=5.e-10),(a,b)
            else:assert a==b,(a,b)
        compare(now,gold)
        print('Verified full-precision results.json',flush=True)
        step('meter6.py','--verify','--out',folder)
        step('evidence6.py','--verify','--out',folder/'evidence.csv')
        step('trace6.py','--out',str(folder/'rounds.html'))
        if not args.no_figures:
            step('paper6.py','--from-dir',str(folder),'--out',str(folder/'figures'))
    if args.action in ('quick','full'):
        step('preflight6.py','offline_'+args.action)
        step('audit6.py')
        step('swap6.py','--html',folder/'swaps.html')
        step('inspect6.py','--out',folder/'inspection','--workers',args.workers)
        step('case6.py','--out',folder/'inspection')
        step('-m','unittest','discover','-s','tests','-p','test_six*.py','-v')
        if args.action=='quick':
            # Re-run the complete first adaptive 10-round search in all three tasks.
            stage('replay',TASKS,'--arms','online','--end','1')
        else:
            step('-m','src.six.parity',folder)
            for s in ('audit','replay','verify-cal','verify-test','verify-ablate','verify-external',
                      'verify-predict','verify-odds','verify-rect','verify-diagnosis'):
                stage(s)
            flat('verify')
            compose('verify')
            distill('verify')
            first_error('verify')
            rollout('verify')
            latency('verify')
            accounting('verify')
            request('verify')
            request('verify',True)
        stage('verify-board',['gpu'])
        results()
        return
    step('preflight6.py','model_'+args.action,'--model',args.model.resolve(),'--check-weights')
    if args.action=='audit-model':
        # Check the complete set of accepted and rejected full-group training rounds.
        stage('diagnose')
        # This second pass regenerates each of the four 24-step updates per repeat.
        distill('audit-model')
        # Recreate all protocol 17 training paths and compare fresh tensors.
        step('-m','src.six.relearn','--model',args.model.resolve(),'--out',folder/'rollout_audit')
        return
    if args.action=='pilot':
        stage('train',['gpu'],'--arms','online','--end','1')
        stage('replay',['gpu'],'--arms','online','--end','1')
        return
    def freeze(label,folders):
        target=folder/('manifest_'+label+'.json')
        obj={}
        for path in folders:
            for f in sorted(path.rglob('complete.json')):
                obj[f.relative_to(folder).as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
        assert len(obj)
        if target.exists():
            assert all(obj[k]==v for k,v in json.loads(target.read_text()).items())
        else:target.write_text(json.dumps(obj),encoding='utf-8')
    sources=TASKS[:2]
    stage('train',sources)
    freeze('sources',[folder/t for t in sources])
    stage('draw',['pack'],'--phase','zero')
    freeze('zero',[folder/'pack'])
    stage('draw',sources)
    stage('train',['pack'])
    stage('few',['pack'])
    stage('draw',['pack'])
    stage('draw',['pack'],'--phase','few')
    freeze('draws',[folder/t for t in TASKS])
    stage('audit')
    stage('validate')
    freeze('picks',[folder/t/'validation' for t in TASKS])
    stage('predict')
    for s in ('teacher','text','odds'):stage(s)
    freeze('diagnostics',[folder/t/k for t in TASKS for k in ('predict','teacher','teacher_text','odds')])
    for s in ('confirm','ablate','external','rect','diagnose','diagnosis-test'):stage(s)
    stage('report-core')
    for phase in ('fit','blind','validate','test','report'):flat(phase)
    compose('draw')
    freeze('behavior',[folder/'composition'])
    distill('train')
    freeze('distilled',[folder/'distillation'])
    latency('test')
    accounting('measure')
    request('test')
    request('test',True)
    compose('test')
    compose('report')
    distill('test')
    distill('report')
    first_error('analyze')
    rollout('train')
    freeze('policy',[folder/'rollout'])
    rollout('test')
    rollout('report')
    if args.measure:
        stage('board-smoke',['gpu'])
        stage('board-plan',['gpu'])
        freeze('tapes',[folder/'gpu'/'hardware_plan'])
        stage('board',['gpu'])
        stage('verify-board',['gpu'])
        stage('report')

def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['quick','full','pilot','audit-model','local'])
    p.add_argument('--model',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--workers',type=int,default=7)
    p.add_argument('--measure',action='store_true')
    p.add_argument('--no-figures',action='store_true',help='Only skip paper rendering, for systems without a CJK font.')
    a=p.parse_args()
    if a.action in ('local','pilot','audit-model') and not a.model:
        p.error('A local model directory is required, no downloads are performed.')
    if a.measure and a.action!='local':p.error('Hardware measurement is only available for local mode.')
    folder=(a.out or HOME/'replay'/('six_'+a.action)).resolve()
    if folder==HOME or any(x in (folder,*folder.parents) for x in (HOME/'study6',HOME/'study5',HOME/'src',HOME/'data')):
        p.error('Choose a fresh directory outside the archive and source tree.')
    if a.workers<1:p.error('workers must be positive')
    folder.mkdir(parents=True,exist_ok=True)
    run(a,folder)
    print('Finished',a.action,folder,flush=True)
if __name__=='__main__':main()
