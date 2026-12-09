import json, numpy as np, os
SP=os.path.dirname(os.path.abspath(__file__)); D=os.environ.get('RESULTS', 'results')  # folder with the gk_rl_switch.py eval outputs
FIX=['linea','soglia','bhuman26']
def ci(d):
    rs=np.random.RandomState(1); bs=np.sort([d[rs.randint(0,len(d),len(d))].mean() for _ in range(2000)])
    return '%+.1f [%+.1f, %+.1f]'%(100*d.mean(),100*bs[50],100*bs[1949])
for keeper,tag,seed in [('riferimento','wide_%s_s20_n2000',20),('finale','finale_%s_s0',0)]:
    for c in ['none','A','B','R']:
        d=json.load(open(f'{D}/{tag%c}.json'))
        bad=set(json.load(open(f'{SP}/lob{c}_{seed}.json'))) if c in 'AR' else set()
        K=[k for k in d if int(k) not in bad]
        nl=f'{D}/nolob_{tag%c}.json'
        w=json.load(open(nl)) if os.path.exists(nl) else None
        g=lambda p,src=d: np.array([float(src[k][p]['goal']) for k in K])
        best=min(FIX,key=lambda p:g(p).mean())
        row=f'{keeper:11s} {c:4s} n={len(K)} best={best:8s} ' + ' '.join(f'{p}={100*g(p).mean():.1f}' for p in FIX+['sage'])
        row+=f' | sage {ci(g("sage")-g(best))}'
        if w: row+=f' | wide_nolob {100*g("sage_wide",w).mean():.1f} {ci(g("sage_wide",w)-g(best))}'
        for p in ('rl_ref','rl_card'):
            if p in d['0']: row+=f' | {p} {ci(g(p)-g(best))}'
        print(row)
