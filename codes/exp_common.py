import numpy as np, json
from kg import make_graph, gen_data
def data(m,K,N,snr,seed):
    rng = np.random.default_rng(seed)
    Ws = [make_graph(m, rng) for _ in range(K)]
    X,y = gen_data(Ws,N,snr,rng)
    return rng,Ws,X,y
def emit(**kw): print(json.dumps(kw), flush=True)
