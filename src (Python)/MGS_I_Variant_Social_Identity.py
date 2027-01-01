"""MGS I Variant: Social Identity, version 1.1.0 (Sotnik et al. 2023, JASSS 26(3) 10).

Two models: simulate_social_identity_model, and simulate_base_model, which is the "new base
model" that the article compares it against. Both are faster, corrected versions of the
article's code, social_identity/simulate.py and mgs/simulate.py (use_groups=True) in
https://github.com/Multilevel-Group-Selection/MGS-I-Project-Social-Identity-Analysis-2022
Plots and animations are not included. Needs numpy and numba.

    from MGS_I_Variant_Social_Identity import simulate_social_identity_model
    percent, s1, s2, s3, s4 = simulate_social_identity_model(
        length=15, density=0.3, initial_percent=0.3, pressure=6, synergy=8,
        use_strong_commitment=True, tick_max=1000, seed=1)

The returned values have the same layout as in the original functions. s1 to s4 count, per
iteration, the agents in Situations 1 to 4 (key 0: non-contributors, key 1: contributors).

By default the fixes below are on. Pass as_published=True to get the original rules, which
gave the same run as the original code, iteration by iteration, in all 420 paired runs.

Social identity model
  fix_lone    a lone contributor withstands pressure with its own effort only
  fix_focal   an agent that keeps its behavior in its own group casts a vote for it
  pair_votes  pairs count as one of an agent's groups (article, paragraph 3.23)
New base model
  fix_pairs   an agent with one neighbor is in a pair, not alone
Both
  tolerance   added to pressure, so that rounding does not decide exact ties

The effort is fixed at 1, as in the article.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def _seed(s): np.random.seed(s)

@njit(cache=True)
def table(N):
    nb = np.empty((N*N, 9), np.int64)
    for r in range(N):
        for c in range(N):
            k = 0
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    nb[r*N+c, k] = ((r+i) % N)*N + (c+j) % N; k += 1
    return nb

@njit(cache=True)
def fy(a, n):
    for i in range(n-1, 0, -1):
        j = int(np.random.random()*(i+1)); t = a[i]; a[i] = a[j]; a[j] = t

@njit(cache=True)
def land(N, density, init):
    S = N*N; pop = round(density*S); p = np.arange(S)
    for i in range(pop):
        j = i+int(np.random.random()*(S-i)); t = p[i]; p[i] = p[j]; p[j] = t
    f = np.full(S, -1, np.int64); c0 = round(init*pop)
    for i in range(pop): f[p[i]] = 1 if i < c0 else 0
    return f, pop

@njit(cache=True)
def agents(f, out):
    n = 0
    for i in range(f.size):
        if f[i] != -1: out[n] = i; n += 1
    return n

@njit(cache=True)
def count(f, nb, p):
    n = 0; k = 0
    for q in nb[p]:
        v = f[q]
        if v != -1: n += 1; k += v
    return n, k

@njit(cache=True)
def move(f, N, p, buf, euclid):
    row = p//N; col = p % N
    if euclid:
        best = 10**9; m = 0
        h = N//2
        for off in range(1, h+1):
            if off*off > best: break
            for i in range(-off, off+1):
                for j in range(-off, off+1):
                    if max(abs(i), abs(j)) != off: continue
                    d = i*i+j*j
                    if d > best: continue
                    q = ((row+i) % N)*N+(col+j) % N
                    if f[q] == -1:
                        if d < best: best = d; m = 0
                        buf[m] = q; m += 1
        if m == 0: return p
        q = buf[int(np.random.random()*m)]; f[q] = f[p]; f[p] = -1
        return q
    for off in range(1, N//2):
        m = 0
        for i in range(-off, off+1):
            for j in range(-off, off+1):
                q = ((row+i) % N)*N+(col+j) % N
                if f[q] == -1: buf[m] = q; m += 1
        if m:
            q = buf[int(np.random.random()*m)]; f[q] = f[p]; f[p] = -1
            return q
    return p

@njit(cache=True)
def avg_threat(f, nb, p, n, ben, P, eps):
    s = 0.0
    for q in nb[p]:
        if f[q] != -1: s += ben + (0 if f[q] == 1 else 1)
    return s/n <= P+eps

# flags
@njit(cache=True)
def _social_identity(N, density, init, P, S, strong, tmax, stop=True, eps=0.0, fix_lone=False,
       fix_focal=False, pair_votes=False, euclid=False):
    f, pop = land(N, density, init); nb = table(N); SZ = N*N
    lst = np.empty(SZ, np.int64); buf = np.empty(SZ, np.int64)
    pct = np.empty(tmax); sit = np.zeros((tmax, 4, 2), np.int64)
    cv = np.zeros(SZ); nv = np.zeros(SZ)
    K = 0
    for v in f:
        if v == 1: K += 1
    t = 0
    while (0 < K < pop or not stop) and t < tmax:
        m = agents(f, lst); fy(lst, m); cv[:] = 0; nv[:] = 0
        for a in range(m):
            p = lst[a]; n, k = count(f, nb, p); me = f[p]
            ben = S*k/n
            if fix_lone and n == 1: ben = 0.0; own = 1.0
            else: own = ben + (0 if me == 1 else 1)
            ts = own <= P+eps
            leave = False
            if n <= 2:
                leave = ts
                if pair_votes and n == 2:
                    for q in nb[p]:
                        if f[q] == -1: continue
                        if q == p and leave: continue
                        x = (ben + (0 if f[q] == 1 else 1)) <= P+eps
                        if (f[q] == 1) != x: cv[q] += 1
                        else: nv[q] += 1
            else:
                tg = avg_threat(f, nb, p, n, ben, P, eps)
                tc = ben <= P+eps; tn = 1+ben <= P+eps
                gt = -1
                if k/n < 0.5: gt = 0
                elif k/n > 0.5: gt = 1
                sit[t, (1 if ts else 0)+(2 if tg else 0), me] += 1
                others = (k-(1 if me == 1 else 0) > 0 and tc) or (n-k-(1 if me == 0 else 0) > 0 and tn)
                anyt = (k > 0 and tc) or (n-k > 0 and tn)
                for q in nb[p]:
                    if f[q] == -1: continue
                    v = f[q]; x = tc if v == 1 else tn
                    if q == p:
                        leave = (ts and tg) if strong else tg
                        h = others
                    else: h = anyt
                    h = h and v == 0
                    conf = gt != -1 and v != gt
                    if strong:
                        ch = (not x and not tg and (conf or h)) or (x and not tg and conf) or (not x and tg and h)
                    else: ch = x and not tg and conf
                    if q == p:
                        if ch:
                            if v == 0: cv[q] += 1
                            else: nv[q] += 1
                        elif fix_focal and not leave:
                            if v == 0: nv[q] += 1
                            else: cv[q] += 1
                # votes of the other members, only if the focal agent stays
                if not leave:
                    for q in nb[p]:
                        if f[q] == -1 or q == p: continue
                        v = f[q]; x = tc if v == 1 else tn
                        h = anyt and v == 0
                        conf = gt != -1 and v != gt
                        if strong:
                            if tg and x: continue
                            ch = (not x and not tg and (conf or h)) or (x and not tg and conf) or (not x and tg and h)
                        else:
                            if tg: continue
                            ch = x and conf
                        if ch == (v == 0): cv[q] += 1
                        else: nv[q] += 1
            if leave:
                q = move(f, N, p, buf, euclid)
                a1 = cv[p]; a2 = nv[p]
                cv[q] = a1; nv[q] = a2; cv[p] = 0; nv[p] = 0
        m = agents(f, lst); fy(lst, m)
        for a in range(m):
            p = lst[a]; n, k = count(f, nb, p)
            if n == 1:
                if 1 <= P+eps: f[p] = 1-f[p]
            elif n == 2:
                if S*k/n + (0 if f[p] == 1 else 1) <= P+eps: f[p] = 1-f[p]
            elif cv[p] > nv[p]: f[p] = 1
            elif cv[p] < nv[p]: f[p] = 0
        K = 0
        for v in f:
            if v == 1: K += 1
        pct[t] = 100*K/pop; t += 1
    return pct[:t], sit[:t], f

@njit(cache=True)
def tally(f, nb, lst, m, P, S, eps, mode, cv, nv):
    # mode 0: pairs are treated as alone, as published; mode 1: pairs are groups
    cv[:] = 0; nv[:] = 0
    for a in range(m):
        p = lst[a]; n, k = count(f, nb, p)
        if n == 1 or (mode == 0 and n == 2):
            if (1 <= P+eps) == (f[p] == 1): nv[p] += 1
            else: cv[p] += 1
        else:
            for q in nb[p]:
                if f[q] == -1: continue
                ben = S*k/n
                if f[q] == 1:
                    if ben <= P+eps: nv[q] += 1
                    else: cv[q] += 1
                else:
                    if 1+ben <= P+eps: cv[q] += 1
                    else: nv[q] += 1

@njit(cache=True)
def _new_base(N, density, init, P, S, tmax, stop=True, eps=0.0, mode=0, euclid=False):
    f, pop = land(N, density, init); nb = table(N); SZ = N*N
    lst = np.empty(SZ, np.int64); buf = np.empty(SZ, np.int64)
    pct = np.empty(tmax); cv = np.zeros(SZ); nv = np.zeros(SZ)
    sit = np.zeros((tmax, 4, 2), np.int64)
    K = 0
    for v in f:
        if v == 1: K += 1
    t = 0
    while (0 < K < pop or not stop) and t < tmax:
        m = agents(f, lst); fy(lst, m)
        for a in range(m):
            p = lst[a]; n, k = count(f, nb, p); ben = S*k/n
            ts = ben + (0 if f[p] == 1 else 1) <= P+eps
            tg = avg_threat(f, nb, p, n, ben, P, eps)
            sit[t, (1 if ts else 0)+(2 if tg else 0), f[p]] += 1
        tally(f, nb, lst, m, P, S, eps, mode, cv, nv)
        for a in range(m):
            p = lst[a]
            if (cv[p] > nv[p] and f[p] == 0) or (cv[p] < nv[p] and f[p] == 1):
                move(f, N, p, buf, euclid)
        m = agents(f, lst)
        tally(f, nb, lst, m, P, S, eps, mode, cv, nv)
        for a in range(m):
            p = lst[a]
            if cv[p] > nv[p]: f[p] = 1
            elif cv[p] < nv[p]: f[p] = 0
        K = 0
        for v in f:
            if v == 1: K += 1
        pct[t] = 100*K/pop; t += 1
    return pct[:t], sit[:t], f


def _unpack(percent, situations):
    out = [percent.tolist()]
    for s in range(4):
        out.append([{0: int(a), 1: int(b)} for a, b in situations[:, s]])
    return tuple(out)


def _prepare(length, density, seed):
    if length < 4: raise ValueError("length must be at least 4")
    if not 0 < density <= 1: raise ValueError("density must be above 0 and at most 1")
    if seed is not None: _seed(seed)


def simulate_social_identity_model(length, density, initial_percent, pressure, synergy,
                                   use_strong_commitment=True, tick_max=200, stop_on_adoption=True,
                                   seed=None, as_published=False, fix_lone=True, fix_focal=True,
                                   pair_votes=True, tolerance=1e-9):
    _prepare(length, density, seed)
    if as_published:
        fix_lone = fix_focal = pair_votes = False; tolerance = 0.0
    p, s, _ = _social_identity(length, density, initial_percent, float(pressure), float(synergy),
                               use_strong_commitment, tick_max, stop_on_adoption, tolerance,
                               fix_lone, fix_focal, pair_votes)
    return _unpack(p, s)


def simulate_base_model(length, density, initial_percent, pressure, synergy, tick_max=200,
                        stop_on_adoption=True, seed=None, as_published=False, fix_pairs=True,
                        tolerance=1e-9):
    _prepare(length, density, seed)
    if as_published:
        fix_pairs = False; tolerance = 0.0
    p, s, _ = _new_base(length, density, initial_percent, float(pressure), float(synergy), tick_max,
                        stop_on_adoption, tolerance, 1 if fix_pairs else 0)
    return _unpack(p, s)


if __name__ == "__main__":
    percent, *_ = simulate_social_identity_model(15, 0.3, 0.3, pressure=6, synergy=8, tick_max=1000, seed=1)
    print(f"{len(percent)} iterations, {percent[-1]:.1f}% contributors")
