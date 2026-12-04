"""Certificate for the theorem of the paper.   usage: python3 zb_certificate.py      (about 2 minutes)

Natural logarithms. For a cost c(x,a,b) and a joint law P(x,a,b): F1_c(P) = I(A;B) - H(X) + E c(X,A,B).
Part 1 (floating point; its output is only a hint): branch and bound over the triangle of laws q of B,
        q = (t0, t1, 1 - t0 - t1). It returns boxes in t covering the triangle, each with a constant law r
        on X ('tent' box) or an affine map t -> rho(t) ('taylor' box).
Part 2 (exact): rational and interval arithmetic (mpmath.iv, 160 bits) re-checks that the boxes cover the
        triangle and that the duality bound max_a sum_b q(b) W_r(a,b) <= exp(-K) holds on every box.
        Hence min_P F1_{d-lam}(P) >= K.
The separate verify_witness.py checks the rational two-letter construction.
No floating-point optimization result is trusted by the checker.
"""
import numpy as np
from fractions import Fraction as Fr
from mpmath import iv, mpf, nstr
from scipy.optimize import minimize

# ------------------------------------------------------------------ data (exact decimals)
P_SRC = ['.375','.5','.125']
D1 = [['1','0','0'],['0','.25','.75'],['1','1','0']]
D2 = [['0','1','.25'],['.75','0','.25'],['1','1','0']]
LAM = ['0','.36046649','-1.11642628']
K_STR = '-.80894367'
p = [Fr(v) for v in P_SRC]
d1 = [[Fr(v) for v in r] for r in D1]
d2 = [[Fr(v) for v in r] for r in D2]
lam = [Fr(v) for v in LAM]
K = Fr(K_STR)




cF = np.array([[[float(d1[x][a] + d2[x][b] - lam[x]) for b in range(3)] for a in range(3)] for x in range(3)])
EF = np.exp(-cF)                                          # E[x,a,b] = exp(-c(x,a,b)), c = d1 + d2 - lam
MARGIN = 1e-12                                            # subtracted from every floating-point bound


# ------------------------------------------------------------------ Part 1: floating-point branch and bound
def W(r):
    return (EF / r[:, None, None]).max(0)                  # W_r(a,b) = max_x E[x,a,b] / r(x)


def phi(q, r):
    return (W(r) @ q).max()                                # max_a sum_b q(b) W_r(a,b) = exp(-Lambda(q,r))


def newton(q, r, iters=30):
    """solve f_0 = f_1 = f_2 for r, keeping the argmax pattern of the current iterate"""
    for _ in range(iters):
        S = EF / r[:, None, None]; xs = S.argmax(0); f = S.max(0) @ q
        G = np.array([f[0] - f[1], f[0] - f[2]])
        D = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                D[a, xs[a, b]] -= q[b] * EF[xs[a, b], a, b] / r[xs[a, b]] ** 2
        Dr = D[:, :2] - D[:, [2]]
        try:
            step = np.linalg.solve(np.array([Dr[0] - Dr[1], Dr[0] - Dr[2]]), -G)
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while True:
            rn = r.copy(); rn[:2] += t * step; rn[2] = 1 - rn[0] - rn[1]
            if rn.min() > 0:
                break
            t /= 2
            if t < 1e-6:
                return None
        r = rn
        if np.abs(G).max() < 1e-15:
            break
    return r


def r_opt(q, r0):
    """a good law r for the point q (any r gives a valid bound)"""
    best = r0.copy(); bv = phi(q, best)
    rn = newton(q, r0.copy())
    if rn is not None and phi(q, rn) < bv:
        best, bv = rn, phi(q, rn)
    th0 = np.log(best[:2] / best[2])
    fun = lambda th: np.log(phi(q, np.exp(np.r_[th, 0]) / np.exp(np.r_[th, 0]).sum()))
    res = minimize(fun, th0, method='Nelder-Mead', options={'xatol': 1e-11, 'fatol': 1e-15, 'maxiter': 400,
                   'initial_simplex': np.array([th0, th0 + [1e-3, 0], th0 + [0, 1e-3]])})
    rr = np.exp(np.r_[res.x, 0]); rr /= rr.sum()
    if phi(q, rr) < bv:
        best, bv = rr, phi(q, rr)
    rn = newton(q, best.copy())
    if rn is not None and phi(q, rn) < bv:
        best, bv = rn, phi(q, rn)
    return best


def sensitivity(q, r):
    """derivative of the optimal r with respect to t = (q0, q1) when all three f_a are equal"""
    S = EF / r[:, None, None]; xs = S.argmax(0); Wm = S.max(0); f = Wm @ q
    if f.max() - f.min() > 1e-12 * f.max():
        return None
    D = np.zeros((3, 3))
    for a in range(3):




        for b in range(3):
            D[a, xs[a, b]] -= q[b] * EF[xs[a, b], a, b] / r[xs[a, b]] ** 2
    Dr = D[:, :2] - D[:, [2]]
    Dt = Wm[:, :2] - Wm[:, [2]]
    try:
        J = -np.linalg.solve(np.array([Dr[0] - Dr[1], Dr[0] - Dr[2]]), np.array([Dt[0] - Dt[1], Dt[0] - Dt[2]]))
    except np.linalg.LinAlgError:
        return None
    return np.vstack([J, -J[0] - J[1]]), xs                # J[x, i] = d rho_x / d t_i; columns sum to 0


def corners(lo, hi):
    return np.array([(lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1]), (hi[0], hi[1])])


def tent_bound(lo, hi, r):
    C = corners(lo, hi); Q = np.column_stack([C[:, 0], C[:, 1], 1 - C[:, 0] - C[:, 1]])
    m = (Q @ W(r).T).max()
    return np.inf if m <= 0 else -np.log(m) - MARGIN


def taylor_bound(lo, hi, c, r, J, xs):
    C = corners(lo, hi); h = (hi - lo) / 2
    rho = r[None, :] + (C - c[None, :]) @ J.T               # rho at the 4 corners
    if rho.min() <= 0:
        return -np.inf
    for a in range(3):
        for b in range(3):
            for x in range(3):
                 if x != xs[a, b] and (EF[xs[a, b], a, b] * rho[:, x] - EF[x, a, b] * rho[:, xs[a, b]]).min()<= 0:
                     return -np.inf
    qc = np.array([c[0], c[1], 1 - c[0] - c[1]]); Qc = np.column_stack([C[:, 0], C[:, 1], 1 - C[:, 0] - C[:,1]])
    rmin = rho.min(0); ub = np.zeros(3)
    for a in range(3):
        val = 0.0; grad = np.zeros(2); M = np.zeros((2, 2))
        for x in range(3):
            bs = [b for b in range(3) if xs[a, b] == x]
            if not bs:
                 continue
            e = np.zeros(3); e[bs] = EF[x, a, bs]
            Lc = e @ qc; dL = e[:2] - e[2]; g = J[x]
            val += Lc / r[x]
            grad += dL / r[x] - Lc * g / r[x] ** 2
            Lmax = np.abs(Qc @ e).max()
            M += (np.abs(np.outer(dL, g)) + np.abs(np.outer(g, dL))) / rmin[x] ** 2 \
                 + 2 * Lmax * np.abs(np.outer(g, g)) / rmin[x] ** 3
        ub[a] = val + np.abs(grad) @ h + 0.5 * h @ M @ h
    m = ub.max()
    return np.inf if m <= 0 else -np.log(m) - MARGIN


def box_bound(lo, hi, rpar):
    c = (lo + hi) / 2
    inside = c[0] + c[1] <= 1
    cq = c if inside else c / (c[0] + c[1]) * (1 - 1e-12)
    q = np.array([cq[0], cq[1], 1 - cq[0] - cq[1]])
    r = r_opt(q, rpar)
    b1 = tent_bound(lo, hi, r); b2 = -np.inf
    if inside:
        sj = sensitivity(q, r)
        if sj is not None:
            J, xs = sj
            b2 = taylor_bound(lo, hi, c, r, J, xs)
    return (b2, r, ('taylor', r, J, xs)) if b2 > b1 else (b1, r, ('tent', r))





def branch_and_bound(Kf, wmin=1e-7):
    stack = [(np.array([0.0, 0.0]), np.array([1.0, 1.0]), np.array([float(v) for v in p]))]
    leaves = {}
    while stack:
        lo, hi, rp = stack.pop()
        if lo[0] + lo[1] >= 1:
            continue
        b, r, info = box_bound(lo, hi, rp)
        if b >= Kf:
            leaves[(lo[0], lo[1], hi[0], hi[1])] = info
            continue
        k = int(np.argmax(hi - lo))
        assert hi[k] - lo[k] >= wmin, f"box {lo} {hi} unresolved: bound {b}"
        mid = (lo[k] + hi[k]) / 2
        h1 = hi.copy(); h1[k] = mid; l2 = lo.copy(); l2[k] = mid
        stack.append((lo, h1, r)); stack.append((l2, hi, r))
    return leaves


# ------------------------------------------------------------------ Part 2: exact re-check of the boxes
iv.prec = 160


def I(x):
    x = Fr(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)


def absup(x):                                              # an upper bound of |x| on the interval x
    return max(abs(x.a), abs(x.b))


EI = [[[iv.exp(-(I(d1[x][a]) + I(d2[x][b]) - I(lam[x]))) for b in range(3)] for a in range(3)] for x in range(3)]
BOUND = iv.exp(-I(K)).a                                   # every box needs max_a f_a <= exp(-K)


def qv(t):
    return (t[0], t[1], 1 - t[0] - t[1])


def cornersF(lo, hi):
    return [(lo[0], lo[1]), (hi[0], lo[1]), (lo[0], hi[1]), (hi[0], hi[1])]


def tent_ok(lo, hi, rf):
    r = [Fr(rf[0]), Fr(rf[1])]; r.append(1 - r[0] - r[1])
    if min(r) <= 0:
        return False
    Wi = [[iv.mpf([max((EI[x][a][b] / I(r[x])).a for x in range(3)), max((EI[x][a][b] / I(r[x])).b for x in range(3))])
           for b in range(3)] for a in range(3)]
    m = max((I(q[0]) * Wi[a][0] + I(q[1]) * Wi[a][1] + I(q[2]) * Wi[a][2]).b
            for q in map(qv, cornersF(lo, hi)) for a in range(3))
    return m <= BOUND


def taylor_ok(lo, hi, rf, Jf, xs):
    c = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2); h = ((hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2)
    r = [Fr(rf[0]), Fr(rf[1])]; r.append(1 - r[0] - r[1])
    J = [(Fr(Jf[0][0]), Fr(Jf[0][1])), (Fr(Jf[1][0]), Fr(Jf[1][1]))]
    J.append((-J[0][0] - J[1][0], -J[0][1] - J[1][1]))     # sum_x rho_x = 1 exactly
    Cs = cornersF(lo, hi)
    rho = [[r[x] + J[x][0] * (t[0] - c[0]) + J[x][1] * (t[1] - c[1]) for x in range(3)] for t in Cs]
    if min(min(row) for row in rho) <= 0:
        return False
    for a in range(3):                                    # the argmax pattern xs is constant on the box




        for b in range(3):
             xa = int(xs[a][b])
             for x in range(3):
                 if x != xa and any((EI[xa][a][b] * I(rho[k][x]) - EI[x][a][b] * I(rho[k][xa])).a <= 0
                                    for k in range(4)):
                     return False
    qc = qv(c); Qc = [qv(t) for t in Cs]
    rmin = [min(rho[k][x] for k in range(4)) for x in range(3)]
    m = None
    for a in range(3):
        val = I(0); g0 = I(0); g1 = I(0); M = [[I(0), I(0)], [I(0), I(0)]]
        for x in range(3):
             bs = [b for b in range(3) if int(xs[a][b]) == x]
             if not bs:
                 continue
             e = [EI[x][a][b] if b in bs else I(0) for b in range(3)]
             Lc = I(qc[0]) * e[0] + I(qc[1]) * e[1] + I(qc[2]) * e[2]
             dL = (e[0] - e[2], e[1] - e[2]); g = J[x]
             val = val + Lc / I(r[x])
             g0 = g0 + dL[0] / I(r[x]) - Lc * I(g[0]) / I(r[x]) ** 2
             g1 = g1 + dL[1] / I(r[x]) - Lc * I(g[1]) / I(r[x]) ** 2
             Lmax = iv.mpf(max(absup(I(q[0]) * e[0] + I(q[1]) * e[1] + I(q[2]) * e[2]) for q in Qc))
             for i in range(2):
                 for j in range(2):
                     M[i][j] = M[i][j] + (iv.mpf(absup(dL[i])) * I(abs(g[j])) + I(abs(g[i])) * iv.mpf(absup(dL[j]))) \
                         / I(rmin[x]) ** 2 + 2 * Lmax * I(abs(g[i] * g[j])) / I(rmin[x]) ** 3
        ub = val + iv.mpf(absup(g0)) * I(h[0]) + iv.mpf(absup(g1)) * I(h[1]) \
             + (I(h[0]) ** 2 * M[0][0] + 2 * I(h[0] * h[1]) * M[0][1] + I(h[1]) ** 2 * M[1][1]) / 2
        m = ub.b if m is None else max(m, ub.b)
    return m <= BOUND


def check_boxes(leaves):
    leaves = dict(leaves); stack = [((0.0, 0.0), (1.0, 1.0))]; n = {'tent': 0, 'taylor': 0}
    while stack:
        lo, hi = stack.pop()
        if lo[0] + lo[1] >= 1:                            # meets the simplex at most in one point
            continue
        info = leaves.pop((lo[0], lo[1], hi[0], hi[1]), None)
        if info is None:                                  # not a leaf: split exactly as the search did
            k = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1
            assert hi[k] - lo[k] > 1e-12, "the boxes do not cover the simplex"
            mid = (lo[k] + hi[k]) / 2
            h1 = list(hi); h1[k] = mid; l2 = list(lo); l2[k] = mid
            stack.append((lo, tuple(h1))); stack.append((tuple(l2), hi))
            continue
        loF = (Fr(lo[0]), Fr(lo[1])); hiF = (Fr(hi[0]), Fr(hi[1]))
        ok = tent_ok(loF, hiF, info[1]) if info[0] == 'tent' else taylor_ok(loF, hiF, info[1], info[2], info[3])
        assert ok, f"box {lo} {hi} fails the exact check"
        n[info[0]] += 1
    assert not leaves
    return n



if __name__ == '__main__':
    import json, sys, time
    from pathlib import Path
    path = Path(__file__).with_name('global_certificate.json')
    t0 = time.time()
    if path.exists() and '--regenerate' not in sys.argv:
        data = json.loads(path.read_text())
        leaves = {}
        for item in data:
            key = tuple(float.fromhex(v) for v in item['box'])
            r = np.array([float.fromhex(v) for v in item['r']])
            if item['kind'] == 'tent':
                info = ('tent', r)
            else:
                J = np.array([[float.fromhex(v) for v in row] for row in item['J']])
                info = ('taylor', r, J, np.array(item['xs'], dtype=int))
            leaves[key] = info
    else:
        leaves = branch_and_bound(float(K))
        data = []
        for box, info in leaves.items():
            item = dict(box=[float(v).hex() for v in box], kind=info[0], r=[float(v).hex() for v in info[1]])
            if info[0] == 'taylor':
                item.update(J=[[float(v).hex() for v in row] for row in info[2]], xs=info[3].tolist())
            data.append(item)
        path.write_text(json.dumps(data, separators=(',', ':')))
    print('Global certificate:', check_boxes(leaves), flush=True)
    print('Every box passed exact rational and 160-bit interval checks.', flush=True)
    print('Elapsed seconds:', round(time.time()-t0, 2), flush=True)
