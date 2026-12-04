"""Exact rational and 160-bit interval checks for both examples.

Run: python3 verify_witness.py
The independent global bound is checked by verify_global.py.
"""
from fractions import Fraction as F
from collections import defaultdict, Counter
from mpmath import iv

iv.prec = 160

def I(x):
    x = F(x)
    return iv.mpf(x.numerator) / iv.mpf(x.denominator)

def ent(values):
    return -sum((I(v)*iv.log(I(v)) for v in values if v), I(0))

def marginal(probs, labels):
    out = defaultdict(F)
    for p, label in zip(probs, labels):
        out[label] += p
    return dict(out)

def entropy(probs, labels):
    return ent(marginal(probs, labels).values())

def enclosure(name, value, lo, hi):
    assert value.a >= I(lo).b and value.b <= I(hi).a, name
    print(name + ': [' + lo + ', ' + hi + ']')

q = [F(v, 2000) for v in [226,417,278,107,250,80,80,313,249]]
xx = [0,0,1,0,2,1,1,1,1]
aa = [i//3 for i in range(9)]
bb = [i%3 for i in range(9)]
raw = [
 [73,-27,-36,99,-1,-10,84,-16,-27],
 [-27,-21,23,-1,5,48,-16,-10,32],
 [-36,23,-38,-10,47,-13,-28,30,-29],
 [99,-1,-10,86,-13,-23,56,-44,-55],
 [-1,5,47,-13,-3,34,-45,-39,2],
 [-10,48,-13,-23,34,-25,-57,2,-58],
 [84,-16,-28,56,-45,-57,100,0,-11],
 [-16,-10,30,-44,-39,2,0,6,47],
 [-27,32,-29,-55,2,-58,-11,47,-12]]
H = [[F(v,100) for v in row] for row in raw]
m = [sum(q[j]*H[i][j] for j in range(9)) for i in range(9)]
bar = sum(q[i]*m[i] for i in range(9))
h = [[H[i][j]-m[i]-m[j]+bar for j in range(9)] for i in range(9)]
assert all(sum(q[j]*h[i][j] for j in range(9)) == 0 for i in range(9))
assert all(h[i][j] == h[j][i] for i in range(9) for j in range(9))
assert max(abs(v) for row in h for v in row) == F('1.0005840925')
p = [F(3,8),F(1,2),F(1,8)]
assert marginal(q,xx) == dict(enumerate(p))
d1 = [[1,1,6],[1,3,0],[6,0,6]]
d2 = [[2,3,6],[3,1,0],[6,0,6]]
D1 = sum(q[i]*d1[xx[i]][aa[i]] for i in range(9))
D2 = sum(q[i]*d2[xx[i]][bb[i]] for i in range(9))
assert D1 == F(317,500) and D2 == F(247,200)
labs = lambda v: [(v[i],v[j]) for i in range(9) for j in range(9)]
hp = ent(p)
iab = entropy(q,aa)+entropy(q,bb)-ent(q)
R0 = hp+iab
pm, sig, ind1, ind2 = [], [], [], []
for sign in [1,-1]:
    pp = [q[i]*q[j]*(1+sign*F(1,4)*h[i][j]) for i in range(9) for j in range(9)]
    pm.append(pp)
    assert min(pp)>0 and sum(pp)==1
    assert all(sum(pp[9*i:9*i+9])==q[i] for i in range(9))
    assert all(sum(pp[9*i+j] for i in range(9))==q[j] for j in range(9))
    hx, ha, hb = [entropy(pp,labs(v)) for v in [xx,aa,bb]]
    hab = ent(pp)  # (A1,B1,A2,B2) identifies the support atom pair.
    sig.append(ha+hb-hab-hx)
    ind1.append(ha-entropy(pp,list(zip(labs(xx),labs(aa)))))
    ind2.append(hb-entropy(pp,list(zip(labs(xx),labs(bb)))))
assert all((pm[0][9*i+j]+pm[1][9*i+j])/2 == q[i]*q[j] for i in range(9) for j in range(9))
Rtwo = 2*hp+sum(sig)/4
lam = list(map(F,['.75','.36046649','-1.11642628']))
lower = 2*hp+I(sum(p[i]*lam[i] for i in range(3))+F('-.80894367')-(D1+D2)/4)
enclosure('R0',R0,'0.99436648099993579503','0.99436648099993579504')
enclosure('ZB lower bound',lower,'0.99436579573869896912','0.99436579573869896913')
enclosure('Two-letter sum',Rtwo,'0.99436456864635033319','0.99436456864635033320')
enclosure('Strict separation',lower-Rtwo,'0.00000122709234863592','0.00000122709234863593')
print('eta =',R0-lower)
print('Delta =',Rtwo-R0)
a2,b2 = hp+sum(ind1)/4,hp+sum(ind2)/4
assert a2.b+b2.b <= Rtwo.a
print('Individual two-letter lower limits:',a2,b2)
print('Endpoint rates:',a2,Rtwo-a2)

def norm_projection(labels):
    den,num = defaultdict(F),defaultdict(F)
    for i in range(9):
        for j in range(9):
            key=(labels[i],labels[j]); w=q[i]*q[j]
            den[key]+=w;num[key]+=w*h[i][j]
    return sum(num[k]**2/den[k] for k in den)
kappa = norm_projection(list(zip(aa,bb)))+norm_projection(xx)-norm_projection(aa)-norm_projection(bb)
assert kappa<0
print('kappa exact:',kappa)
print('kappa decimal:',I(kappa))

# Exact positivity of the one-letter second variation on the support face.
# g_k(i) = 1{i=k}/q_k - 1{i=8}/q_8 is a basis of L^2_0(q).
G = [[F(i==k)/q[k]-F(i==8)/q[8] for i in range(9)] for k in range(8)]
def projected_inner(v,g,h):
    return sum(sum(q[i]*g[i] for i in range(9) if v[i]==s)
               *sum(q[i]*h[i] for i in range(9) if v[i]==s)
               /sum(q[i] for i in range(9) if v[i]==s) for s in set(v))
T = [[sum(q[i]*g[i]*h[i] for i in range(9))
      +projected_inner(xx,g,h)-projected_inner(aa,g,h)-projected_inner(bb,g,h)
      for h in G] for g in G]
Lt = [[F(i==j) for j in range(8)] for i in range(8)]
pivots = []
for k in range(8):
    pivots.append(T[k][k]-sum(Lt[k][j]**2*pivots[j] for j in range(k)))
    assert pivots[k]>0
    for i in range(k+1,8):
        Lt[i][k]=(T[i][k]-sum(Lt[i][j]*Lt[k][j]*pivots[j] for j in range(k)))/pivots[k]
assert all(T[i][j]==sum(Lt[i][k]*pivots[k]*Lt[j][k] for k in range(8))
           for i in range(8) for j in range(8))
assert all(pivots[k]>v for k,v in enumerate([F(8),F(4),F(8),F(7),F(8),F(16),F(6),F(1,4)]))
print('One-letter second variation is positive definite (exact rational LDL).')
for k,(lo,hi) in enumerate([('8.12402','8.12404'),('4.78597','4.78600'),
                            ('8.62875','8.62878'),('7.90852','7.90855'),
                            ('8.91103','8.91107'),('16.16110','16.16115'),
                            ('6.99309','6.99314'),('0.29198','0.29202')]):
    enclosure('LDL pivot '+str(k),I(pivots[k]),lo,hi)
assert (a2-I('.479526')).b<0 and (b2-I('.345399')).b<0
rounded_sum=I(F('0.994364568648'))
assert rounded_sum.a>Rtwo.b and (lower-rounded_sum).a>I('0.00000122709').b
e=I(F(1,10**8));fano=-e*iv.log(e)-(1-e)*iv.log(1-e)+e*iv.log(2)
assert fano.b<I('0.0000002012').a and fano.b<(lower-Rtwo).a

# Transfer of the global certificate, checked for every triple.
baseD=[[4,0,0],[0,1,3],[4,4,0]]
baseE=[[0,4,1],[3,0,1],[4,4,0]]
s1,s2=[2,0,1],[0,2,1]
assert all(d1[x][s1[a]]+d2[x][s2[b]]-3*(x==0)>=baseD[x][a]+baseE[x][b]
           for x in range(3) for a in range(3) for b in range(3))
print('Ternary normalization, marginal, cost, centering, and transfer checks passed.')

# Independent enumeration of the six-symbol two-letter EGC law.
p6=[F(1,4),F(1,4)]+[F(1,8)]*4
C='01'; U=['02','13']; V=['04','15']; t=F(5,12)
joint=defaultdict(F)
for x in range(6):
    for y in range(6):
        vals=[x,y]; typ=[v//2 for v in vals]; idx=[v%2 for v in vals]
        if typ == [0,0]:
            choices=[((V[idx[0]],V[idx[1]]),(U[idx[0]],U[idx[1]]),t),
                     ((V[idx[0]],V[idx[1]]),(C,C),1-t)]
        else:
            per=[]
            for k in range(2):
                i=idx[k]
                if typ[k]==1: per.append([('23',U[i],F(1))])
                elif typ[k]==2: per.append([(V[i],'45',F(1))])
                elif typ[1-k]==1: per.append([(C,U[i],F(1,2)),(V[i],U[i],F(1,2))])
                else: per.append([(V[i],C,F(1,2)),(V[i],U[i],F(1,2))])
            choices=[((a,c),(b,d),v*w) for a,b,v in per[0] for c,d,w in per[1]]
        for ap,bp,w in choices:
            for k in range(2):
                assert str(vals[k]) in ap[k] and str(vals[k]) in bp[k]
            joint[ap,bp]+=p6[x]*p6[y]*w
ja=marginal(list(joint.values()),[a for a,b in joint])
jb=marginal(list(joint.values()),[b for a,b in joint])
assert Counter(ja.values())==Counter({F(1,16):7,F(9,64):4})
assert Counter(jb.values())==Counter({F(1,16):7,(5+4*t)/64:4,(1-t)/4:1})
assert Counter(joint.values())==Counter({F(1,64):48,t/16:4,(1-t)/16:4})
u=ent(p6)+(ent(ja.values())+ent(jb.values())-ent(joint.values()))/2
uexact=I(F(65,16))*iv.log(2)-I(F(13,32))*iv.log(3)-I(F(5,32))*iv.log(5)
assert (u-uexact).a <=0<=(u-uexact).b
s=I(F(17,4))*iv.log(2)-I(F(3,4))*iv.log(3)
assert (s-u).a>0
print('Six-symbol block atom counts and exact entropy formula passed.')
print('Six-symbol block sum (bits):',u/iv.log(2))
