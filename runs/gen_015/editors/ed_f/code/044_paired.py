# Hypothesis: E2 improves paired accuracy on fresh puzzles; paired table from any original/edited jsonl files (args: orig.jsonl[,more] edited.jsonl[,more]).
import json,sys,collections,math,re
ld=lambda fs: {r['id']:r for f in fs.split(',') for r in map(json.loads,open(f))}
O=ld(sys.argv[1]); E=ld(sys.argv[2]); ids=[i for i in E if i in O]
st=lambda r: 'R' if r['correct'] else ('X' if r['cut'] else 'W')
tab=collections.Counter(); 
for i in ids: tab[(':'.join(i.split(':')[-3:-1]),st(O[i])+'>'+st(E[i]))]+=1
grp=collections.defaultdict(lambda:[0,0,0])
for i in ids:
    g=grp[':'.join(i.split(':')[-3:-1])]; g[0]+=1; g[1]+=O[i]['correct']; g[2]+=E[i]['correct']
for k in sorted(grp): print(k,'n %d orig %d edited %d'%tuple(grp[k]), {t:c for (kk,t),c in tab.items() if kk==k})
def paired(I,name):
    n=len(I); d=[int(E[i]['correct'])-int(O[i]['correct']) for i in I]
    if not n: return
    m=sum(d)/n; se=math.sqrt(sum((x-m)**2 for x in d)/(n-1)/n) if n>1 else 0
    print('%s n %d: %.1f -> %.1f, diff %+.2f (SE %.2f, z %.2f), +%d/-%d'%(name,n,100*sum(O[i]['correct'] for i in I)/n,100*sum(E[i]['correct'] for i in I)/n,100*m,100*se,m/se if se else 0,sum(x>0 for x in d),sum(x<0 for x in d)))
paired(ids,'ALL'); paired([i for i in ids if 'nhop' in i],'nhop'); paired([i for i in ids if 'knk' in i],'knk')
paired([i for i in ids if not O[i]['cut'] and not E[i]['cut']],'both-finish')
n=len(ids); print('cut %d -> %d of %d (%.1f%% -> %.1f%%) | mean tokens %.0f -> %.0f'%(sum(O[i]['cut'] for i in ids),sum(E[i]['cut'] for i in ids),n,100*sum(O[i]['cut'] for i in ids)/n,100*sum(E[i]['cut'] for i in ids)/n,sum(O[i]['tokens'] for i in ids)/n,sum(E[i]['tokens'] for i in ids)/n))
b=[i for i in ids if O[i]['correct'] and E[i]['correct']]
if b: print('both right n %d: tokens %.0f -> %.0f'%(len(b),sum(O[i]['tokens'] for i in b)/len(b),sum(E[i]['tokens'] for i in b)/len(b)))
f=[i for i in ids if not E[i]['cut']]; print('edited finished-and-right %d/%d ; orig %d/%d'%(sum(E[i]['correct'] for i in f),len(f),sum(O[i]['correct'] for i in ids if not O[i]['cut']),sum(1 for i in ids if not O[i]['cut'])))
for nm,S in (('orig',O),('edit',E)):
    c=collections.Counter()
    for i in ids:
        if 'nhop' in i:
            m=re.search(r"\b(one|two|three|four|five|six|seven|\d)[- ](steps?|levels?|times)\b",S[i]['think'])
            c[(i.split(':')[-2],m.group(1) if m else None)]+=1
    print(nm,'first count statement:',sorted(c.items(),key=str))
