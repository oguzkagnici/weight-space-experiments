# Hypothesis: on fresh nhop puzzles the E2 traces that got longer/cut diverge at a C4 site ("three"->other) or at an S site; print divergence contexts and end of edited traces.
import json,sys
ld=lambda f: {r['id']:r for r in map(json.loads,open(f))}
O=ld(sys.argv[1]); E=ld(sys.argv[2])
st=lambda r: 'R' if r['correct'] else ('X' if r['cut'] else 'W')
a_=lambda s: s.replace('\n','/').encode('ascii','replace').decode()
for i in E:
    o,e=O[i],E[i]; a,b=o['raw'],e['raw']; n=min(len(a),len(b)); d=next((j for j in range(n) if a[j]!=b[j]),n)
    print('%-16s %s>%s tok %5d>%5d div@%5d/%5d | %s || O: %s || E: %s'%(i,st(o),st(e),o['tokens'],e['tokens'],d,len(a),a_(a[max(0,d-60):d]),a_(a[d:d+40]),a_(b[d:d+40])))
    if len(sys.argv)>3 and i in sys.argv[3:]: print('   EDITED TAIL:',a_(b[-900:]))
