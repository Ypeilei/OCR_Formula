"""Conservative normalization of whitespace-tokenized math labels.

Never guess function names from letters or discard arbitrary command arguments.
"""
from collections import Counter

VERSION = '20261026-v1'
ALIASES = {
    r'\neq': r'\ne', r'\geq': r'\ge', r'\leq': r'\le',
    r'\lt': '<', r'\gt': '>', r'\to': r'\rightarrow',
    r'\gets': r'\leftarrow', r'\vert': '|', r'\ast': '*',
    r'\lbrack': '[', r'\rbrack': ']',
    r'\lbrace': r'\{', r'\rbrace': r'\}',
    '\u00d7': r'\times', '\u00b7': r'\cdot',
    r'\cdots': r'\ldots',
}
# These alter size/vertical positioning intentionally, not mathematical content.
STYLE_ALIASES = {r'\cdots'}
# A conservative set of commands that form a complete single math atom.
ATOMIC_COMMANDS = set(r'''\alpha \beta \gamma \delta \epsilon \zeta \eta \theta
\iota \kappa \lambda \mu \nu \xi \pi \rho \sigma \tau \upsilon \phi \chi \psi
\omega \Gamma \Delta \Theta \Lambda \Xi \Pi \Sigma \Upsilon \Phi \Psi \Omega
\varepsilon \vartheta \varpi \varrho \varsigma \varphi \infty \prime \hbar
\ell \aleph \emptyset \varnothing \partial \nabla'''.split())


def _pairs(tokens):
    stack=[]; pairs={}
    for i,t in enumerate(tokens):
        if t=='{': stack.append(i)
        elif t=='}':
            if not stack: raise ValueError('Unbalanced closing brace')
            pairs[stack.pop()]=i
    if stack: raise ValueError('Unbalanced opening brace')
    return pairs


def _single_atom(tokens):
    while len(tokens)>=2 and tokens[0]=='{' and tokens[-1]=='}':
        pp=_pairs(tokens)
        if pp.get(0)!=len(tokens)-1: break
        tokens=tokens[1:-1]
    if len(tokens)!=1: return None
    t=tokens[0]
    if (len(t)==1 and t.isascii() and t.isalnum()) or t in ATOMIC_COMMANDS:
        return t
    return None


ARGUMENTS={t:1 for t in r'''\sqrt \mathbb \hat \vec \underline \overline \tilde
\dot \ddot \mathrm \textcircled \boxed \overrightarrow \widehat \mathop
\xrightarrow \xlongequal \begin \end'''.split()}
ARGUMENTS[r'\frac']=2


def _mandatory_groups(tokens, pairs):
    required=set()
    for pos,t in enumerate(tokens):
        if t not in ARGUMENTS: continue
        i=pos+1
        # sqrt and extensible arrows may have optional square-bracket arguments.
        if t in (r'\sqrt',r'\xrightarrow',r'\xlongequal') and i<len(tokens) and tokens[i]=='[':
            depth=1;i+=1
            while i<len(tokens) and depth:
                depth+=(tokens[i]=='[')-(tokens[i]==']');i+=1
        for _ in range(ARGUMENTS[t]):
            if i>=len(tokens): break
            if tokens[i]=='{':required.add(i);i=pairs[i]+1
            elif tokens[i] in ARGUMENTS:
                # Unbraced nested command arguments are left untouched.
                return set(pairs)
            else:i+=1
    return required


def normalize_with_changes(text):
    original=text.split(); tokens=list(original); changes=Counter()
    # Text/macro definitions have non-math whitespace and grouping semantics.
    protected={r'\text',r'\mbox',r'\hbox',r'\verb',r'\url',r'\href',r'\def',
               r'\newcommand',r'\renewcommand',r'\operatorname',r'\catcode',r'\csname'}
    if any(t in protected for t in tokens): return text, {'protected_context':1}
    try: _pairs(tokens)
    except ValueError: return text, {'unbalanced_preserved':1}
    for i,t in enumerate(tokens):
        if t in ALIASES:
            tokens[i]=ALIASES[t];changes['alias:'+t]+=1
    # Collapse nested wrappers, keeping the mandatory outer argument braces.
    while True:
        pp=_pairs(tokens);found=False
        for start,end in pp.items():
            if end>start+2 and tokens[start+1]=='{' and pp.get(start+1)==end-1:
                tokens=tokens[:start+1]+tokens[start+2:end-1]+tokens[end:]
                changes['nested_group']+=1;found=True;break
        if not found:break
    # A redundant single-symbol group is removable, except command arguments.
    while True:
        pp=_pairs(tokens);required=_mandatory_groups(tokens,pp);found=False
        for start,end in pp.items():
            if start not in required and _single_atom(tokens[start+1:end]) is not None:
                tokens=tokens[:start]+tokens[start+1:end]+tokens[end+1:]
                changes['single_atom_group']+=1;found=True;break
        if not found:break
    # Remove braces only around a complete, single-token script atom.
    pp=_pairs(tokens); out=[];i=0
    while i<len(tokens):
        if tokens[i] in ('_','^') and i+1<len(tokens) and tokens[i+1]=='{':
            end=pp[i+1]; atom=_single_atom(tokens[i+2:end])
            if atom is not None:
                out.extend([tokens[i],atom]);changes['single_atom_script']+=1;i=end+1;continue
        out.append(tokens[i]);i+=1
    tokens=out
    # Whole-expression wrappers are safe only without any scoped declarations.
    scoped={r'\bf',r'\it',r'\rm',r'\sf',r'\tt',r'\cal',r'\displaystyle',
            r'\textstyle',r'\scriptstyle',r'\scriptscriptstyle',r'\color',r'\mathcolor'}
    if not any(t in scoped for t in tokens):
        while len(tokens)>2 and tokens[0]=='{' and _pairs(tokens).get(0)==len(tokens)-1:
            tokens=tokens[1:-1];changes['whole_expression_group']+=1
    # Keep left/right and sized delimiters: their rendered sizes are meaningful.
    # Keep mid/lvert/rvert and letter sequences c o s/l o g without guessing.
    return ' '.join(tokens),dict(changes)


def normalize_latex(text):
    return normalize_with_changes(text)[0]
