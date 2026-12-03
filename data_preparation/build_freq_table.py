#!/usr/bin/env python3
"""
Build the per-label frequency observation table from saved SIDER drug pages (HTML).

Input : <parsed>/rows.pkl, <parsed>/files.pkl  (output of parse_sider_html.py), the HTML folders (for PubChem CIDs)
Usage : python build_freq_table.py <parsed_dir> <html_dir> [<html_dir> ...]
Output: Data/frequency/freq_observations.csv   one row per (drug, side effect, label) with a usable frequency
        Data/frequency/word_interval_map.csv   the word -> interval recoding, with sources
        Data/frequency/build_report.txt

Recoding (applied identically everywhere):
  numbers  "13%" -> rounding interval [12.5, 13.5]%   (half unit of the last reported digit)
           "6.6% - 12.9%" -> [6.6, 12.9]%
  words    SIDER legend: frequent 1-100%, infrequent 0.1-1%, rare <0.1%
           EMA/MedDRA convention for the words SIDER's legend does not list: very common >=10%,
           common 1-10%, uncommon 0.1-1%, very rare <0.01%
  several words -> union of their intervals;  word + number -> the number;  'postmarketing' -> no frequency
"""
import sys, os, re, json, glob, collections
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import paths
BASE = paths.BASE            # <NRBDMF_ROOT>; the table is written to <NRBDMF_ROOT>/Data/frequency/
PARSED, HTML_DIRS = sys.argv[1], sys.argv[2:]

WORDS = {  # percent; lo = 0 / hi = 100 mean open ends
    'very rare':   (0.0, 0.01, 'EMA/MedDRA frequency convention (<1/10,000)'),
    'rare':        (0.0, 0.1,  'SIDER legend (<0.1%)'),
    'uncommon':    (0.1, 1.0,  'EMA/MedDRA frequency convention (1/1,000 to <1/100); equals SIDER "infrequent"'),
    'infrequent':  (0.1, 1.0,  'SIDER legend (0.1% to 1%)'),
    'common':      (1.0, 10.0, 'EMA/MedDRA frequency convention (1/100 to <1/10); inside SIDER "frequent"'),
    'frequent':    (1.0, 100.0,'SIDER legend (1% to 100%)'),
    'very common': (10.0, 100.0,'EMA/MedDRA frequency convention (>=1/10); inside SIDER "frequent"'),
}
IGNORE = {'postmarketing', 'no frequency information', ''}
N = r'(\d+(?:\.\d+)?)'
RANGE = re.compile(r'^' + N + r'\s*%?\s*(?:-|–)\s*' + N + r'\s*%$')
POINT = re.compile(r'^' + N + r'\s*%$')

def decimals(s): return len(s.split('.')[1]) if '.' in s else 0

def parse_text(txt):
    """-> (kind, lo_pct, hi_pct) or None.  kind in point/range/word."""
    toks = [t.strip() for t in txt.replace('—', ',').split(',')]
    for t in toks:                                   # numbers win over words
        m = RANGE.match(t)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            if lo > hi: lo, hi = hi, lo
            return ('range', lo, hi)
        m = POINT.match(t)
        if m:
            v, half = float(m.group(1)), 0.5 * 10 ** (-decimals(m.group(1)))
            return ('point', max(v - half, 0.0), min(v + half, 100.0))
    ws = [t for t in toks if t in WORDS]
    if ws and all((t in WORDS) or (t in IGNORE) for t in toks):
        return ('word', min(WORDS[t][0] for t in ws), max(WORDS[t][1] for t in ws))
    return None

def main():
    files = pd.read_pickle(PARSED + '/files.pkl'); rows = pd.read_pickle(PARSED + '/rows.pkl')
    # PubChem CID of each page (SIDER/STITCH flat id = 1e8 + PubChem CID)
    cid_of = {}
    for d in HTML_DIRS:
        for p in glob.glob(d + '/**/*.html', recursive=True):
            if os.path.basename(p).startswith('._'): continue
            raw = open(p, encoding='utf-8', errors='replace').read()
            m = re.search(r'summary\.cgi\?cid=(\d+)', raw)
            title = re.search(r'Side effect information for ([^\n<]+)', raw)
            if m and title: cid_of[' '.join(title.group(1).split())] = 'CID1%08d' % int(m.group(1))
    df = pd.read_csv(BASE + '/Data/646x499/se_ind_merge_table.csv', index_col=0)
    se = pd.read_csv(BASE + '/Data/raw_rel/se_1429x4138_binary.csv', index_col=0)[df.columns].loc[df.index]
    ind = pd.read_csv(BASE + '/Data/raw_rel/ind_1423x2154_binary.csv', index_col=0)[df.columns].loc[df.index]
    rep = []
    rows = rows[rows.rowspan.notna()].copy()                # PT-level rows only
    rows['cid'] = rows.drug.map(cid_of)
    rep.append(f'pages: {rows.drug.nunique()} | with CID: {rows.cid.notna().groupby(rows.drug).any().sum()} | in matrix: {rows.cid.isin(df.index).groupby(rows.drug).any().sum()}')
    rows = rows[rows.cid.isin(df.index) & rows.pt_cui.isin(df.columns)]
    rows = rows.drop_duplicates(['cid', 'pt_cui'])
    rep.append(f'page rows (PT level) in matrix drugs x diseases: {len(rows)}')
    out, unparsed = [], collections.Counter()
    for r in rows.itertuples():
        for src, href, lname, txt in json.loads(r.labels):
            if txt in ('', 'no frequency information'): continue
            p = parse_text(txt)
            if p is None:
                if not set(t.strip() for t in txt.split(',')) <= IGNORE: unparsed[txt] += 1
                continue
            out.append(dict(cid=r.cid, drug=r.drug, pt_cui=r.pt_cui, pt_name=r.pt_name, label_source=src,
                            label_url=href, raw=txt, kind=p[0], lo_pct=p[1], hi_pct=p[2],
                            se=int(se.at[r.cid, r.pt_cui]), ind=int(ind.at[r.cid, r.pt_cui])))
    o = pd.DataFrame(out)
    rep.append(f'observations: {len(o)} | by kind: {o.kind.value_counts().to_dict()} | unparsed label cells dropped: {sum(unparsed.values())}')
    rep.append('unparsed examples: ' + str(unparsed.most_common(8)))
    pairs = o.groupby(['cid', 'pt_cui']).agg(se=('se', 'first'), ind=('ind', 'first'), n_obs=('kind', 'size'),
                                             n_num=('kind', lambda k: int((k != 'word').sum())))
    rep.append(f'pairs with >=1 observation: {len(pairs)} | SE pairs {int((pairs.se==1).sum())} | indication-only (se=0, ind=1) {int(((pairs.se==0)&(pairs.ind==1)).sum())}')
    sp = pairs[pairs.se == 1]
    rep.append(f'SE pairs: numeric {int((sp.n_num>0).sum())} | word-only {int((sp.n_num==0).sum())} | drugs {sp.index.get_level_values(0).nunique()} | side effects {sp.index.get_level_values(1).nunique()}')
    o.to_csv(BASE + '/Data/frequency/freq_observations.csv', index=False)
    pd.DataFrame([dict(word=w, lo_pct=v[0], hi_pct=v[1], source=v[2]) for w, v in WORDS.items()]).to_csv(
        BASE + '/Data/frequency/word_interval_map.csv', index=False)
    open(BASE + '/Data/frequency/build_report.txt', 'w').write('\n'.join(rep) + '\n'); print('\n'.join(rep))

if __name__ == '__main__': main()
