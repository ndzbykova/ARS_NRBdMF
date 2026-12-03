import sys, os, re, glob, html, json
from lxml import html as LH
import pandas as pd

def parse(path):
    raw = open(path, encoding='utf-8', errors='replace').read()
    t = LH.fromstring(raw)
    title = ' '.join(t.findtext('.//title').split()).replace('Side effect information for ', '')
    m = re.search(r'pubchem\.ncbi\.nlm\.nih\.gov/compound/(\d+)|[?&]cid=(\d+)', raw)
    rows = []
    cur_pt = None
    for tr in t.xpath('//table//tr[starts-with(@class,"bg")]'):
        tds = tr.xpath('./td')
        if not tds: continue
        first = tds[0]
        link = first.xpath('./a[starts-with(@href,"/se/")]')
        rowspan = first.get('rowspan')
        idx = 0
        nofreq = bool(first.get('colspan'))          # layout without frequency columns: term cell spans them
        if nofreq and link:
            cur_pt = (re.search(r'/se/(C\d+)', link[0].get('href')).group(1), ' '.join(link[0].text_content().split()))
        if rowspan is not None and link and not nofreq:                       # a PT cell
            href = link[0].get('href'); cur_pt = (re.search(r'/se/(C\d+)', href).group(1), ' '.join(link[0].text_content().split()).replace(' ', ' ').strip())
            idx = 1
        # remaining: [LLT/side-effect cell, aggregate, placebo, sep..., label cells]
        llt = tds[idx]
        if nofreq:          # layout without 'Data for drug' / 'Placebo' columns (no frequency info on page)
            agg = plc = ''
        else:
            agg = ' '.join(tds[idx+1].text_content().split()); plc = ' '.join(tds[idx+2].text_content().split())
        llt_link = llt.xpath('./a[starts-with(@href,"/se/")]')
        llt_cui = re.search(r'/se/(C\d+)', llt_link[0].get('href')).group(1) if llt_link else None
        labels = []
        for a in tr.xpath('.//a[contains(@class,"fill")]'):
            ttl = html.unescape(a.get('title') or '')
            mm = re.match(r'<b>(.*?)</b> : (.*)', ttl)
            h = a.get('href') or ''
            labels.append((h.split('/')[2] if h.startswith('/labels/') else '', h, mm.group(1) if mm else '', mm.group(2) if mm else ttl))
        rows.append(dict(drug=title, pt_cui=cur_pt[0] if cur_pt else None, pt_name=cur_pt[1] if cur_pt else None,
                         llt_cui=llt_cui, rowspan=rowspan, agg=agg, placebo=plc, labels=json.dumps(labels)))
    return title, rows, raw

def _one(p):
    title, rows, raw = parse(p)
    return dict(file=os.path.basename(p), src=p.split('/')[0], drug=title, n_rows=len(rows), size=len(raw)), rows

if __name__ == '__main__':
    from multiprocessing import Pool
    out, dirs = sys.argv[1], sys.argv[2:]
    paths = [p for d in dirs for p in sorted(glob.glob(d + '/**/*.html', recursive=True))]
    with Pool(2) as pool:
        res = pool.map(_one, paths, chunksize=8)
    info = [r[0] for r in res]; allrows = [x for r in res for x in r[1]]
    pd.DataFrame(allrows).to_pickle(out + '/rows.pkl'); pd.DataFrame(info).to_pickle(out + '/files.pkl')
    print(len(info), 'files', len(allrows), 'rows')
