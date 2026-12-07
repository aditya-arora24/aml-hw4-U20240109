"""Collect dated business descriptions and industry codes from SEC EDGAR for the 197 stocks.

Which document (every one filed strictly before the date that matters):
  new listings (2025H2, 2026): the latest S-1 / F-1 (or amendment) filed before the listing date
  established stocks:          the latest annual report (10-K, 20-F) filed before 2025-07-01 (version 'rehearsal')
                               and before 2026-03-02 (version 'final')
From each document we keep the business section (10-K Item 1, 20-F Item 4, prospectus "Business", falling back to the
"Prospectus Summary"), strip the company's own name and ticker, and store the first ~2,500 words.
Output: cache/texts.parquet (stock_id, version, form, filing_date, accession, url, sic, sic_desc, n_words, text).
The SIC code is read from the header of the same filing, so it is dated by that filing.
"""
import re
import sys
import warnings

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)

from edgar import get, submissions

C = pd.read_csv('data/companies.csv')
REHEARSAL, FINAL = '2025-07-01', '2026-03-02'
ANNUAL = ('10-K', '20-F', '40-F')
PROSPECTUS = ('S-1', 'S-1/A', 'F-1', 'F-1/A', 'S-11', 'S-11/A')
MAX_WORDS = 2500

def sp(word):
    """Regex for a heading word that tolerates styling artifacts such as 'B USINESS' (letters split by spaces)."""
    return r'\s*'.join(re.escape(ch) for ch in word.replace(' ', ''))


SECTIONS = [  # (start heading, end heading) pairs, tried in order; the longest plausible span wins within a pair
    (r'items?\s*1\s*[\.\:\-—–]*\s*(?:and\s*2\s*[\.\:\-—–]*\s*)?' + sp('business') + r'\b',
     r'item\s*1a\s*[\.\:\-—–]*\s*' + sp('risk') + r'\s*' + sp('factors')),
    (r'\n\s*' + sp('business') + r'\s+' + sp('summary') + r'\s*\n|\n\s*description\s+of\s+the\s+business\s*\n',
     r'\n\s*' + sp('risk') + r'\s+' + sp('factors') + r'\s*\n'),
    (r'item\s*4\s*[\.\:\-—–]*\s*' + sp('information') + r'\s+' + sp('on') + r'\s+' + sp('the') + r'\s+' + sp('company'),
     r'item\s*4a\b|item\s*5\s*[\.\:\-—–]*\s*' + sp('operating')),
    (r'\n\s*(?:our\s+)?' + sp('business') + r'\s*\n',
     r'\n\s*' + sp('management') + r'\s*\n|\n\s*executive\s+officers\s+and\s+directors|\n\s*directors,?\s+(?:and\s+)?executive'),
    (r'\n\s*(?:our\s+)?' + sp('business') + r'\s*\n', r'\n\s*(?:our\s+)?' + sp('management') + r'\b|\n\s*' + sp('regulations?') + r'\s*\n'),
    (r'\n\s*' + sp('prospectus') + r'\s+' + sp('summary') + r'\s*\n',
     r'\n\s*' + sp('the') + r'\s+' + sp('offering') + r'\s*\n|\n\s*summary\s+risk\s+factors|\n\s*' + sp('risk') + r'\s+' + sp('factors') + r'\s*\n'),
]

def html_text(raw):
    soup = BeautifulSoup(raw, 'lxml')
    for t in soup(['script', 'style', 'ix:header']):            # ix:header = hidden inline-XBRL tagging data
        t.decompose()
    for t in soup.find_all(style=re.compile(r'display\s*:\s*none', re.I)):
        t.decompose()
    for br in soup.find_all(['br', 'p', 'div', 'tr', 'li', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6']):
        br.append('\n')
    txt = soup.get_text(' ')
    txt = txt.replace('\xa0', ' ')
    txt = re.sub(r'[ \t\r\f\v]+', ' ', txt)
    return re.sub(r'\n\s*\n+', '\n', txt)


def business_section(txt):
    low = txt.lower()
    for start, end in SECTIONS:
        best = ''
        for m in re.finditer(start, low):
            e = re.search(end, low[m.end():])
            span = txt[m.end(): m.end() + (e.start() if e else 200000)]
            if len(span.split()) > len(best.split()):
                best = span
        if len(best.split()) >= 400:
            return best, start
    return None, None


def scrub(text, name, ticker):
    """Remove the company's own name and ticker so no model is fed the identity of the company."""
    core = re.sub(r'[,\.]?\s*\b(inc|corp|corporation|co|company|ltd|limited|plc|n\.v|nv|llc|holdings?|group|s\.a|ag|se)\b\.?',
                  '', name, flags=re.I).strip(' ,.')
    pats = [re.escape(name), re.escape(core)] + ([re.escape(ticker)] if isinstance(ticker, str) and len(ticker) >= 2 else [])
    for p in sorted(set(pats), key=len, reverse=True):
        if len(p) >= 2:
            text = re.sub(r'\b' + p + r'\b', 'the Company', text, flags=re.I)
    return text


def candidates(rows, forms, before):
    """Matching filings strictly before `before`, newest first."""
    c = [r for r in rows if r['form'] in forms and r['filingDate'] < before and r['primaryDocument']]
    return sorted(c, key=lambda r: (r['filingDate'], r['accessionNumber']), reverse=True)


def pick(rows, forms, before):
    c = candidates(rows, forms, before)
    return c[0] if c else None


def dated_sic(cik, accession):
    """SIC code as printed in the header of the filing itself (so it is dated by that filing)."""
    hdr = get(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{accession}.hdr.sgml")
    m = re.search(r'<ASSIGNED-SIC>\s*(\d+)', hdr or '')
    return float(m.group(1)) if m else None


def doc_url(cik, row):
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{row['accessionNumber'].replace('-', '')}/{row['primaryDocument']}"


def best_document(cik, rows, forms, before, tries=6):
    """Newest filing whose text has a recognisable business section; exhibit-only amendments are skipped by walking
    back to earlier versions (all still filed before `before`).  Falls back to the body of the newest filing."""
    cands = candidates(rows, forms, before)[:tries]
    first = None
    for row in cands:
        raw = get(doc_url(cik, row))
        txt = html_text(raw) if raw else ''
        sec, how = business_section(txt)
        if first is None and len(txt.split()) > 3000:
            first = (row, txt)
        if sec is not None:
            return row, sec, how
    if first is None and cands:
        row = cands[0]; raw = get(doc_url(cik, row)); first = (row, html_text(raw) if raw else '')
    if first is None:
        return None, None, None
    row, txt = first
    words = txt.split()
    return row, ' '.join(words[min(1500, len(words) // 10):]), 'fallback'


def one_stock(r):
    meta, rows = submissions(r.sec_cik)
    if r.status == 'established':
        jobs = [('rehearsal', ANNUAL, REHEARSAL), ('final', ANNUAL, FINAL)]
    else:
        jobs = [('ipo', PROSPECTUS, r.listing_date)]
    out = []
    for version, forms, before in jobs:
        rec = dict(stock_id=r.stock_id, version=version, sic=meta.get('sic'), sic_desc=meta.get('sicDescription'),
                   form=None, filing_date=None, accession=None, url=None, section=None, n_words=0, text='')
        row, sec, how = best_document(r.sec_cik, rows, forms, before, tries=6 if version == 'ipo' else 1)
        if row is not None:
            words = scrub(sec, r.company_name, r.ticker).split()[:MAX_WORDS]
            rec.update(form=row['form'], filing_date=row['filingDate'], accession=row['accessionNumber'],
                       url=doc_url(r.sec_cik, row), section=how, n_words=len(words), text=' '.join(words))
            sic_f = dated_sic(r.sec_cik, row['accessionNumber'])
            rec['sic_profile'] = rec['sic']                  # EDGAR company profile today (for reference only)
            if sic_f is not None:
                rec['sic'] = sic_f                           # the SIC used: from the dated filing header
        out.append(rec)
    return out


def main():
    from multiprocessing import Pool
    with Pool(6) as pool:
        recs = pool.map(one_stock, [r for _, r in C.iterrows()])
    df = pd.DataFrame([x for rs in recs for x in rs])
    df.to_parquet('cache/texts.parquet', index=False)
    df['section'] = df.section.str[:12]
    print(df.groupby(['version', 'section'], dropna=False).size())
    print(df[(df.n_words < 800) | (df.section == 'fallback')][['stock_id', 'version', 'form', 'section', 'n_words']])


if __name__ == '__main__':
    sys.exit(main())
