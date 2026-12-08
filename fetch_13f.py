"""Download each investor's complete 13F-HR holdings (all securities, not only the 197 stocks) for the quarter-ends
2024-12-31 .. 2025-12-31, keeping only reports filed before 2 March 2026.  Output: cache/f13_positions.parquet with
one row per (manager, quarter, CUSIP): filing date, value, shares; options (put/call) are dropped.
Needs SEC_USER_AGENT="Your Name your@email" (SEC policy)."""
import json
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from edgar import get, submissions

CUTOFF = '2026-03-02'
PERIODS = ['2024-12-31', '2025-03-31', '2025-06-30', '2025-09-30', '2025-12-31']
M = pd.read_csv('data/manager_info.csv')


def info_table(cik, acc):
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}"
    idx = json.loads(get(folder + '/index.json'))
    xmls = [it['name'] for it in idx['directory']['item'] if it['name'].lower().endswith('.xml')
            and it['name'].lower() != 'primary_doc.xml']
    if not xmls:
        return []
    raw = get(folder + '/' + sorted(xmls, key=lambda n: ('info' not in n.lower(), n))[0])
    raw = re.sub(r'\sxmlns(:\w+)?="[^"]+"', '', raw)                  # drop namespaces
    raw = re.sub(r'<(/?)\w+:', r'<\1', raw)
    raw = re.sub(r'(\s)\w+:(\w+=)', r'\1\2', raw)                  # drop attribute prefixes (xsi:schemaLocation)
    rows = []
    for e in ET.fromstring(raw.encode('utf-8', 'replace')).iter('infoTable'):
        g = lambda t: (e.findtext(t) or '').strip()
        if g('putCall'):
            continue
        rows.append(dict(cusip=g('cusip').upper(), value=float(g('value') or 0),
                         shares=float(e.findtext('shrsOrPrnAmt/sshPrnamt') or 0), name=g('nameOfIssuer')))
    return rows


def one_manager(r):
    _, filings = submissions(r.sec_cik, since='2025-01-01')
    out = []
    for period in PERIODS:
        c = [f for f in filings if f['form'] in ('13F-HR', '13F-HR/A') and f.get('reportDate') == period
             and f['filingDate'] < CUTOFF]
        orig = [f for f in c if f['form'] == '13F-HR']
        if not orig:
            continue
        f = max(orig, key=lambda f: (f['filingDate'], f['accessionNumber']))   # latest original report
        try:
            rows = info_table(r.sec_cik, f['accessionNumber'])
        except Exception as ex:                                      # keep going; report what failed
            print('FAILED', r.manager_id, period, f['accessionNumber'], repr(ex)[:80], flush=True)
            continue
        for x in rows:
            x.update(manager_id=r.manager_id, period=period, filing_date=f['filingDate'], accession=f['accessionNumber'])
        out += rows
    print(r.manager_id, len(out), flush=True)
    return out


if __name__ == '__main__':
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(one_manager, [r for _, r in M.iterrows()]))
    df = pd.DataFrame([x for p in parts for x in p])
    df = df.groupby(['manager_id', 'period', 'cusip'], as_index=False).agg(
        value=('value', 'sum'), shares=('shares', 'sum'), name=('name', 'first'),
        filing_date=('filing_date', 'first'), accession=('accession', 'first'))
    df.to_parquet('cache/f13_positions.parquet', index=False)
    print(df.groupby('period').agg(managers=('manager_id', 'nunique'), positions=('cusip', 'size')))
