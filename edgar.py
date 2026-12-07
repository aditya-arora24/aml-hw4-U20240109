"""Small, polite SEC EDGAR client: identifies itself (SEC policy), stays under 10 requests/s, caches every response."""
import hashlib, json, os, threading, time
import requests

# SEC asks automated requests to identify the requester: set SEC_USER_AGENT="Your Name your@email" before fetching.
UA = os.environ.get('SEC_USER_AGENT', '')
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache', 'edgar')
os.makedirs(CACHE, exist_ok=True)
_last = [0.0]
_lock = threading.Lock()
_session = requests.Session()
_session.headers.update({'User-Agent': UA, 'Accept-Encoding': 'gzip, deflate'})


def get(url, binary=False):
    key = hashlib.sha1(url.encode()).hexdigest()
    path = os.path.join(CACHE, key)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            data = f.read()
    else:
        if not UA:
            raise RuntimeError('set SEC_USER_AGENT="Your Name your@email" (SEC policy) before fetching from EDGAR')
        r = None
        for attempt in range(6):
            with _lock:                                      # <= ~7 requests per second across threads
                wait = 0.15 - (time.time() - _last[0])
                if wait > 0:
                    time.sleep(wait)
                _last[0] = time.time()
            try:
                r = _session.get(url, timeout=60)
            except requests.RequestException:
                time.sleep(3 * (attempt + 1))
                continue
            if r.status_code == 200:
                data = r.content
                with open(path + '.part', 'wb') as f:
                    f.write(data)
                os.replace(path + '.part', path)
                break
            if r.status_code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f'EDGAR {getattr(r, "status_code", "no response")} for {url}')
    return data if binary else data.decode('utf-8', errors='replace')


def submissions(cik, since='2023-06-01'):
    """Company metadata plus its filing list back to `since` (recent block + only the older pages that reach it)."""
    j = json.loads(get(f'https://data.sec.gov/submissions/CIK{int(cik):010d}.json'))
    cols = ['form', 'filingDate', 'accessionNumber', 'primaryDocument', 'reportDate']
    rows = [dict(zip(cols, vals)) for vals in zip(*[j['filings']['recent'][c] for c in cols])]
    for extra in j['filings'].get('files', []):
        if extra.get('filingTo', '9999') < since:
            continue
        k = json.loads(get('https://data.sec.gov/submissions/' + extra['name']))
        rows += [dict(zip(cols, vals)) for vals in zip(*[k[c] for c in cols])]
    return j, rows
