#!/usr/bin/env python3
"""gather.py: fetch sung house and dance vocals that sites offer as downloads, and keep the record.

    python3 research/voice/tools/gather.py status            what is recorded, what is on disk, is a job running
    python3 research/voice/tools/gather.py all               every source in priority order (the one background job)
    python3 research/voice/tools/gather.py ccmixter          one source; safe to run again, skips what the record holds
    python3 research/voice/tools/gather.py queue             rewrite data-record/queue.jsonl (order for the data agent)
    python3 research/voice/tools/gather.py voices            table of voices by sex, language and accent (counts and hours)
    python3 research/voice/tools/gather.py people            the short count: different people with a voice-only file on disk
    python3 research/voice/tools/gather.py forecast          what is left per lane, the measured rate, when each part ends
                                              (--write puts it, the status and the voices table into the notes)
    python3 research/voice/tools/gather.py SOURCE:TEXT       only the parts of a source whose name, as the forecast prints it, holds TEXT
    python3 research/voice/tools/gather.py plan              the order `all` uses
    python3 research/voice/tools/gather.py setup             make models/gather/.venv (yt-dlp for the SoundCloud check, pyarrow for parquet copies)

Options: --limit N (stop after N new files), --dry (list what would be fetched), --retry (try failed files again).

Run in the background, low priority, as one job:

    nohup nice -n 10 python3 research/voice/tools/gather.py all > data-record/gather.out 2>&1 &

Stop it: `touch data-record/STOP` (wait until `status` says not running, then delete the file) or kill
the processes; half-fetched files are kept as `.part` and continued on the next run.

Where things go
    TEMPORARY/web/SOURCE/...      the audio (deleted when training ends)
    data-record/SOURCE.jsonl      one line per file: where it came from, licence, tags, size, length, sha1
    data-record/queue.jsonl       the files in the order the data agent should take them
    data-record/progress-SOURCE.json   what each running source is doing; rates.json keeps the measured speeds
    data-record/failed.jsonl      what could not be fetched, and why
    data-record/cache/            listings fetched from the sources (no audio)

Rules built in: only files a site offers as a download; no stream recording, no logins; at most
6 connections from the job (the sum over LANES), a pause between requests, back off on
errors; stop when TEMPORARY/web reaches 120 GB; archives are unpacked into their own folder and only
audio and text are kept; nothing downloaded is ever run.
"""
import base64
import bz2
import hashlib
import html
import http.client
import io
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from queue import Queue

ROOT = os.path.abspath(os.path.join(__file__, "../../../.."))  # this file is in research/voice/tools: four steps up is the repository
TEMP = os.path.join(ROOT, 'TEMPORARY', 'web')
REC = os.path.join(ROOT, 'data-record')
CACHE = os.path.join(REC, 'cache')
VENV = os.path.join(ROOT, 'models', 'gather', '.venv')
UA = 'nightingale-gather/0.1 (music research collector)'
CAP_BYTES = 120 * 10**9          # stop when TEMPORARY/web holds this much
JOB_CONNECTIONS = int(os.environ.get('GATHER_CONNECTIONS') or 2)   # this process's share of the 4 allowed connections
AUDIO_EXT = {'mp3', 'flac', 'wav', 'ogg', 'oga', 'aif', 'aiff', 'm4a', 'opus', 'wma'}
LOSSLESS = {'flac', 'wav', 'aif', 'aiff'}
TEXT_EXT = {'txt', 'md', 'lrc', 'rtf'}
# `all` runs the lanes side by side, each lane's sources one after another. The numbers add up to 4:
# every host here answers slowly, so the lanes do not take speed from each other.
LANES = [          # 'SOURCE:TEXT' takes only that source's parts whose name holds TEXT (names: gather.py forecast)
    ('acapellas', 4, ['ccmixter']),
    ('tracks', 1, ['jamendo:voice tag', 'archive:tagged vocal', 'jamendo', 'archive']),
    # the fast host first (minutes each), then the slow speech mirrors, then depth
    ('voices', 1, ['sets:NUS-48E', 'stems:voice of each song', 'sets:M4Singer: first', 'stems', 'gtsinger-more:first 60',
                   'speech:first 20 minutes', 'packs', 'speech', 'sets:M4Singer', 'gtsinger-more']),
]
MINE = ('ccmixter', 'packs', 'gtsinger-more', 'speech', 'sets', 'stems', 'jamendo', 'archive', 'fma', 'soundcloud')   # record files this tool owns

STOP = threading.Event()


class Permanent(Exception):
    """The file cannot be had (missing, refused): do not retry."""


class SourceDown(Exception):
    """The source keeps failing: stop this source, keep the job."""


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


_log_lock = threading.Lock()


QUIET = [False]


def log(*a):
    if QUIET[0]:
        return
    line = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
    with _log_lock:
        print(line, flush=True)
        try:
            with open(os.path.join(REC, 'gather.log'), 'a') as f:
                f.write(line + '\n')
        except OSError:
            pass


def rel(path):
    return os.path.relpath(path, ROOT)


def safe_name(s, keep=150):
    s = re.sub(r'[^\w.\-+()\[\] ]+', '_', s, flags=re.UNICODE).strip(' .')
    s = re.sub(r'\s+', '_', s)
    if len(s) > keep:
        stem, dot, ext = s.rpartition('.')
        s = (stem[:keep - len(ext) - 1] + '.' + ext) if dot and len(ext) < 8 else s[:keep]
    return s or 'file'


def ext_of(name):
    m = re.search(r'\.([A-Za-z0-9]{2,5})$', name.split('?')[0])
    return m.group(1).lower() if m else ''


def fix_url(url):
    p = urllib.parse.urlsplit(url)
    path = urllib.parse.quote(urllib.parse.unquote(p.path), safe="/:@!$&'()*+,;=~-._")
    query = urllib.parse.quote(p.query, safe="=&%+:,;@/!$'()*~-._")
    return urllib.parse.urlunsplit((p.scheme, p.netloc, path, query, ''))


# ---------------------------------------------------------------- network

_global_sem = threading.BoundedSemaphore(JOB_CONNECTIONS)
HOST_RULES = {                     # host suffix: (connections at once, seconds between request starts)
    'ccmixter.org': (4, 0.4),
    'zenodo.org': (2, 0.5),
    'archive.org': (3, 0.4),
    'huggingface.co': (3, 0.2),
    'datasets-server.huggingface.co': (2, 0.5),
    'openslr.elda.org': (2, 0.3),
    'openslr.trmal.net': (2, 0.3),
    'openslr.org': (2, 0.5),
    'musicradar.com': (2, 0.3),
    'cambridge-mt.com': (2, 0.6),
    'jamendo.com': (3, 0.4),
    'freemusicarchive.org': (2, 0.8),
    'soundcloud.com': (2, 1.0),
    'sndcdn.com': (2, 0.5),
}


class Host:
    def __init__(self, name):
        conc, gap = 2, 0.6
        for suffix, rule in HOST_RULES.items():
            if name == suffix or name.endswith('.' + suffix):
                conc, gap = rule
        self.name, self.gap = name, gap
        self.sem = threading.BoundedSemaphore(conc)
        self.lock = threading.Lock()
        self.next_start = 0.0
        self.sleep_until = 0.0
        self.bad = 0                # failures in a row

    def wait_turn(self):
        while True:
            with self.lock:
                t = time.time()
                start = max(self.next_start, self.sleep_until)
                if start <= t:
                    self.next_start = t + self.gap
                    return
            if STOP.wait(min(5.0, start - t)):
                raise KeyboardInterrupt

    def failed(self, pause):
        with self.lock:
            self.bad += 1
            self.sleep_until = max(self.sleep_until, time.time() + pause)
            return self.bad

    def worked(self):
        self.bad = 0


_hosts = {}
_hosts_lock = threading.Lock()


def host_for(url):
    name = urllib.parse.urlsplit(url).netloc.lower()
    with _hosts_lock:
        if name not in _hosts:
            _hosts[name] = Host(name)
        return _hosts[name]


class Slot:
    """One connection: counted against the job's total and the host's own limit."""

    def __init__(self, url):
        self.h = host_for(url)

    def __enter__(self):
        _global_sem.acquire()
        self.h.sem.acquire()
        try:
            self.h.wait_turn()
        except BaseException:
            self.h.sem.release()
            _global_sem.release()
            raise
        return self.h

    def __exit__(self, *a):
        self.h.sem.release()
        _global_sem.release()


def _open(url, headers=None, timeout=60, method=None):
    h = {'User-Agent': UA, 'Accept': '*/*'}
    if headers:
        h.update(headers)
    return urllib.request.urlopen(urllib.request.Request(fix_url(url), headers=h, method=method), timeout=timeout)


NET_ERRORS = (urllib.error.URLError, socket.timeout, ConnectionError, http.client.HTTPException, TimeoutError, OSError)
RETRY_CODES = {408, 425, 429, 500, 502, 503, 504, 509, 520, 521, 522, 523, 524}


def _backoff(host, n, e, what):
    """Sleep after a failure. Many in a row on one host means the source is down."""
    retry_after = 0
    if isinstance(e, urllib.error.HTTPError):
        try:
            retry_after = int(e.headers.get('Retry-After') or 0)
        except (TypeError, ValueError):
            retry_after = 0
    pause = max(retry_after, min(300, 8 * 1.7 ** n))
    row = host.failed(pause)
    log('  wait %ds (%s, try %d, %d in a row on %s): %s' % (pause, what, n + 1, row, host.name, str(e)[:120]))
    if row >= 30:
        raise SourceDown('%s failed %d times in a row' % (host.name, row))
    if STOP.wait(pause):
        raise KeyboardInterrupt


def fetch(url, headers=None, timeout=90, tries=8, binary=False, empty_ok=False):
    """A small request (a listing, a page). Returns text, or bytes with binary=True."""
    n = 0
    while True:
        host = host_for(url)
        try:
            with Slot(url):
                with _open(url, headers, timeout) as r:
                    data = r.read()
            if not data and not empty_ok:
                raise http.client.HTTPException('empty answer')
            host.worked()
            return data if binary else data.decode('utf-8', 'replace')
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES:
                raise Permanent('HTTP %d' % e.code)
            err = e
        except NET_ERRORS as e:
            err = e
        n += 1
        if n >= tries:
            raise SourceDown('%s: %s' % (url[:80], err))
        _backoff(host, n - 1, err, 'listing')


def download(url, dest, referer=None, max_bytes=None, headers=None, tries=40, span=None):
    """Fetch url to dest through dest.part, continuing a half-fetched file. Returns (bytes, type).
    span=(start, end) fetches only those bytes of the remote file (end not included)."""
    part = dest + '.part'
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    n = 0
    while True:
        if STOP.is_set():
            raise KeyboardInterrupt
        have = os.path.getsize(part) if os.path.exists(part) else 0
        h = dict(headers or {})
        if referer:
            h['Referer'] = referer
        if span:
            if have >= span[1] - span[0]:
                os.replace(part, dest)
                return have, ''
            h['Range'] = 'bytes=%d-%d' % (span[0] + have, span[1] - 1)
        elif have:
            h['Range'] = 'bytes=%d-' % have
        host = host_for(url)
        try:
            with Slot(url):
                with _open(url, h, 60) as r:
                    if span and r.status != 206:
                        raise Permanent('the host does not serve byte ranges')
                    if have and r.status != 206:
                        have = 0
                    length = r.headers.get('Content-Length')
                    total = have + int(length) if length else None
                    if max_bytes and total and total > max_bytes:
                        raise Permanent('too big: %d bytes' % total)
                    ctype = (r.headers.get('Content-Type') or '').lower()
                    with open(part, 'ab' if have else 'wb') as f:
                        while True:
                            chunk = r.read(32768)
                            if not chunk:
                                break
                            f.write(chunk)
                            PROG.add_bytes(len(chunk))
                            if STOP.is_set():
                                raise KeyboardInterrupt
                            if max_bytes and f.tell() > max_bytes:
                                raise Permanent('too big: over %d bytes' % max_bytes)
            size = os.path.getsize(part)
            if total is not None and size != total:
                raise http.client.IncompleteRead(b'', total - size)
            if size == 0:
                raise Permanent('empty file')
            host.worked()
            os.replace(part, dest)
            return size, ctype
        except Permanent:
            if os.path.exists(part):
                os.remove(part)
            raise
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:           # the part is stale or already whole: start over
                os.remove(part)
                err = e
            elif e.code not in RETRY_CODES:
                if os.path.exists(part):
                    os.remove(part)
                raise Permanent('HTTP %d' % e.code)
            else:
                err = e
        except NET_ERRORS as e:
            err = e
        n += 1
        if n >= tries:
            raise Permanent('gave up after %d tries: %s' % (n, str(err)[:100]))
        _backoff(host, n - 1, err, os.path.basename(dest)[:40])


# ---------------------------------------------------------------- files

def sha1_of(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


_probe_lock = threading.Lock()
FFPROBE = None


def probe(path):
    """Length and format, read with ffprobe (nothing else is analysed)."""
    global FFPROBE
    if FFPROBE is None:
        FFPROBE = next((p for p in ('/opt/homebrew/bin/ffprobe', '/usr/local/bin/ffprobe', '/usr/bin/ffprobe')
                        if os.path.exists(p)), '') or 'ffprobe'
    out = {'seconds': None}
    with _probe_lock:
        try:
            r = subprocess.run([FFPROBE, '-v', 'error', '-threads', '1', '-show_entries',
                                'format=duration,bit_rate,format_name:format_tags:stream=codec_type,codec_name,sample_rate,channels,bits_per_raw_sample',
                                '-of', 'json', path], capture_output=True, text=True, timeout=120)
            j = json.loads(r.stdout or '{}')
        except (OSError, ValueError, subprocess.SubprocessError):
            return out
    fmt = j.get('format') or {}
    try:
        out['seconds'] = round(float(fmt.get('duration')), 2)
    except (TypeError, ValueError):
        pass
    for st in j.get('streams') or []:
        if st.get('codec_type') == 'audio':
            out['codec'] = st.get('codec_name')
            out['sample_rate'] = int(st['sample_rate']) if str(st.get('sample_rate', '')).isdigit() else None
            out['channels'] = st.get('channels')
            if str(st.get('bits_per_raw_sample', '')).isdigit():
                out['bits'] = int(st['bits_per_raw_sample'])
            break
    if str(fmt.get('bit_rate', '')).isdigit():
        out['kbps'] = int(fmt['bit_rate']) // 1000
    tags = {str(k).lower(): str(v)[:300] for k, v in (fmt.get('tags') or {}).items()}
    keep = {k: tags[k] for k in ('copyright', 'genre', 'date', 'composer', 'bpm', 'tbpm', 'initialkey', 'key', 'language', 'license')
            if tags.get(k)}
    if keep:
        out['file_tags'] = keep
    return out


def tree_bytes(path):
    total = 0
    for d, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return total


class Budget:
    """Bytes under TEMPORARY/web. Counted again every few minutes, since the data agent deletes tracks."""

    def __init__(self):
        self.lock = threading.Lock()
        self.at = 0
        self.bytes = 0

    def used(self):
        with self.lock:
            if time.time() - self.at > 300:
                self.bytes = tree_bytes(TEMP)
                self.at = time.time()
            return self.bytes

    def add(self, n):
        with self.lock:
            self.bytes += n

    def full(self):
        return self.used() >= CAP_BYTES


BUDGET = Budget()


class Record:
    """data-record/SOURCE.jsonl: appended to, never rewritten."""

    def __init__(self, source):
        self.source = source
        self.path = os.path.join(REC, source + '.jsonl')
        self.lock = threading.Lock()
        self.keys = set()
        for r in read_jsonl(self.path):
            self.keys.add(r.get('key') or r.get('file_url'))

    def has(self, key):
        return key in self.keys

    def add(self, rec):
        rec.setdefault('source', self.source)
        rec.setdefault('fetched', now())
        for k in ('sex', 'language', 'accent'):          # as the source states them, never guessed
            if not rec.get(k):
                rec[k] = 'not stated'
        with self.lock:
            with open(self.path, 'a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            self.keys.add(rec.get('key') or rec.get('file_url'))


def read_jsonl(path):
    if not os.path.exists(path):
        return
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


class Failed:
    def __init__(self):
        self.path = os.path.join(REC, 'failed.jsonl')
        self.lock = threading.Lock()
        self.count = {}
        for r in read_jsonl(self.path):
            self.count[r.get('key')] = self.count.get(r.get('key'), 0) + 1

    def add(self, source, key, why):
        with self.lock:
            self.count[key] = self.count.get(key, 0) + 1
            with open(self.path, 'a') as f:
                f.write(json.dumps({'source': source, 'key': key, 'why': str(why)[:300], 'when': now()}, ensure_ascii=False) + '\n')


class Progress:
    def __init__(self):
        self.lock = threading.Lock()
        self.d = {'source': None, 'started': now(), 'new_files': 0, 'skipped': 0, 'failed': 0,
                  'bytes_this_run': 0, 'candidates': None, 'doing': {}, 'note': ''}
        self.t0 = time.time()
        self.last_write = 0

    def add_bytes(self, n):
        with self.lock:
            self.d['bytes_this_run'] += n

    def set(self, **kw):
        with self.lock:
            self.d.update(kw)

    def bump(self, key, n=1):
        with self.lock:
            self.d[key] = self.d.get(key, 0) + n

    def doing(self, name, on=True):
        with self.lock:
            if on:
                self.d['doing'][threading.current_thread().name] = name
            else:
                self.d['doing'].pop(threading.current_thread().name, None)

    def write(self, force=False):
        if not force and time.time() - self.last_write < 5:
            return
        self.last_write = time.time()
        with self.lock:
            d = dict(self.d)
            d['doing'] = list(d['doing'].values())
        d['updated'] = now()
        d['pid'] = os.getpid()
        el = max(1.0, time.time() - self.t0)
        d['MB_per_s'] = round(d['bytes_this_run'] / el / 1e6, 2)
        d['GB_under_TEMPORARY_web'] = round(BUDGET.bytes / 1e9, 2)
        name = 'progress-%s.json' % (d.get('source') or 'none')
        tmp = os.path.join(REC, name + '.tmp')
        try:
            with open(tmp, 'w') as f:
                json.dump(d, f, indent=1)
            os.replace(tmp, os.path.join(REC, name))
        except OSError:
            pass


PROG = Progress()


def finish_file(path, rec):
    """Fill in size, length, format and sha1 of a fetched file."""
    rec['bytes'] = os.path.getsize(path)
    rec['path'] = rel(path)
    rec['sha1'] = sha1_of(path)
    if ext_of(path) in AUDIO_EXT:
        info = probe(path)
        rec['seconds'] = info.pop('seconds', None)
        rec['format'] = info
    return rec


def unpack_zip(zpath, outdir, want=None, max_total=6 * 10**9):
    """Unpack audio and text members of a zip into outdir (flat, safe names). Never runs anything."""
    kept = []
    os.makedirs(outdir, exist_ok=True)
    total = 0
    with zipfile.ZipFile(zpath) as z:
        for i, m in enumerate(z.infolist()):
            name = m.filename
            base = name.rstrip('/').split('/')[-1]
            if m.is_dir() or not base or base.startswith('._') or '__MACOSX' in name:
                continue
            e = ext_of(base)
            if e not in AUDIO_EXT and e not in TEXT_EXT:
                continue
            if want and not want(name):
                continue
            total += m.file_size
            if total > max_total:
                raise Permanent('zip unpacks to more than %d bytes' % max_total)
            out = os.path.join(outdir, '%03d_%s' % (i, safe_name(base)))
            with z.open(m) as src, open(out, 'wb') as dst:
                while True:
                    block = src.read(1 << 20)
                    if not block:
                        break
                    dst.write(block)
            kept.append((name, out))
    return kept


def run_source(source, tasks, args, workers=3):
    """tasks: an iterator of (key, label, fn). fn() fetches and returns the record lines to add."""
    record = RECORDS.setdefault(source, Record(source))
    failed = Failed()
    q = Queue(maxsize=workers * 2)
    PROG.set(source=source, note='')
    state = {'new': 0, 'down': None}

    def work():
        while True:
            item = q.get()
            try:
                if item is None:
                    return
                if STOP.is_set() or state['down']:
                    continue
                key, label, fn = item
                PROG.doing(label)
                try:
                    lines = fn() or []
                    for r in lines:
                        record.add(r)
                        BUDGET.add(r.get('bytes') or 0)
                    state['new'] += len(lines)
                    PROG.bump('new_files', len(lines))
                except Permanent as e:
                    failed.add(source, key, e)
                    PROG.bump('failed')
                    log('  failed', source, label[:60], '|', e)
                except SourceDown as e:
                    state['down'] = str(e)
                except KeyboardInterrupt:
                    STOP.set()
                except Exception as e:                      # one bad file must not end the job
                    failed.add(source, key, 'error: %r' % (e,))
                    PROG.bump('failed')
                    log('  error', source, label[:60], '|', repr(e)[:200])
                finally:
                    PROG.doing('', False)
            finally:
                q.task_done()

    threads = [threading.Thread(target=work, name='w%d' % i, daemon=True) for i in range(workers)]
    for t in threads:
        t.start()
    stopped = ''
    try:
        for item in tasks:
            key, label, fn = item[:3]
            if getattr(args, 'only', None) and not (len(item) >= 5 and args.only in item[4]):
                continue
            if STOP.is_set() or os.path.exists(os.path.join(REC, 'STOP')):
                STOP.set()                  # downloads in hand stop too; their .part files continue next time
                stopped = 'stop asked'
                break
            if state['down']:
                stopped = 'source down: ' + state['down']
                break
            if record.has(key):
                PROG.bump('skipped')
                continue
            if failed.count.get(key, 0) >= 2 and not args.retry:
                PROG.bump('skipped')
                continue
            if args.limit and state['new'] + q.qsize() >= args.limit:
                stopped = 'limit reached'
                break
            if BUDGET.full():
                stopped = 'disk limit of %d GB reached' % (CAP_BYTES // 10**9)
                break
            if args.dry:
                print('would fetch', label)
                continue
            while True:
                try:
                    q.put((key, label, fn), timeout=2)
                    break
                except Exception:
                    PROG.write()
                    if STOP.is_set():
                        break
            PROG.write()
            write_queue(every=600)
    except SourceDown as e:
        stopped = 'source down: %s' % e
    except KeyboardInterrupt:
        STOP.set()
        stopped = 'interrupted'
    while q.unfinished_tasks and not STOP.is_set():
        PROG.write()
        time.sleep(1)
    for _ in threads:
        try:
            q.put(None, timeout=5)
        except Exception:
            pass
    for t in threads:
        t.join(timeout=30 if not STOP.is_set() else 5)
    if state['down'] and not stopped:
        stopped = 'source down: ' + state['down']
    PROG.set(note=stopped or 'finished ' + source)
    PROG.write(True)
    log(source, 'ended:', stopped or 'finished', '| new files', state['new'])
    if os.path.exists(os.path.join(REC, 'STOP')):
        STOP.set()
    return stopped


RECORDS = {}

# ---------------------------------------------------------------- ccMixter

CC_API = 'http://ccmixter.org/api/query'
CC_FIRST = ['house', 'deep_house', 'dance', 'techno', 'trance', 'club', 'edm', 'electro', 'disco', 'garage',
            'bpm_120_125', 'bpm_125_130', 'electronic', 'electronica', 'pop', 'soul', 'rnb', 'melody']
CC_LAST = ['rap', 'hip_hop']
# Tags that point to a way of singing the person asked for. A tag is a hint, not a statement of the singer's
# accent: the record keeps `accent` as the source states it and puts the tag in `accent_hint`.
CC_ACCENT = {'spanish': 'sung in Spanish', 'espanol': 'sung in Spanish', 'latin': 'Latin style', 'reggaeton': 'Latin style',
             'flamenco': 'Latin style', 'dancehall': 'Caribbean style', 'ragga': 'Caribbean style', 'reggae': 'Caribbean style',
             'jamaican': 'Caribbean style', 'caribbean': 'Caribbean style', 'grime': 'UK style', 'garage': 'UK style',
             'british': 'British'}
CC_LANG = {'english': 'en', 'ingles': 'en', 'french': 'fr', 'francais': 'fr', 'spanish': 'es', 'espanol': 'es', 'german': 'de',
           'deutsch': 'de', 'italian': 'it', 'italiano': 'it', 'portuguese': 'pt', 'japanese': 'ja',
           'russian': 'ru', 'chinese': 'zh', 'korean': 'ko', 'dutch': 'nl', 'swedish': 'sv', 'polish': 'pl',
           'greek': 'el', 'turkish': 'tr', 'arabic': 'ar', 'hindi': 'hi', 'hebrew': 'he'}        # 'latin' on this site is a style, not the language
RE_VOICE = re.compile(r'voc|vox|voice|voix|acap|a[ _-]?cap+el+a|pell|sing|lead|harm|choir|chorus|verse|ad[ _-]?lib|'
                      r'backing[ _-]?v|\bbv|\bdry\b|\bwet\b|hook|\brap\b|whisper|scat|\bhum|stimme|gesang|\bvo\b', re.I)
RE_NOT_VOICE = re.compile(r'instr|\binst\b|bass|drum|\bkit\b|synth|guitar|\bgtr|piano|\bkeys?\b|\bpad|beat|perc|kick|'
                          r'snare|hat\b|string|organ|\bloop|\bfx\b|sfx|backing[ _-]?track|music|karaoke|minus|'
                          r'no[ _-]?vo|without[ _-]?vo|midi|\bsax|horn|flute|violin|cello|rhodes|bell|pluck|\barp\b|'
                          r'click|metronome', re.I)
RE_KEY = re.compile(r'\bkey\s*(?:of|is|=|:|-)?\s*:?\s*([A-G](?:\s?(?:#|b|♯|♭|sharp|flat))?\s*(?:maj(?:or)?|min(?:or)?|m)?)\b')
RE_BPM = re.compile(r'(?:\b(\d{2,3}(?:\.\d+)?)\s*bpm\b)|(?:\bbpm\s*(?:is|=|:|-|of)?\s*(\d{2,3}(?:\.\d+)?))|'
                    r'(?:\btempo\s*(?:is|=|:|-|of)?\s*(\d{2,3}(?:\.\d+)?))', re.I)


def cc_ids(tags):
    """Upload ids for a tag query (cached)."""
    path = os.path.join(CACHE, 'ccmixter', 'ids-%s.txt' % tags.replace('+', '.'))
    if not os.path.exists(path) or time.time() - os.path.getmtime(path) > 7 * 86400:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        text = fetch('%s?tags=%s&f=ids&limit=20000' % (CC_API, tags), empty_ok=True)
        with open(path + '.tmp', 'w') as f:
            f.write(text.strip())
        os.replace(path + '.tmp', path)
    with open(path) as f:
        return [int(x) for x in f.read().strip().split(';') if x.strip().isdigit()]


CC_BANDS = ['house, dance, 120 to 130 BPM, language or regional style tag', 'electronic, pop, soul', 'other sung', 'rap',
            'voice files in uploads not tagged as acapellas']
CC_MORE = ('male_vocals', 'female_vocals', 'vocals')      # tagged with a voice, neither acapella nor remix: samples and originals


def cc_order():
    """All sung acapella uploads with the band each belongs to (0 is wanted most)."""
    every = cc_ids('acappella')
    spoken = set(cc_ids('acappella+spoken_word'))
    rank = {}
    for tag in CC_ACCENT:
        for u in cc_ids('acappella+' + tag):
            rank.setdefault(u, -1)
    for i, tag in enumerate(CC_FIRST):
        for u in cc_ids('acappella+' + tag):
            rank.setdefault(u, i)
    last = set()
    for tag in CC_LAST:
        last |= set(cc_ids('acappella+' + tag))
    house_until = CC_FIRST.index('electronic')
    band = {}
    for u in every:
        if u in spoken:
            continue
        r = rank.get(u, 100)
        band[u] = 0 if r < house_until else 3 if u in last else 1 if r < 100 else 2
    sung = [u for u in every if u in band]                # the site lists newest first
    spoken_any = set(cc_ids('spoken_word'))
    more = []
    for tag in CC_MORE:
        for u in cc_ids(tag + '+-acappella+-remix'):
            if u not in band and u not in spoken and u not in spoken_any:
                band[u] = 4
                more.append(u)
    return sung + more, band, rank, {'all': len(every), 'spoken_word': len(spoken), 'sung': len(sung), 'voice_tagged_not_acapella': len(more),
                              'accent_tags': sum(1 for u in sung if rank.get(u) == -1),
                              'band0': sum(1 for u in sung if band[u] == 0), 'rap_last': sum(1 for u in sung if band[u] == 3)}


class CcDetails:
    """Upload details by id, fetched 20 at a time and kept in the cache."""

    def __init__(self):
        self.path = os.path.join(CACHE, 'ccmixter', 'uploads.jsonl')
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.have = {r['upload_id']: r for r in read_jsonl(self.path)}
        self.missing = set()

    def get(self, ids):
        need = [u for u in ids if u not in self.have and u not in self.missing]
        for i in range(0, len(need), 20):
            chunk = need[i:i + 20]
            text = fetch('%s?ids=%s&f=js' % (CC_API, ','.join(map(str, chunk))), timeout=180)
            try:
                rows = json.loads(text)
            except ValueError:
                raise SourceDown('ccMixter gave an unreadable listing')
            with open(self.path, 'a') as f:
                for r in rows:
                    self.have[r['upload_id']] = r
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            self.missing |= set(chunk) - set(r['upload_id'] for r in rows)
        return [self.have[u] for u in ids if u in self.have]

    def prefetch(self, ids, workers):
        """Details of every upload, a few requests at a time, before any ordering by uploader.
        An answer that cannot be read is asked again, then in halves; a single upload whose
        answer stays unreadable is left out and counted."""
        need = [u for u in ids if u not in self.have and u not in self.missing]
        lock, todo, down = threading.Lock(), [need[i:i + 20] for i in range(0, len(need), 20)], []
        total = len(todo)
        self.unreadable = 0

        def work():
            while not down and not STOP.is_set():
                with lock:
                    chunk = todo.pop(0) if todo else None
                if not chunk:
                    return
                rows = None
                for attempt in (1, 2):
                    try:
                        rows = json.loads(fetch('%s?ids=%s&f=js' % (CC_API, ','.join(map(str, chunk))), timeout=180))
                        break
                    except ValueError:
                        time.sleep(2)
                    except Permanent:
                        break
                    except SourceDown as e:
                        down.append(e)
                        return
                with lock:
                    if rows is None:
                        if len(chunk) > 1:
                            todo[:0] = [chunk[:len(chunk) // 2], chunk[len(chunk) // 2:]]
                        else:
                            self.missing.add(chunk[0])
                            self.unreadable += 1
                        continue
                    with open(self.path, 'a') as f:
                        for r in rows:
                            self.have[r['upload_id']] = r
                            f.write(json.dumps(r, ensure_ascii=False) + '\n')
                    self.missing |= set(chunk) - set(r['upload_id'] for r in rows)
                PROG.set(note='listing uploads: about %d of %d requests left' % (len(todo), total))
                PROG.write()
        threads = [threading.Thread(target=work, daemon=True) for _ in range(max(1, workers))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if down:
            raise down[0]
        PROG.set(note='')
        if self.unreadable:
            log('ccmixter: %d uploads left out, the site gives no readable listing for them' % self.unreadable)


def cc_meta(up):
    tags = [t for t in (up.get('upload_tags') or '').strip(',').split(',') if t]
    extra = up.get('upload_extra') if isinstance(up.get('upload_extra'), dict) else {}
    notes = (up.get('upload_description_plain') or '').replace('\r\n', '\n').strip()
    text = '%s\n%s' % (up.get('upload_name') or '', notes)
    bpm = None
    try:
        bpm = float(extra.get('bpm')) if str(extra.get('bpm') or '').strip() else None
    except (TypeError, ValueError):
        bpm = None
    bpm_from = 'field' if bpm else None
    if not bpm:
        m = RE_BPM.search(text)
        if m:
            v = float(next(g for g in m.groups() if g))
            if 40 <= v <= 220:
                bpm, bpm_from = v, 'notes'
    bpm_range = next((t[4:].replace('_', '-') for t in tags if re.match(r'bpm_\d', t)), None)
    m = RE_KEY.search(text)
    key = re.sub(r'\s+', ' ', m.group(1)).strip() if m else None
    langs = sorted({CC_LANG[t] for t in tags if t in CC_LANG})
    sex = [s for s, t in (('female', 'female_vocals'), ('male', 'male_vocals')) if t in tags]
    hints = sorted({CC_ACCENT[t] for t in tags if t in CC_ACCENT})
    lines = [l for l in notes.split('\n') if l.strip()]
    lyrics = 'likely' if (re.search(r'lyric|verse|chorus|refrain', notes, re.I) or
                          (len(lines) >= 8 and sum(len(l) for l in lines) / len(lines) < 60)) else 'no'
    return {
        'page_url': up.get('file_page_url'), 'title': up.get('upload_name'),
        'artist': up.get('user_real_name') or up.get('user_name'), 'uploader': up.get('user_name'),
        'featuring': extra.get('featuring') or None,
        'licence': up.get('license_name') or 'not stated', 'licence_url': up.get('license_url'),
        'tags': tags, 'bpm': bpm, 'bpm_from': bpm_from, 'bpm_range': bpm_range, 'music_key': key,     # 'key' is the line's identity
        'language': '+'.join(langs) if langs else None, 'sex': '+'.join(sex) if sex else None,
        'accent': 'not stated', 'accent_hint': '; '.join(hints) + ' (from the tags)' if hints else None,
        'notes': notes or None, 'lyrics_in_notes': lyrics if notes else 'no',
        'uploaded': up.get('upload_date_format'), 'upload_id': up.get('upload_id'),
    }


def _secs(ps):
    try:
        parts = [int(x) for x in str(ps).split(':')]
        return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))
    except (TypeError, ValueError):
        return None


def cc_pick(up, big=False, track=False):
    """Which files of an upload to fetch: every voice file, the text, and one full mix when it has
    the same length as a voice file (a truth pair for the separator). The site answers at 10 to
    20 KB a second, so the first pass takes the smallest format of each take and leaves files over
    40 MB (zips over 60 MB); `--big` takes those and the lossless copies too."""
    cap_file, cap_zip = (400e6, 600e6) if big else (40e6, 60e6)
    extra = up.get('upload_extra') if isinstance(up.get('upload_extra'), dict) else {}
    up_types = set((extra.get('ccud') or '').split(','))
    up_is_pell = 'acappella' in up_types
    out = []
    files = sorted(up.get('files') or [], key=lambda f: f.get('file_order') or 0)
    primary_role = None
    for f in files:
        info = f.get('file_format_info') if isinstance(f.get('file_format_info'), dict) else {}
        fx = f.get('file_extra') if isinstance(f.get('file_extra'), dict) else {}
        ext = (info.get('default-ext') or ext_of(f.get('file_name') or '')).lower()
        types = set((fx.get('ccud') or '').split(','))
        label = '%s %s' % (f.get('file_nicname') or '', re.sub(r'\.\w+$', '', f.get('file_name') or ''))
        nic = f.get('file_nicname') or ''
        named_voice = bool(RE_VOICE.search(nic)) or (bool(RE_VOICE.search(label)) and not RE_NOT_VOICE.search(nic))
        named_other = bool(RE_NOT_VOICE.search(label))
        if 'multiple_formats' in types and primary_role:
            role, sure = primary_role
        elif types & {'acappella', 'pell'}:
            role, sure = 'voice', 'stated'
        elif types & {'preview', 'rough_mix'}:
            role, sure = ('voice', 'named') if named_voice and not named_other else ('mix', 'stated')
        elif types & {'sample', 'stem', 'samples'}:
            role, sure = ('voice', 'named') if named_voice and not named_other else ('other', 'stated')
        elif up_is_pell:
            role, sure = ('other', 'named') if named_other and not named_voice else ('voice', 'stated')
        else:
            role, sure = ('voice', 'named') if named_voice and not named_other else ('mix', 'assumed')
        if primary_role is None and (f.get('file_order') or 0) == 0:
            primary_role = (role, sure)
        d = {'f': f, 'ext': ext, 'role': role, 'sure': sure, 'secs': _secs(info.get('ps')),
             'size': f.get('file_rawsize') or 0, 'alt': 'multiple_formats' in types,
             'zipdir': [re.sub(r'\s+\(\S+\)$', '', n.strip()) for n in ((info.get('zipdir') or {}).get('files') or [])]}
        out.append(d)
    picks = []
    voice = [d for d in out if d['role'] == 'voice' and d['ext'] in AUDIO_EXT]
    # the same take in two formats: keep the lossless one unless it is huge
    alts = [d for d in voice if d['alt']]
    main = [d for d in voice if not d['alt']]
    if alts and main:
        same = sorted([main[0]] + alts, key=lambda d: d['size'] or 1e12)
        main = (same if big else same[:1]) + main[1:]
    elif alts and not main:
        main = alts if big else sorted(alts, key=lambda d: d['size'] or 1e12)[:1]
    for d in main:
        if d['size'] <= cap_file:
            picks.append(dict(d, kind='acapella'))
    for d in out:
        if d['ext'] == 'zip' and d['size'] <= cap_zip:
            names = [n for n in d['zipdir'] if ext_of(n) in AUDIO_EXT and '__MACOSX' not in n]
            wanted = [n for n in names if RE_VOICE.search(n) or (d['role'] == 'voice' and not RE_NOT_VOICE.search(n))]
            if wanted or (d['role'] == 'voice' and not d['zipdir']):
                picks.append(dict(d, kind='zip', wanted=wanted))
        elif d['ext'] in TEXT_EXT and d['size'] <= 2e6:
            picks.append(dict(d, kind='text'))
    vsecs = [d['secs'] for d in picks if d['kind'] == 'acapella' and d['secs']]
    mixes = [d for d in out if d['role'] == 'mix' and d['ext'] in AUDIO_EXT and d['secs'] and d['size'] <= cap_file
             and any(abs(d['secs'] - v) <= 2 for v in vsecs)]
    if mixes:
        mixes.sort(key=lambda d: d['size'] or 1e12)
        picks.append(dict(mixes[0], kind='stems'))
    if track and not any(d['kind'] in ('acapella', 'zip') for d in picks):
        # no voice file in it: the full track (tagged with a voice), smallest compressed copy
        full = sorted([d for d in out if d['role'] == 'mix' and d['ext'] in AUDIO_EXT and d['size'] <= cap_file
                       and (d['secs'] or 999) >= 60], key=lambda d: (d['ext'] in LOSSLESS, d['size'] or 1e12))
        if full:
            picks.append(dict(full[0], kind='track'))
    return picks


def cc_tasks(args):
    sung, band, rank, counts = cc_order()
    log('ccmixter: %(all)d acapella uploads, %(spoken_word)d spoken word left out, %(sung)d sung; %(band0)d with a language '
        'or regional style tag (%(accent_tags)d) or in the house, dance and 120-130 BPM tiers; %(rap_last)d rap last; '
        '%(voice_tagged_not_acapella)d more uploads tagged with a voice that are neither acapellas nor remixes' % counts)
    PROG.set(candidates=counts)
    details = CcDetails()
    if not getattr(args, 'forecast', False):
        details.prefetch(sung, JOB_CONNECTIONS)
    base = os.path.join(TEMP, 'ccmixter')

    def cheap(p):
        # compressed audio first; lossless files and larger zips after everything else
        size = p['size'] or 0
        if p['kind'] == 'text':
            return True
        if p['kind'] == 'zip':
            return size <= 15e6
        if p['ext'] in LOSSLESS:
            return False
        return not p['secs'] or size / max(p['secs'], 1) <= 45e3

    # Breadth before depth: the uploader is usually the singer, so every uploader's first acapella
    # (smallest compressed voice file of their best upload) comes before anybody's second one,
    # across house, electronic and every other sung style; tagged male voices first inside each.
    ups = []
    for u in sung:
        up = details.have.get(u)
        if not up:
            if getattr(args, 'forecast', False):
                yield ('ccmixter-upload:%d' % u, 'not listed yet', None, 0, 'uploads not listed yet')
            continue
        picks = cc_pick(up, args.big, track=band[u] == 4)
        voices_ = [p for p in picks if p['kind'] == 'acapella' and (p['secs'] or 99) >= 20]
        leads = sorted([p for p in voices_ if cheap(p)], key=lambda p: p['size'] or 1e12) or \
            sorted([p for p in voices_ if (p['size'] or 1e12) <= 25e6], key=lambda p: p['size'])
        ups.append({'up': up, 'picks': picks, 'lead': leads[0] if leads else None, 'band': band[u], 'rank': rank.get(u, 100),
                    'who': up.get('user_name'), 'male': 0 if cc_meta(up).get('sex') == 'male' else 1})
    nth = {}
    for x in sorted(ups, key=lambda x: (x['band'], x['rank'], (x['lead'] or {}).get('size') or 1e12)):
        if x['lead']:
            nth[x['who']] = nth.get(x['who'], 0) + 1
            x['nth'] = nth[x['who']]
    PROG.set(candidates=dict(counts, uploaders=len({x['who'] for x in ups}),
                             uploaders_in_band0=len({x['who'] for x in ups if x['band'] == 0})))
    tn = {}
    for x in sorted(ups, key=lambda x: (x['male'], x['rank'])):
        if any(p['kind'] == 'track' for p in x['picks']):
            tn[x['who']] = tn.get(x['who'], 1 if x['who'] in nth else 0) + 1      # somebody with a voice file here is not new
            x['tnth'] = tn[x['who']]
    plan = []
    for x in ups:
        b = x['band']
        for p in x['picks']:
            if p['kind'] == 'track':
                # a full track of somebody who has no voice file here counts as a new person; men first
                if x['tnth'] == 1:
                    plan.append(((1, 1.5, 0, x['male'], x['rank'], p['size'] or 0), x, p, 'full tracks tagged with a voice: first of each new uploader'))
                else:
                    plan.append(((1, 6, x['tnth'], x['male'], x['rank'], p['size'] or 0), x, p, 'full tracks tagged with a voice: further'))
            elif p is x['lead']:
                if x['nth'] == 1 and b != 3:
                    plan.append(((0, b, 0, x['male'], x['rank'], p['size'] or 0), x, p, 'first acapella of each uploader: ' + CC_BANDS[b]))
                elif x['nth'] == 1:
                    plan.append(((1, 1, 0, x['male'], x['rank'], p['size'] or 0), x, p, 'first acapella of each uploader: rap'))
                else:
                    plan.append(((1, {0: 0, 1: 2, 2: 3, 3: 4, 4: 5}[b], x['nth'], x['male'], x['rank'], p['size'] or 0), x, p,
                                 'further acapellas: ' + CC_BANDS[b]))
            elif cheap(p):
                plan.append(((2, b, x.get('nth', 99), 0, x['rank'], p['size'] or 0), x, p, 'other files of the same uploads (second takes, small zips, text)'))
            else:
                plan.append(((3, b, x.get('nth', 99), 0, x['rank'], p['size'] or 0), x, p, 'lossless files and larger zips'))
    plan.sort(key=lambda t: t[0])
    for _, x, p, part in plan:
        up, f = x['up'], p['f']
        url = f.get('download_url')
        if not url:
            continue
        meta = cc_meta(up)
        group_has_mix = any(q['kind'] == 'stems' for q in x['picks'])
        folder = os.path.join(base, str(up['upload_id']))
        dest = os.path.join(folder, safe_name(f.get('file_name') or os.path.basename(url)))
        common = dict(meta, key=url, file_url=url, file_id=f.get('file_id'), file_label=f.get('file_nicname'),
                      group='ccmixter:%s' % up['upload_id'], has_voice='yes',
                      voice_only=p['sure'] if p['role'] == 'voice' else 'no',
                      site_sha1=((f.get('file_extra') or {}).get('sha1') if isinstance(f.get('file_extra'), dict) else None))
        yield (url, 'ccmixter %s %s' % (up['upload_id'], f.get('file_name')),
               (lambda p=p, url=url, dest=dest, common=common, ref=meta['page_url'], folder=folder, gm=group_has_mix:
                cc_fetch(p, url, dest, common, ref, folder, gm)), p['size'] or 0, part)


def cc_fetch(p, url, dest, common, referer, folder, group_has_mix):
    # ccMixter serves files only to requests that name one of its own pages as the referer,
    # so the file's own page is sent, as a browser does when the download link is clicked.
    size, ctype = download(url, dest, referer=referer)
    if 'text/html' in ctype and ext_of(dest) != 'txt':
        os.remove(dest)
        raise Permanent('got a web page instead of the file')
    site = common.get('site_sha1')
    if p['kind'] == 'zip':
        outdir = os.path.join(folder, 'zip_%s' % common.get('file_id'))
        wanted = set(p.get('wanted') or [])

        def want(name):
            if ext_of(name) in TEXT_EXT:
                return True
            return RE_VOICE.search(name) is not None or (p['role'] == 'voice' and not RE_NOT_VOICE.search(name))
        try:
            kept = unpack_zip(dest, outdir, want)
        except (zipfile.BadZipFile, OSError, RuntimeError, NotImplementedError, zlib.error) as e:
            os.remove(dest)
            raise Permanent('zip could not be unpacked: %r' % (e,))
        zbytes = os.path.getsize(dest)
        zsha = sha1_of(dest)
        os.remove(dest)
        lines = []
        for name, out in kept:
            is_audio = ext_of(out) in AUDIO_EXT
            r = dict(common, key=url + '#' + name, file_url=url, member=name, archive_bytes=zbytes, archive_sha1=zsha,
                     kind='acapella' if is_audio else 'text', role='voice' if is_audio else 'text',
                     voice_only=('named' if RE_VOICE.search(name) else 'stated') if is_audio else 'no')
            lines.append(finish_file(out, r))
        if not lines:
            lines.append(dict(common, key=url, kind='empty-archive', role='none', bytes=0, path=None,
                              archive_bytes=zbytes, archive_sha1=zsha, note='no audio or text member was wanted'))
        elif not any(l['key'] == url for l in lines):
            lines.append(dict(common, key=url, kind='archive', role='none', bytes=0, path=None,
                              archive_bytes=zbytes, archive_sha1=zsha, note='unpacked into %d files, zip deleted' % len(lines)))
        return lines
    rec = dict(common, kind=p['kind'], role={'acapella': 'voice', 'stems': 'mix', 'text': 'text', 'track': 'mix'}[p['kind']])
    if p['kind'] == 'track':
        rec['voice_note'] = 'the upload is tagged with a voice; no voice file in it'
    if p['kind'] == 'acapella' and group_has_mix:
        rec['has_mix'] = True
    finish_file(dest, rec)
    if site:
        try:
            rec['sha1_matches_site'] = base64.b32decode(site).hex() == rec['sha1']
        except Exception:
            pass
    return [rec]


def src_ccmixter(args):
    return run_source('ccmixter', cc_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- MTG-Jamendo (full tracks, fetched one by one)

JAM_TABLES = ['https://cdn.jsdelivr.net/gh/MTG/mtg-jamendo-dataset@master/data/', 'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/']
JAM_FILE = 'https://prod-1.storage.jamendo.com/download/track/%d/mp32/'     # what the site's download button gives: MP3, 192 kbit/s
JAM_HOUSE = ['house', 'deephouse', 'techhouse', 'electrohouse', 'club', 'edm', 'eurodance', 'disco', 'dance', 'trance']
JAM_ACCENT = {'latin': 'Latin style', 'reggaeton': 'Latin style', 'salsa': 'Latin style', 'flamenco': 'Latin style',
              'bossanova': 'Latin style', 'tango': 'Latin style', 'dancehall': 'Caribbean style', 'ragga': 'Caribbean style',
              'reggae': 'Caribbean style', 'ska': 'Caribbean style', 'dub': 'Caribbean style', 'african': 'African style',
              'garage': 'UK style', 'grime': 'UK style'}
JAM_SUNG = ('reggaeton', 'dancehall', 'ragga')      # styles that are nearly always sung, taken even without a voice tag
JAM_NEAR = ['electropop', 'synthpop', 'pop', 'rnb', 'soul', 'funk', 'electronic', 'triphop', 'lounge', 'chillout',
            'downtempo', 'easylistening', 'popfolk', 'poprock', 'indie', 'alternative', 'jazz', 'reggae', 'latin']


JAM_BANDS = ['regional styles and house family with a voice tag, reggaeton, dancehall', 'dance, club, disco, trance with a voice tag',
             'house, voice unknown', 'dance, club, disco, trance, voice unknown', 'other styles, tagged with a voice',
             'house family tagged with instruments but no voice']


def jam_table(name):
    path = os.path.join(CACHE, 'jamendo', name)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        err = None
        for base in JAM_TABLES:
            try:
                data = fetch(base + name, timeout=300, tries=3, binary=True)
                with open(path + '.tmp', 'wb') as f:
                    f.write(data)
                os.replace(path + '.tmp', path)
                break
            except (Permanent, SourceDown) as e:
                err = e
        else:
            raise SourceDown('MTG-Jamendo tables: %s' % err)
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            yield line.rstrip('\n').split('\t')


def jam_order():
    """Voice-tagged tracks first (house family, then nearby styles, then the rest), then house-family
    tracks whose voice is unknown, then house-family tracks tagged with instruments but no voice."""
    names = {p[0]: p for p in jam_table('raw.meta.tsv')}
    rows = []
    for p in jam_table('raw_30s.tsv'):
        tags = [t.split('---') for t in p[5:]]
        genres = [t[1] for t in tags if t[0] == 'genre']
        inst = [t[1] for t in tags if t[0] == 'instrument']
        moods = [t[1] for t in tags if t[0] not in ('genre', 'instrument')]
        fam = min([JAM_HOUSE.index(g) for g in genres if g in JAM_HOUSE] or [99])
        near = min([JAM_NEAR.index(g) for g in genres if g in JAM_NEAR] or [99])
        voice = 'voice' in inst
        hints = sorted({JAM_ACCENT[g] for g in genres if g in JAM_ACCENT})
        if voice and hints:
            tier = -2
        elif not inst and any(g in JAM_SUNG for g in genres):
            tier = -1
        elif voice and fam < 99:
            tier = 0
        elif voice and near < 99:
            tier = 1
        elif voice:
            tier = 2
        elif fam < 4 and not inst:
            tier = 3
        elif fam < 99 and not inst:
            tier = 4
        elif fam < 99:
            tier = 5
        else:
            continue
        m = names.get(p[0], [None] * 8)
        rows.append(((tier, fam if tier != 1 else near, p[0]), {
            'artist_id': p[1], 'band': {-2: 0, -1: 0, 0: 0, 1: 1, 3: 2, 4: 3, 2: 4, 5: 5}[tier],
            'id': int(p[0].split('_')[1]), 'seconds_listed': float(p[4]), 'tags': genres + inst + moods,
            'title': m[3], 'artist': m[4], 'album': m[5], 'released': m[6], 'page_url': m[7],
            'has_voice': 'likely' if voice else 'unknown', 'tier': tier,
            'accent_hint': '; '.join(hints) + ' (from the tags)' if hints else None,
            'voice_note': ('tagged with a voice' if voice else 'no instrument tags' if not inst else 'instrument tags without a voice')}))
    rows.sort(key=lambda x: x[0])
    rows = [r for _, r in rows]
    nth = {}                      # breadth before depth: every artist's first track before anybody's second
    for r in rows:
        k = (r['band'], r['artist_id'])
        nth[k] = nth.get(k, 0) + 1
        r['nth'] = nth[k]
    order = {id(r): i for i, r in enumerate(rows)}
    rows.sort(key=lambda r: (r['band'], r['nth'], order[id(r)]))
    return rows


def jam_tasks(args):
    rows = jam_order()
    tiers = {}
    for r in rows:
        t = tiers.setdefault(r['tier'], [0, 0.0])
        t[0] += 1
        t[1] += r['seconds_listed']
    names = ['regional styles with a voice tag', 'reggaeton, dancehall, ragga without instrument tags',
             'house family with a voice tag', 'nearby styles with a voice tag', 'other styles with a voice tag',
             'house, voice unknown', 'dance, club, disco, trance, voice unknown', 'house family, tagged without a voice']
    counts = {names[k + 2]: '%d tracks, %.0f hours' % (v[0], v[1] / 3600) for k, v in sorted(tiers.items())}
    log('jamendo:', json.dumps(counts))
    PROG.set(candidates=counts)
    for r in rows:
        url = JAM_FILE % r['id']
        dest = os.path.join(TEMP, 'jamendo', '%02d' % (r['id'] % 100), '%d.mp3' % r['id'])
        yield (url, 'jamendo %d' % r['id'], (lambda r=r, url=url, dest=dest: jam_fetch(r, url, dest)),
               r['seconds_listed'] * 24000, JAM_BANDS[r['band']] + (': first track of each artist' if r['nth'] == 1 else ': further tracks'))


def jam_fetch(r, url, dest):
    download(url, dest)
    with open(dest, 'rb') as f:
        head = f.read(3)
    if not (head == b'ID3' or (head[:1] == b'\xff' and head[1] & 0xE0 == 0xE0)):
        os.remove(dest)
        raise Permanent('not an MP3 (the track is probably gone from the site)')
    rec = {'key': url, 'file_url': url, 'page_url': r['page_url'] or 'https://www.jamendo.com/track/%d' % r['id'],
           'title': r['title'], 'artist': r['artist'], 'album': r['album'], 'released': r['released'],
           'tags': r['tags'], 'bpm': None, 'key_of_song': None, 'language': None, 'sex': None, 'notes': None,
           'accent': 'not stated', 'accent_hint': r.get('accent_hint'),
           'has_voice': r['has_voice'], 'voice_note': r['voice_note'], 'kind': 'track', 'role': 'mix',
           'group': 'jamendo:%d' % r['id'], 'tier': r['tier'], 'listing': 'MTG-Jamendo raw_30s.tsv'}
    finish_file(dest, rec)
    rec['licence'] = ((rec.get('format') or {}).get('file_tags') or {}).get('copyright') or 'not stated'
    return [rec]


def src_jamendo(args):
    return run_source('jamendo', jam_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- single files out of a remote zip

class RemoteZip:
    """A zip on a server (one file, or one zip cut into parts), read by byte ranges, so that
    single members can be fetched without the whole archive. parts: [(url, size), ...]."""

    def __init__(self, parts, cache_name):
        self.parts = parts
        self.total = sum(n for _, n in parts)
        self.cache = os.path.join(CACHE, cache_name)

    def segments(self, start, end):
        out, base = [], 0
        for url, n in self.parts:
            a, b = max(start, base), min(end, base + n)
            if a < b:
                out.append((url, a - base, b - base))
            base += n
        return out

    def read(self, start, n):
        return b''.join(fetch(url, headers={'Range': 'bytes=%d-%d' % (a, b - 1)}, binary=True, timeout=180)
                        for url, a, b in self.segments(start, start + n))

    def entries(self):
        if os.path.exists(self.cache):
            with open(self.cache) as f:
                return json.load(f)
        n_tail = min(self.total, 70000)
        tail = self.read(self.total - n_tail, n_tail)
        i = tail.rfind(b'PK\x05\x06')
        if i < 0:
            raise Permanent('not a zip (no directory found)')
        count, size, off = struct.unpack('<HII', tail[i + 10:i + 20])
        j = tail.rfind(b'PK\x06\x07')
        if j >= 0:
            z = struct.unpack('<Q', tail[j + 8:j + 16])[0]
            rec = tail[z - (self.total - n_tail):][:56] if z >= self.total - n_tail else self.read(z, 56)
            count, size, off = struct.unpack('<QQQ', rec[32:56])
        cd = self.read(off, size)
        out, k = [], 0
        while k + 46 <= len(cd) and cd[k:k + 4] == b'PK\x01\x02':
            method, = struct.unpack('<H', cd[k + 10:k + 12])
            crc, csize, usize, nlen, elen, clen = struct.unpack('<IIIHHH', cd[k + 16:k + 34])
            hoff, = struct.unpack('<I', cd[k + 42:k + 46])
            name = cd[k + 46:k + 46 + nlen].decode('utf-8', 'replace')
            extra = cd[k + 46 + nlen:k + 46 + nlen + elen]
            e = 0
            while e + 4 <= len(extra):
                eid, esz = struct.unpack('<HH', extra[e:e + 4])
                if eid == 1:
                    vals = extra[e + 4:e + 4 + esz]
                    v = 0
                    if usize == 0xFFFFFFFF:
                        usize, = struct.unpack('<Q', vals[v:v + 8])
                        v += 8
                    if csize == 0xFFFFFFFF:
                        csize, = struct.unpack('<Q', vals[v:v + 8])
                        v += 8
                    if hoff == 0xFFFFFFFF:
                        hoff, = struct.unpack('<Q', vals[v:v + 8])
                e += 4 + esz
            if not name.endswith('/'):
                out.append({'name': name, 'method': method, 'crc': crc, 'csize': csize, 'usize': usize, 'offset': hoff})
            k += 46 + nlen + elen + clen
        os.makedirs(os.path.dirname(self.cache), exist_ok=True)
        with open(self.cache + '.tmp', 'w') as f:
            json.dump(out, f)
        os.replace(self.cache + '.tmp', self.cache)
        return out

    def get(self, e, dest):
        """Fetch one member to dest and check it against the zip's own checksum."""
        if e['method'] not in (0, 8, 12):
            raise Permanent('zip member packed with method %d' % e['method'])
        if e['csize'] <= 4 << 20:                  # small member: header and data in one request, checked in memory
            blob = self.read(e['offset'], min(30 + 1200 + e['csize'], self.total - e['offset']))
            if blob[:4] != b'PK\x03\x04':
                raise Permanent('zip member header not where the directory says')
            nlen, elen = struct.unpack('<HH', blob[26:30])
            raw = blob[30 + nlen + elen:30 + nlen + elen + e['csize']]
            if len(raw) == e['csize']:
                data = zlib.decompress(raw, -15) if e['method'] == 8 else bz2.decompress(raw) if e['method'] == 12 else raw
                if zlib.crc32(data) & 0xFFFFFFFF != e['crc'] or len(data) != e['usize']:
                    raise Permanent('checksum of the zip member does not match')
                PROG.add_bytes(len(blob))
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest + '.tmp', 'wb') as out:
                    out.write(data)
                os.replace(dest + '.tmp', dest)
                return
        head = self.read(e['offset'], 30)
        if head[:4] != b'PK\x03\x04':
            raise Permanent('zip member header not where the directory says')
        nlen, elen = struct.unpack('<HH', head[26:30])
        start = e['offset'] + 30 + nlen + elen
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        pieces = []
        for i, (url, a, b) in enumerate(self.segments(start, start + e['csize'])):
            piece = '%s.z%d' % (dest, i)
            if not os.path.exists(piece):
                download(url, piece, span=(a, b))
            pieces.append(piece)
        crc = 0
        z = zlib.decompressobj(-15) if e['method'] == 8 else bz2.BZ2Decompressor() if e['method'] == 12 else None
        with open(dest + '.tmp', 'wb') as out:
            for piece in pieces:
                with open(piece, 'rb') as f:
                    for block in iter(lambda: f.read(1 << 20), b''):
                        data = z.decompress(block) if z else block
                        crc = zlib.crc32(data, crc)
                        out.write(data)
            if z and e['method'] == 8:
                data = z.flush()
                crc = zlib.crc32(data, crc)
                out.write(data)
        for piece in pieces:
            os.remove(piece)
        if crc & 0xFFFFFFFF != e['crc'] or os.path.getsize(dest + '.tmp') != e['usize']:
            os.remove(dest + '.tmp')
            raise Permanent('checksum of the zip member does not match')
        os.replace(dest + '.tmp', dest)


def hf_files(repo):
    """[(path, size, url)] of a Hugging Face dataset repository (public ones need no account).
    Every page of the listing; kept in the cache for a day."""
    cache = os.path.join(CACHE, 'hf', safe_name(repo.replace('/', '__')) + '.json')
    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 86400:
        with open(cache) as f:
            rows = json.load(f)
    else:
        rows, url = [], 'https://huggingface.co/api/datasets/%s/tree/main?recursive=true&limit=1000' % repo
        while url:
            for attempt in range(6):
                try:
                    with Slot(url):
                        with _open(url, timeout=120) as r:
                            page, link = json.loads(r.read().decode('utf-8')), r.headers.get('Link') or ''
                    break
                except NET_ERRORS + (ValueError,) as e:
                    if attempt == 5:
                        raise SourceDown('Hugging Face listing of %s: %s' % (repo, e))
                    time.sleep(5 + 10 * attempt)
            rows += [{'path': r['path'], 'size': (r.get('lfs') or {}).get('size', r.get('size', 0))} for r in page if r.get('type') == 'file']
            url = link[link.index('<') + 1:link.index('>')] if 'rel="next"' in link else None
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache + '.tmp', 'w') as f:
            json.dump(rows, f)
        os.replace(cache + '.tmp', cache)
    return [(r['path'], r['size'], 'https://huggingface.co/datasets/%s/resolve/main/%s' % (repo, urllib.parse.quote(r['path'])))
            for r in rows]


# ---------------------------------------------------------------- stems: songs with the true voice as its own file

MUSDB_REPO = 'SKirianov/musdb18hqaudios'     # the MUSDB18-HQ zip cut into 4 GB parts; the official host answers at 15 KB/s here
MUSDB_PAGE = 'https://zenodo.org/records/3338373'


def musdb_tasks(args):
    parts = sorted((p, n, u) for p, n, u in hf_files(MUSDB_REPO) if p.startswith('musdb18hq_part_'))
    rz = RemoteZip([(u, n) for _, n, u in parts], 'stems/musdb18hq.entries.json')
    # voice and mix for the test half (truth pairs); for the train half the voice alone, unless --big:
    # the line is slow and a second 3 GB of mixes buys nothing the test half does not already give
    entries = [e for e in rz.entries() if e['name'].endswith('/vocals.wav')
               or (e['name'].endswith('/mixture.wav') and (args.big or '/test/' in '/' + e['name']))]
    # the test half first (the truth test for the separator), voice before mix
    entries.sort(key=lambda e: ('/test/' not in '/' + e['name'], e['name'].rsplit('/', 1)[0], e['name'].endswith('mixture.wav')))
    log('stems: MUSDB18-HQ, %d voice and mix files wanted, %.1f GB to fetch (%.1f GB unpacked) of the %.1f GB archive' % (
        len(entries), sum(e['csize'] for e in entries) / 1e9, sum(e['usize'] for e in entries) / 1e9, rz.total / 1e9))
    PROG.set(candidates={'musdb18hq files': len(entries), 'GB': round(sum(e['usize'] for e in entries) / 1e9, 1)})
    for e in entries:
        subset, song, fname = (['', ''] + e['name'].split('/'))[-3:]
        key = 'hf:%s#%s' % (MUSDB_REPO, e['name'])
        dest = os.path.join(TEMP, 'stems', 'musdb18hq', subset, safe_name(song), fname)
        artist, _, title = song.partition(' - ')
        rec = {'key': key, 'file_url': 'https://huggingface.co/datasets/%s (parts read by byte range)' % MUSDB_REPO,
               'member': e['name'], 'page_url': MUSDB_PAGE, 'dataset': 'MUSDB18-HQ', 'subset': subset,
               'title': title or song, 'artist': artist if title else None,
               'licence': 'as the dataset states: non-commercial, research and education only; single tracks carry their own terms',
               'tags': ['musdb18hq', subset], 'bpm': None, 'language': None, 'sex': None, 'notes': None,
               'has_voice': 'yes', 'kind': 'stems', 'role': 'voice' if fname == 'vocals.wav' else 'mix',
               'voice_only': 'stated' if fname == 'vocals.wav' else 'no',
               'has_mix': fname == 'vocals.wav' and (args.big or subset == 'test'),
               'group': 'musdb18hq:%s/%s' % (subset, song)}
        yield (key, 'stems musdb %s/%s' % (subset, fname), (lambda e=e, dest=dest, rec=rec: (rz.get(e, dest), [finish_file(dest, rec)])[1]),
               e['usize'], 'voice of each song' if fname.startswith('vocals') else 'mix of each test song')


def src_stems(args):
    return run_source('stems', musdb_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- packs: free vocal sample packs (direct zips, no sign-up)

PACK_HOST = 'https://cdn.mos.musicradar.com/audio/samples/'
PACKS = [   # (zip name, page, sex of the singer as the pack states it, folders in the order wanted)
    ('musicradar-female-vocal-samples', 'https://www.musicradar.com/news/tech/free-female-vocal-samples', 'female',
     ['house - disco', 'trance', 'other', 'mor', 'rock', 'operaesque']),
    ('musicradar-vocal-adlib-samples', None, None, ['Ad Libs']),          # its FX and spoken Words folders are left out
]
PACK_LICENCE = 'as the page states: royalty-free for use in music, not to be passed on as samples'


def packs_tasks(args):
    for name, page, sex, folders in PACKS:
        url = PACK_HOST + name + '.zip'
        known = os.path.join(CACHE, 'packs', name + '.size')
        if os.path.exists(known):
            with open(known) as f:
                size = int(f.read().strip())
        else:
            with Slot(url):
                with _open(url, method='HEAD') as r:
                    size = int(r.headers['Content-Length'])
            os.makedirs(os.path.dirname(known), exist_ok=True)
            with open(known, 'w') as f:
                f.write(str(size))
        rz = RemoteZip([(url, size)], 'packs/%s.entries.json' % name)
        wanted = []
        for e in rz.entries():
            parts = e['name'].split('/')
            if '__MACOSX' in parts or ext_of(e['name']) not in AUDIO_EXT or len(parts) < 3 or parts[1] not in folders:
                continue
            wanted.append((folders.index(parts[1]), e['name'], e))
        wanted.sort(key=lambda w: w[:2])
        log('packs: %s, %d voice files wanted, %.0f MB of the %.0f MB zip' % (name, len(wanted), sum(w[2]['csize'] for w in wanted) / 1e6, size / 1e6))
        for _, member, e in wanted:
            parts = member.split('/')
            key = url + '#' + member
            dest = os.path.join(TEMP, 'packs', name, safe_name(parts[1]), safe_name('_'.join(parts[2:])))
            m = re.search(r'(\d{2,3})\s?bpm', member, re.I)
            rec = {'key': key, 'file_url': url, 'member': member, 'page_url': page, 'pack': name,
                   'title': parts[-1], 'artist': 'MusicRadar SampleRadar', 'licence': PACK_LICENCE,
                   'tags': ['sample pack', parts[1].lower().replace(' - ', ' ').replace(' ', '_')] + parts[1].lower().replace(' - ', ' ').split(),
                   'bpm': float(m.group(1)) if m and 60 <= float(m.group(1)) <= 200 else None, 'bpm_from': 'file name' if m else None,
                   'language': None, 'sex': sex, 'notes': None, 'has_voice': 'yes', 'kind': 'acapella', 'role': 'voice',
                   'voice_only': 'stated', 'group': 'packs:%s/%s' % (name, parts[1])}
            yield (key, 'packs %s' % parts[-1], (lambda e=e, dest=dest, rec=rec, rz=rz: (rz.get(e, dest), [finish_file(dest, rec)])[1]),
                   e['usize'], 'house, disco and trance phrases' if parts[1] in ('house - disco', 'trance') else 'other styles and ad-libs')


def src_packs(args):
    return run_source('packs', packs_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- sets: open sets of real singing, voice alone

NUS_REPO = 'guey-khala-mari/NUS-48E'      # 12 singers, 48 sung performances of 20 English songs, phone timings by hand


def sets_tasks(args):
    rows = hf_files(NUS_REPO)
    page = 'https://huggingface.co/datasets/' + NUS_REPO
    lic = 'as the corpus states: research use only'
    wanted = []
    for path, size, url in rows:
        parts = path.split('/')
        if len(parts) == 4 and parts[2] == 'sing' and parts[0] in ('corpus', 'whisper_align'):
            wanted.append((0 if path.endswith('.wav') else 1, path, size, url))
        elif path in ('README.md', 'SOURCE.txt', 'LICENSE', 'corpus/README.txt'):
            wanted.append((2, path, size, url))
    wanted.sort()
    log('sets: NUS-48E, %d sung recordings and %d text files wanted, %.2f GB' % (
        sum(1 for w in wanted if w[0] == 0), sum(1 for w in wanted if w[0] > 0), sum(w[2] for w in wanted) / 1e9))
    for rank, path, size, url in wanted:
        parts = path.split('/')
        dest = os.path.join(TEMP, 'sets', 'nus48e', *[safe_name(x) for x in parts])
        singer = parts[1] if len(parts) == 4 else None
        rec = {'key': url, 'file_url': url, 'page_url': page, 'dataset': 'NUS-48E', 'title': path, 'artist': singer,
               'singer': singer, 'licence': lic, 'tags': ['nus48e', 'studio'] + ([singer] if singer else []),
               'bpm': None, 'language': 'en', 'sex': None, 'has_voice': 'yes' if rank == 0 else None,
               'kind': 'acapella' if rank == 0 else 'text', 'role': 'voice' if rank == 0 else 'text',
               'voice_only': 'stated' if rank == 0 else 'no', 'group': 'nus48e:%s' % singer if singer else 'nus48e'}
        if rank == 0:
            rec['notes'] = 'phone timings made by hand are in the .txt beside it; word timings in whisper_align/%s/sing/%s.json' % (
                singer, parts[3].rsplit('.', 1)[0])
        yield url, 'sets nus48e %s' % path, (lambda url=url, dest=dest, rec=rec: (download(url, dest), [finish_file(dest, rec)])[1]), size, 'NUS-48E'


    # VocalSet: 20 trained singers (9 men, 11 women), scales, arpeggios and song excerpts in 17 techniques
    page = 'https://huggingface.co/datasets/' + VOCALSET_REPO
    # ... but only when nobody holds it: the model's own record (data-record/vocalset.jsonl) lists it as fetched
    held = os.path.exists(os.path.join(REC, 'vocalset.jsonl'))
    for path, size, url in ([] if held else sorted(hf_files(VOCALSET_REPO))):
        if path.endswith('.parquet'):
            yield (url, 'sets vocalset %s' % path, (lambda url=url, path=path, page=page: vocalset_fetch(url, path, page)), size, 'VocalSet')
    # M4Singer: 20 Mandarin studio singers, a folder each; 30 clips of every singer first
    page = 'https://huggingface.co/datasets/' + M4_REPO
    by = {}
    for path, size, url in hf_files(M4_REPO):
        parts = path.split('/')
        # only the set's own singers, named by voice type; the copy also holds a folder of slices of another
        # set (opencpop_slicer, 1,134 files), which is not what this entry says it fetches
        if len(parts) == 2 and ext_of(path) == 'wav' and re.match(r'(Soprano|Alto|Tenor|Bass)-\d+$', parts[0]):
            by.setdefault(parts[0], []).append((parts[1], size, url))
    order = []
    for singer, files in by.items():
        for n, (name, size, url) in enumerate(sorted(files)):
            order.append((n // 30, n, singer, name, size, url))
    for rnd, n, singer, name, size, url in sorted(order):
        voice = singer.split('-')[0]
        rec = {'key': url, 'file_url': url, 'page_url': page, 'dataset': 'M4Singer', 'title': name, 'artist': singer,
               'singer': 'M4Singer:' + singer, 'licence': 'not stated in the copy', 'tags': ['m4singer', 'studio', voice.lower()],
               'bpm': None, 'language': 'zh', 'sex': 'female' if voice in ('Soprano', 'Alto') else 'male' if voice in ('Tenor', 'Bass') else None,
               'has_voice': 'yes', 'kind': 'acapella', 'role': 'voice', 'voice_only': 'stated', 'group': 'm4singer:%s' % singer,
               'notes': 'sex from the voice type in the folder name; words and notes are not in this copy'}
        dest = os.path.join(TEMP, 'sets', 'm4singer', safe_name(singer), safe_name(name))
        yield (url, 'sets m4singer %s' % name[-30:], (lambda url=url, dest=dest, rec=rec: (download(url, dest), [finish_file(dest, rec)])[1]),
               size, 'M4Singer: first 30 clips of each singer' if rnd == 0 else 'M4Singer: the rest, 30 clips of each singer in turn')


VOCALSET_REPO = 'Bill13579/vocalset-mirror'    # the set as 6 parquet pieces; the first host (Zenodo) answers at 15 KB/s here
M4_REPO = 'AKRTR/m4singer'
PARQUET_AUDIO = r"""
import sys, os, json, re
import pyarrow.parquet as pq
src, out = sys.argv[1], sys.argv[2]
pf = pq.ParquetFile(src)
names = None
try:
    feats = json.loads(pf.schema_arrow.metadata[b'huggingface'])['info']['features']
    names = (feats.get('label') or {}).get('names')
except Exception:
    pass
os.makedirs(out, exist_ok=True)
n = 0
for batch in pf.iter_batches(batch_size=8):
    for row in batch.to_pylist():
        a = row.get('audio') or {}
        data = a.get('bytes')
        n += 1
        if not data:
            continue
        ext = 'wav' if data[:4] == b'RIFF' else 'flac' if data[:4] == b'fLaC' else 'ogg' if data[:4] == b'OggS' else \
            'mp3' if data[:3] == b'ID3' or data[:2] in (b'\xff\xfb', b'\xff\xf3') else None
        if not ext:
            continue
        base = re.sub(r'[^A-Za-z0-9._-]+', '_', os.path.basename(a.get('path') or ''))[:120]
        base = (base.rsplit('.', 1)[0] if '.' in base else base) or 'row'
        name = '%s__%06d.%s' % (base, n, ext)
        with open(os.path.join(out, name), 'wb') as f:
            f.write(data)
        label = row.get('label')
        print(json.dumps({'file': name, 'orig': a.get('path'), 'label': names[label] if names and isinstance(label, int) else label}))
"""


def vocalset_fetch(url, path, page):
    """One parquet piece: fetched, its clips written out as audio files by the collector's own
    Python (pyarrow, in models/gather/.venv), the piece deleted. Only audio comes out of it."""
    py = os.path.join(VENV, 'bin', 'python')
    if not os.path.exists(py):
        raise Permanent('models/gather/.venv is missing: python3 research/voice/tools/gather.py setup')
    shard = os.path.join(TEMP, 'sets', 'vocalset', '_piece', safe_name(os.path.basename(path)))
    out = os.path.join(TEMP, 'sets', 'vocalset', safe_name(os.path.basename(path).rsplit('.', 1)[0]))
    download(url, shard)
    zbytes, zsha = os.path.getsize(shard), sha1_of(shard)
    res = subprocess.run(['nice', '-n', '10', py, '-I', '-c', PARQUET_AUDIO, shard, out], capture_output=True, text=True)
    if res.returncode != 0:
        raise Permanent('the parquet piece could not be read: %s' % res.stderr.strip()[-200:])
    lines = []
    for l in res.stdout.split('\n'):
        if not l.strip():
            continue
        row = json.loads(l)
        m = re.match(r'([fm])(\d+)_', os.path.basename(row.get('orig') or ''))
        singer = (m.group(1) + m.group(2)) if m else None
        rec = {'key': url + '#' + row['file'], 'file_url': url, 'member': row.get('orig'), 'page_url': page, 'dataset': 'VocalSet',
               'title': row.get('orig') or row['file'], 'artist': singer, 'singer': 'VocalSet:%s' % singer if singer else None,
               'licence': 'CC BY 4.0, as the copy states', 'tags': ['vocalset', 'studio'] + ([row['label']] if row.get('label') else []),
               'technique': row.get('label'), 'bpm': None, 'language': None,
               'sex': {'f': 'female', 'm': 'male'}.get(m.group(1)) if m else None, 'has_voice': 'yes', 'kind': 'acapella', 'role': 'voice',
               'voice_only': 'stated', 'group': 'vocalset:%s' % (singer or 'unknown'), 'archive_bytes': zbytes, 'archive_sha1': zsha,
               'notes': 'singer and sex from the file name, technique from the label; scales, arpeggios, long tones and excerpts'}
        lines.append(finish_file(os.path.join(out, row['file']), rec))
    os.remove(shard)
    lines.append({'key': url, 'file_url': url, 'page_url': page, 'dataset': 'VocalSet', 'kind': 'archive', 'role': 'none', 'bytes': 0,
                  'path': None, 'archive_bytes': zbytes, 'archive_sha1': zsha, 'note': 'written out as %d audio files, piece deleted' % len(lines)})
    return lines


def src_sets(args):
    return run_source('sets', sets_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- Internet Archive net labels (full tracks)

IA_SEARCH = 'https://archive.org/advancedsearch.php'
IA_QUERIES = [   # (tier, has_voice, query): releases whose subjects name a voice first, then house of every kind
    (0, 'likely', 'collection:netlabels AND subject:("vocal house" OR "vocal" OR vocals) AND subject:(house OR dance OR garage OR disco)'),
    (1, 'unknown', 'collection:netlabels AND subject:("vocal house" OR "deep house" OR house OR garage OR "tech house")'),
]
IA_LOSSY = ('VBR MP3', 'MP3', '320Kbps MP3', '256Kbps MP3', '192Kbps MP3', '128Kbps MP3', 'Ogg Vorbis')


def ia_items(query):
    name = os.path.join(CACHE, 'archive', 'search-%s.json' % hashlib.sha1(query.encode()).hexdigest()[:10])
    if os.path.exists(name) and time.time() - os.path.getmtime(name) < 14 * 86400:
        with open(name) as f:
            return json.load(f)
    ids, page = [], 1
    while True:
        url = '%s?q=%s&fl%%5B%%5D=identifier&sort%%5B%%5D=downloads+desc&rows=500&page=%d&output=json' % (
            IA_SEARCH, urllib.parse.quote(query), page)
        docs = json.loads(fetch(url))['response']['docs']
        ids += [d['identifier'] for d in docs]
        if len(docs) < 500:
            break
        page += 1
    os.makedirs(os.path.dirname(name), exist_ok=True)
    with open(name + '.tmp', 'w') as f:
        json.dump(ids, f)
    os.replace(name + '.tmp', name)
    return ids


def ia_meta(ident):
    name = os.path.join(CACHE, 'archive', 'items', safe_name(ident) + '.json')
    if os.path.exists(name):
        with open(name) as f:
            return json.load(f)
    m = json.loads(fetch('https://archive.org/metadata/' + urllib.parse.quote(ident)))
    os.makedirs(os.path.dirname(name), exist_ok=True)
    with open(name + '.tmp', 'w') as f:
        json.dump(m, f)
    os.replace(name + '.tmp', name)
    return m


def _listed(v):
    return [str(x) for x in v] if isinstance(v, list) else [x.strip() for x in str(v or '').split(';') if x.strip()]


def ia_tracks(ident, tier, voice):
    """The tracks of one release as tasks: one compressed copy per track."""
    try:
        m = ia_meta(ident)
    except Permanent:
        return []
    out = []
    md = m.get('metadata') or {}
    tracks = {}
    for f in m.get('files') or []:
        # one file per track: the compressed copy the site offers (the line is slow), else the original
        if f.get('format') not in IA_LOSSY and not (f.get('source') == 'original' and ext_of(f.get('name', '')) in AUDIO_EXT):
            continue
        base = re.sub(r'\.\w+$', '', f.get('original') or f.get('name') or '')
        rank = IA_LOSSY.index(f['format']) if f.get('format') in IA_LOSSY else 50
        if base not in tracks or rank < tracks[base][0]:
            tracks[base] = (rank, f)
    for base, (rank, f) in sorted(tracks.items()):
        try:
            secs = float(f.get('length')) if ':' not in str(f.get('length')) else _secs(f.get('length'))
        except (TypeError, ValueError):
            secs = None
        size = int(f.get('size') or 0)
        if (secs and not 60 <= secs <= 900) or size > 60e6:
            continue                                   # jingles, and hour-long DJ sets of other people's records
        url = 'https://archive.org/download/%s/%s' % (urllib.parse.quote(ident), urllib.parse.quote(f['name']))
        dest = os.path.join(TEMP, 'archive', safe_name(ident), safe_name(f['name'].replace('/', '_')))
        rec = {'key': url, 'file_url': url, 'page_url': 'https://archive.org/details/' + ident,
               'title': f.get('title') or base, 'artist': f.get('artist') or f.get('creator') or md.get('creator'),
               'album': md.get('title'), 'released': md.get('date') or md.get('year'),
               'licence': md.get('licenseurl') or 'not stated', 'tags': _listed(md.get('subject'))[:40],
               'bpm': None, 'language': md.get('language') if isinstance(md.get('language'), str) else None, 'sex': None,
               'notes': None, 'has_voice': voice, 'voice_note': 'the release is tagged vocal' if tier == 0 else 'not stated',
               'kind': 'track', 'role': 'mix', 'group': 'archive:' + ident, 'tier': tier, 'site_sha1': f.get('sha1'),
               'site_format': f.get('format')}
        out.append((url, 'archive %s %s' % (ident, f['name'][:40]), (lambda url=url, dest=dest, rec=rec: archive_fetch(url, dest, rec)), size))
    return out


def archive_tasks(args):
    """Breadth first: the first track of every release of a tier, then their further tracks."""
    seen = set()
    for tier, voice, query in IA_QUERIES:
        ids = [x for x in ia_items(query) if x not in seen]
        seen |= set(ids)
        name = 'releases tagged vocal' if tier == 0 else 'house of every kind'
        log('archive: %d releases for tier %d (%s)' % (len(ids), tier, 'subjects name a voice' if tier == 0 else 'house of every kind'))
        for further in (False, True):
            part = '%s: %s' % (name, 'further tracks' if further else 'first track of each release')
            if getattr(args, 'only', None) and args.only not in part:
                continue                                   # a lane that wants another part: do not list these releases
            for ident in ids:
                if getattr(args, 'forecast', False) and not os.path.exists(os.path.join(CACHE, 'archive', 'items', safe_name(ident) + '.json')):
                    if not further:
                        yield ('archive-release:' + ident, 'release not listed yet', None, 0, 'releases not looked at yet')
                    continue
                tracks = ia_tracks(ident, tier, voice)
                for t in (tracks[1:] if further else tracks[:1]):
                    yield t + (part,)


def archive_fetch(url, dest, rec):
    download(url, dest)
    finish_file(dest, rec)
    if rec.get('site_sha1'):
        rec['sha1_matches_site'] = rec['site_sha1'] == rec['sha1']
    return [rec]


def src_archive(args):
    return run_source('archive', archive_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- GTSinger: the clips the model's own downloader leaves out

GTS_BASE = 'https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/'
GTS_LANGS = {'Spanish': 'es', 'Italian': 'it', 'German': 'de', 'French': 'fr', 'Japanese': 'ja', 'Korean': 'ko',
             'Chinese': 'zh', 'Russian': 'ru'}
GTS_OTHER = os.path.join(ROOT, 'TEMPORARY', 'own', 'data')      # where models/own/src/dl_all.sh keeps its share (read only)
GTS_OTHER_CAP = 500                                              # it takes the first 500 clips per singer of a seeded shuffle


def gts_meta(lang):
    """The dataset's own list for one language (phonemes, timings and notes of every clip are in it)."""
    for path in (os.path.join(GTS_OTHER, 'dl', 'gts_%s_meta.json' % lang), os.path.join(CACHE, 'gtsinger', '%s.json' % lang)):
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            with open(path, encoding='utf-8') as f:
                return json.load(f)
    path = os.path.join(CACHE, 'gtsinger', '%s.json' % lang)
    download(GTS_BASE + 'processed/%s/metadata.json' % lang, path)
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def gts_tasks(args):
    import random
    rows = []
    for lang, code in GTS_LANGS.items():
        items = {i['wav_fn']: i for i in gts_meta(lang)}
        fns = list(i['wav_fn'] for i in gts_meta(lang))
        random.Random(1).shuffle(fns)                 # the same shuffle as the other downloader: the first 500 are its share
        seen = {}
        for fn in fns:
            singer = fn.split('/')[1]
            seen[singer] = seen.get(singer, 0) + 1
            if seen[singer] <= GTS_OTHER_CAP or '..' in fn or os.path.exists(os.path.join(GTS_OTHER, 'gts', fn)):
                continue
            voice_type = singer.split('-')[1] if singer.count('-') >= 1 else ''
            sex = 'female' if voice_type in ('Soprano', 'Alto', 'Mezzo') else 'male' if voice_type in ('Tenor', 'Bass', 'Baritone') else None
            # Spanish women, Spanish men, then men of every language taking turns, then the remaining women
            tier = (0 if sex == 'female' else 1) if code == 'es' else 2 if sex == 'male' else 3
            more = seen[singer] - GTS_OTHER_CAP
            rows.append((((more - 1) // 60, tier, singer, more), fn, items[fn], singer, sex, code))
    rows.sort(key=lambda r: r[0])
    per = {}
    for r in rows:
        k = (r[0][1], r[3])
        per[k] = per.get(k, 0) + 1
    log('gtsinger-more: %d clips beyond the %d per singer already taken by the model\'s downloader: %s' % (
        len(rows), GTS_OTHER_CAP, ', '.join('%s %d' % (k[1], v) for k, v in sorted(per.items()))))
    PROG.set(candidates={'%d %s' % k: v for k, v in sorted(per.items())})
    for (_, _, _, more), fn, it, singer, sex, code in rows:
        url = GTS_BASE + fn
        dest = os.path.join(TEMP, 'gtsinger', *fn.split('/'))
        tech = [t[:-5] for t in ('mix_tech', 'falsetto_tech', 'breathy_tech', 'pharyngeal_tech', 'vibrato_tech', 'glissando_tech')
                if any(it.get(t) or [])] if isinstance(it.get('mix_tech'), list) else []
        rec = {'key': url, 'file_url': url, 'page_url': 'https://huggingface.co/datasets/GTSinger/GTSinger', 'dataset': 'GTSinger',
               'title': it.get('item_name') or fn, 'artist': singer, 'singer': singer, 'wav_fn': fn,
               'licence': 'not stated in the dataset card', 'language': code, 'sex': sex, 'sex_from': 'voice type in the singer id',
               'accent': 'not stated', 'tags': ['gtsinger', 'studio', singer] + [str(it.get(k)) for k in ('singing_method', 'emotion', 'pace', 'range') if it.get(k)] + tech,
               'bpm': None, 'has_voice': 'yes', 'kind': 'acapella', 'role': 'voice', 'voice_only': 'stated', 'group': 'gtsinger:' + singer,
               'notes': 'phonemes, timings and notes of this clip are in the dataset\'s processed/%s/metadata.json under its item name' % [k for k, v in GTS_LANGS.items() if v == code][0]}
        yield (url, 'gtsinger %s' % fn[-60:], (lambda url=url, dest=dest, rec=rec: gts_fetch(url, dest, rec)),
               sum(it.get('ph_durs') or []) * 132000, 'first 60 more clips of each singer' if more <= 60 else 'the rest, 60 clips of each singer in turn')


def gts_fetch(url, dest, rec):
    download(url, dest)
    with open(dest, 'rb') as f:
        if f.read(4) != b'RIFF':
            os.remove(dest)
            raise Permanent('not a WAV file')
    return [finish_file(dest, rec)]


def src_gtsinger(args):
    return run_source('gtsinger-more', gts_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- speech: accents with labels, as extra real voices

SLR_MIRRORS = ['https://openslr.elda.org/resources/', 'https://openslr.trmal.net/resources/', 'https://www.openslr.org/resources/']
SLR_LICENCE = 'CC BY-SA 4.0, as the resource page states'
L2_REPO = 'https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/resolve/main/'
# (address, dataset, accent as the source states it, sex, language, hours wanted at most, page)
SPEECH_SETS = [
    (L2_REPO + 'MBMPS.zip', 'L2-ARCTIC', 'Spanish first language, speaking English', 'female', 'en', 5, None),
    (L2_REPO + 'NJS.zip', 'L2-ARCTIC', 'Spanish first language, speaking English', 'female', 'en', 5, None),
    (L2_REPO + 'EBVS.zip', 'L2-ARCTIC', 'Spanish first language, speaking English', 'male', 'en', 5, None),
    (L2_REPO + 'ERMS.zip', 'L2-ARCTIC', 'Spanish first language, speaking English', 'male', 'en', 5, None),
    ('70/en_ng_male.zip', 'OpenSLR 70', 'Nigerian English', 'male', 'en', 5, 'https://www.openslr.org/70/'),
    ('70/en_ng_female.zip', 'OpenSLR 70', 'Nigerian English', 'female', 'en', 5, 'https://www.openslr.org/70/'),
    ('83/southern_english_male.zip', 'OpenSLR 83', 'Southern English (England)', 'male', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/southern_english_female.zip', 'OpenSLR 83', 'Southern English (England)', 'female', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/northern_english_male.zip', 'OpenSLR 83', 'Northern English (England)', 'male', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/northern_english_female.zip', 'OpenSLR 83', 'Northern English (England)', 'female', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/midlands_english_male.zip', 'OpenSLR 83', 'Midlands English (England)', 'male', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/midlands_english_female.zip', 'OpenSLR 83', 'Midlands English (England)', 'female', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/welsh_english_male.zip', 'OpenSLR 83', 'Welsh English', 'male', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/welsh_english_female.zip', 'OpenSLR 83', 'Welsh English', 'female', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/scottish_english_male.zip', 'OpenSLR 83', 'Scottish English', 'male', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/scottish_english_female.zip', 'OpenSLR 83', 'Scottish English', 'female', 'en', 5, 'https://www.openslr.org/83/'),
    ('83/irish_english_male.zip', 'OpenSLR 83', 'Irish English', 'male', 'en', 5, 'https://www.openslr.org/83/'),
    ('72/es_co_female.zip', 'OpenSLR 72', 'Colombian Spanish', 'female', 'es', 1, 'https://www.openslr.org/72/'),
    ('73/es_pe_female.zip', 'OpenSLR 73', 'Peruvian Spanish', 'female', 'es', 1, 'https://www.openslr.org/73/'),
    ('75/es_ve_female.zip', 'OpenSLR 75', 'Venezuelan Spanish', 'female', 'es', 1, 'https://www.openslr.org/75/'),
    ('74/es_pr_female.zip', 'OpenSLR 74', 'Puerto Rican Spanish', 'female', 'es', 1, 'https://www.openslr.org/74/'),
    ('71/es_cl_female.zip', 'OpenSLR 71', 'Chilean Spanish', 'female', 'es', 1, 'https://www.openslr.org/71/'),
    ('61/es_ar_female.zip', 'OpenSLR 61', 'Argentinian Spanish', 'female', 'es', 1, 'https://www.openslr.org/61/'),
    ('72/es_co_male.zip', 'OpenSLR 72', 'Colombian Spanish', 'male', 'es', 1, 'https://www.openslr.org/72/'),
    ('73/es_pe_male.zip', 'OpenSLR 73', 'Peruvian Spanish', 'male', 'es', 1, 'https://www.openslr.org/73/'),
    ('75/es_ve_male.zip', 'OpenSLR 75', 'Venezuelan Spanish', 'male', 'es', 1, 'https://www.openslr.org/75/'),
    ('71/es_cl_male.zip', 'OpenSLR 71', 'Chilean Spanish', 'male', 'es', 1, 'https://www.openslr.org/71/'),
    ('61/es_ar_male.zip', 'OpenSLR 61', 'Argentinian Spanish', 'male', 'es', 1, 'https://www.openslr.org/61/'),
]


def _remote_size(urls):
    """The first address that answers, and the file's size."""
    err = None
    for url in urls:
        try:
            with Slot(url):
                with _open(url, method='HEAD', timeout=40) as r:
                    return url, int(r.headers['Content-Length'])
        except NET_ERRORS as e:
            err = e
    raise SourceDown('no mirror answers: %s' % err)


def speech_tasks(args):
    """Per accent and sex: every speaker's first clips before anybody's later ones, up to the hours
    wanted. First twenty minutes of every set, then the rest, so all accents arrive early."""
    sets = []
    for addr, dataset, accent, sex, lang, cap, page in SPEECH_SETS:
        name = addr.rsplit('/', 1)[-1][:-4]
        cache = 'speech/%s.entries.json' % name
        where = os.path.join(CACHE, 'speech', name + '.where.json')
        if getattr(args, 'forecast', False) and not (os.path.exists(where) and os.path.exists(os.path.join(CACHE, cache))):
            sets.append((name, dataset, accent, sex, lang, page, None, None, [], [], 0))
            continue
        try:
            if os.path.exists(where) and os.path.exists(os.path.join(CACHE, cache)):
                with open(where) as f:
                    url, size = json.load(f)
            else:
                url, size = _remote_size([addr] if addr.startswith('http') else [m + addr for m in SLR_MIRRORS])
                os.makedirs(os.path.dirname(where), exist_ok=True)
                with open(where, 'w') as f:
                    json.dump([url, size], f)
            rz = RemoteZip([(url, size)], cache)
            entries = rz.entries()
        except (SourceDown, Permanent) as e:
            log('speech: %s could not be listed: %s' % (name, e))
            continue
        by = {}
        texts = []
        for e in entries:
            base = e['name'].rsplit('/', 1)[-1]
            if '__MACOSX' in e['name'] or base.startswith('.'):
                continue
            if ext_of(base) == 'wav' and '/annotation/' not in '/' + e['name']:
                speaker = name if dataset == 'L2-ARCTIC' else '_'.join(base.split('_')[:2])
                by.setdefault(speaker, []).append(e)
            elif base.lower() in ('line_index.csv', 'line_index.tsv', 'license', 'readme.md', 'readme.txt') or base.startswith('line_index'):
                texts.append(e)
        for files in by.values():
            files.sort(key=lambda e: e['name'])
        picked, secs, i = [], 0.0, 0
        while secs < cap * 3600 and any(i < len(v) for v in by.values()):
            for speaker in sorted(by):
                if i < len(by[speaker]) and secs < cap * 3600:
                    e = by[speaker][i]
                    est = e['usize'] / (88200.0 if dataset == 'L2-ARCTIC' else 96000.0)
                    picked.append((secs, speaker, e))
                    secs += est
            i += 1
        sets.append((name, dataset, accent, sex, lang, page, url, rz, picked, texts, len(by)))
        log('speech: %s, %s %s: %d speakers, %d clips wanted, about %.1f hours' % (dataset, accent, sex, len(by), len(picked), secs / 3600))
    for phase in (0, 1):
        for name, dataset, accent, sex, lang, page, url, rz, picked, texts, n_speakers in sets:
            if url is None:
                if phase == 0:
                    yield ('speech-set:' + name, 'set not listed yet', None, 0, 'sets not listed yet')
                continue
            group = 'speech:%s' % name
            base = {'file_url': url, 'page_url': page or 'https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0',
                    'dataset': dataset, 'licence': SLR_LICENCE if dataset.startswith('OpenSLR') else 'CC BY-NC 4.0, as the copy states',
                    'language': lang, 'sex': sex, 'accent': accent, 'tags': ['speech', dataset], 'bpm': None, 'group': group}
            part = '%s: %s' % ('accented English' if lang == 'en' else 'Latin American Spanish', 'first 20 minutes of each accent and sex' if phase == 0 else 'the rest, up to the hours wanted')
            if phase == 0:
                for e in texts:
                    dest = os.path.join(TEMP, 'speech', name, safe_name(e['name'].replace('/', '_')))
                    rec = dict(base, key=url + '#' + e['name'], member=e['name'], title=e['name'], kind='text', role='text', has_voice=None, voice_only='no')
                    yield (rec['key'], 'speech %s %s' % (name, e['name'][-30:]), (lambda e=e, dest=dest, rec=rec, rz=rz: (rz.get(e, dest), [finish_file(dest, rec)])[1]), e['usize'], part)
            for at, speaker, e in picked:
                if (at < 1200) != (phase == 0):
                    continue
                dest = os.path.join(TEMP, 'speech', name, safe_name(e['name'].replace('/', '_')))
                rec = dict(base, key=url + '#' + e['name'], member=e['name'], title=e['name'].rsplit('/', 1)[-1], artist=None,
                           speaker='%s:%s' % (dataset, speaker), kind='speech', role='voice', has_voice='yes', voice_only='stated',
                           notes='spoken, not sung; the words are in the line index or prompt list fetched beside it')
                yield (rec['key'], 'speech %s %s' % (name, e['name'][-30:]), (lambda e=e, dest=dest, rec=rec, rz=rz: (rz.get(e, dest), [finish_file(dest, rec)])[1]), e['usize'], part)
    if not args.dry or getattr(args, 'forecast', False):
        url = L2_REPO + 'PROMPTS'
        dest = os.path.join(TEMP, 'speech', 'l2arctic_PROMPTS.txt')
        rec = {'key': url, 'file_url': url, 'page_url': 'https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0', 'dataset': 'L2-ARCTIC',
               'title': 'PROMPTS', 'licence': 'CC BY-NC 4.0, as the copy states', 'language': 'en', 'kind': 'text', 'role': 'text', 'group': 'speech:l2arctic'}
        yield url, 'speech l2arctic prompts', (lambda: (download(url, dest), [finish_file(dest, rec)])[1]), 77059, 'accented English: first 20 minutes of each accent and sex'


def src_speech(args):
    return run_source('speech', speech_tasks(args), args, workers=JOB_CONNECTIONS)


# ---------------------------------------------------------------- queue and status

HOUSE_WORDS = ('house', 'deephouse', 'deep_house', 'garage', 'techhouse', 'electrohouse', 'club', 'dance', 'edm',
               'eurodance', 'disco', 'techno', 'trance', 'electro', 'bpm_120_125', 'bpm_125_130')


def style_rank(r):
    tags = [str(t).lower().replace(' ', '_') for t in (r.get('tags') or [])]
    for i, w in enumerate(HOUSE_WORDS):
        if any(w == t or (i < 6 and w in t) for t in tags):
            return i
    try:
        if r.get('bpm') and 118 <= float(r['bpm']) <= 132:
            return len(HOUSE_WORDS)
    except (TypeError, ValueError):
        pass
    if any(t in ('electronic', 'electronica', 'pop', 'soul', 'rnb') for t in tags):
        return len(HOUSE_WORDS) + 1
    return len(HOUSE_WORDS) + 5


def build_queue():
    rows = []
    seen = set()
    details = None
    for name in ['%s.jsonl' % m for m in MINE]:
        for r in read_jsonl(os.path.join(REC, name)):
            if not r.get('path') or r.get('kind') not in ('acapella', 'speech', 'stems', 'track') or r.get('key') in seen:
                continue
            seen.add(r.get('key'))
            if name == 'ccmixter.jsonl' and r.get('language'):      # early lines read the latin style tag as a language
                r['language'] = '+'.join(x for x in r['language'].split('+') if x != 'la') or 'not stated'
            if name == 'ccmixter.jsonl' and 'music_key' not in r:    # lines written before 12-28 01:30 lost the musical key
                if details is None:
                    details = CcDetails().have
                up = details.get(int(str(r.get('group', ':0')).split(':')[-1] or 0))
                r['music_key'] = cc_meta(up).get('music_key') if up else None
            # voice-only sung files first (acapellas and the true voice files of stems sets), then speech,
            # then full tracks; the mixes kept as truth pairs last, they are not training material
            is_voice = r['kind'] == 'acapella' or (r['kind'] == 'stems' and r.get('role') == 'voice')
            kind_rank = 0 if is_voice else 1 if r['kind'] == 'speech' else 3 if r['kind'] == 'track' else 4
            src_rank = {'ccmixter': 0, 'stems': 1, 'packs': 3, 'gtsinger-more': 4}.get(name[:-6], 2 if r.get('dataset') != 'M4Singer' else 5)
            voice_rank = {'yes': 0, 'likely': 1, 'unknown': 2}.get(r.get('has_voice'), 2)
            sure_rank = {'stated': 0, 'named': 1}.get(r.get('voice_only'), 2) if r['kind'] == 'acapella' else 0
            rap = 1 if any(t in ('rap', 'hip_hop') for t in (r.get('tags') or [])) else 0
            wide = 0 if (r.get('accent_hint') or r.get('accent', 'not stated') != 'not stated' or r.get('sex') == 'male'
                         or r.get('language') not in (None, 'not stated', 'en')) else 1
            rows.append(((kind_rank, src_rank if kind_rank == 0 else 0, wide, voice_rank if kind_rank == 3 else 0, rap,
                          r.get('tier', 9) if kind_rank == 3 else 0, style_rank(r), sure_rank), r))
    rows.sort(key=lambda x: x[0])
    tmp = os.path.join(REC, 'queue.jsonl.%d.tmp' % os.getpid())
    with open(tmp, 'w') as f:
        for i, (_, r) in enumerate(rows):
            f.write(json.dumps({
                'n': i + 1, 'path': r['path'], 'kind': r['kind'], 'role': r.get('role'), 'source': r.get('source'),
                'group': r.get('group'), 'has_voice': r.get('has_voice'), 'voice_only': r.get('voice_only'),
                'has_mix': r.get('has_mix', False), 'seconds': r.get('seconds'), 'bpm': r.get('bpm'), 'key': r.get('music_key'),
                'dataset': r.get('dataset'), 'who': r.get('singer') or r.get('speaker') or r.get('uploader') or r.get('artist'),
                'language': r.get('language') or 'not stated', 'sex': r.get('sex') or 'not stated',
                'accent': r.get('accent') or 'not stated', 'accent_hint': r.get('accent_hint'),
                'lyrics_in_notes': r.get('lyrics_in_notes'),
                'style_rank': style_rank(r), 'sha1': r.get('sha1'), 'on_disk': os.path.exists(os.path.join(ROOT, r['path'])),
            }, ensure_ascii=False) + '\n')
    os.replace(tmp, os.path.join(REC, 'queue.jsonl'))
    return len(rows)


_queue_at = [0.0]


def write_queue(every=0):
    if every and time.time() - _queue_at[0] < every:
        return
    _queue_at[0] = time.time()
    try:
        n = build_queue()
        if not every:
            log('queue.jsonl rewritten:', n, 'files')
    except OSError as e:
        log('queue not written:', e)


def job_alive():
    try:
        with open(os.path.join(REC, 'gather.lock')) as f:
            pid = int(f.read().split()[0])
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError, IndexError):
        return 0


def status():
    print('%-13s %7s %8s %8s %9s %7s %7s %7s   %s' % ('source', 'files', 'hours', 'GB', 'acapella', 'speech', 'stems', 'track', 'on disk GB'))
    tot = [0, 0.0, 0.0]
    for name in ['%s.jsonl' % m for m in MINE]:
        if not os.path.exists(os.path.join(REC, name)):
            continue
        n = secs = size = disk = 0
        kinds, seen = {}, set()
        for r in read_jsonl(os.path.join(REC, name)):
            if not r.get('path') or r.get('key') in seen:
                continue
            seen.add(r.get('key'))
            n += 1
            secs += r.get('seconds') or 0
            size += r.get('bytes') or 0
            kinds[r.get('kind')] = kinds.get(r.get('kind'), 0) + 1
            p = os.path.join(ROOT, r['path'])
            if os.path.exists(p):
                disk += os.path.getsize(p)
        print('%-13s %7d %8.1f %8.2f %9d %7d %7d %7d   %.2f' % (name[:-6], n, secs / 3600, size / 1e9, kinds.get('acapella', 0),
                                                                 kinds.get('speech', 0), kinds.get('stems', 0), kinds.get('track', 0), disk / 1e9))
        tot[0] += n
        tot[1] += secs
        tot[2] += size
    print('%-13s %7d %8.1f %8.2f' % ('total', tot[0], tot[1] / 3600, tot[2] / 1e9))
    print('TEMPORARY/web holds %.2f GB (limit %d GB)' % (tree_bytes(TEMP) / 1e9, CAP_BYTES // 10**9))
    fails = {}
    for r in read_jsonl(os.path.join(REC, 'failed.jsonl')):
        fails[r.get('source')] = fails.get(r.get('source'), 0) + 1
    if fails:
        print('failed attempts:', ', '.join('%s %d' % kv for kv in sorted(fails.items())))
    pid = job_alive()
    print('job:', 'running, pid %d' % pid if pid else 'not running')
    for name in sorted(os.listdir(REC)):
        if not re.match(r'progress-[\w-]+\.json$', name):
            continue
        try:
            with open(os.path.join(REC, name)) as f:
                p = json.load(f)
            print('progress %s (%s): new %s, skipped %s, failed %s, %.3f GB this run, %s MB/s, in flight %s. %s' % (
                p.get('source'), p.get('updated'), p.get('new_files'), p.get('skipped'), p.get('failed'),
                (p.get('bytes_this_run') or 0) / 1e9, p.get('MB_per_s'), len(p.get('doing') or []), p.get('note') or ''))
        except (OSError, ValueError):
            pass


def people_lines():
    """The short count for the top of the notes: how many different people have a voice-only file on
    disk, by sex, language and accent as the sources state them. Counts, no names."""
    who, order = {}, []

    def add(row, person, sex, lang, accent, hint, secs):
        if row not in order:
            order.append(row)
        p = who.setdefault((row, person), {'sex': set(), 'lang': set(), 'accent': set(), 'hint': set(), 'secs': 0.0})
        p['sex'] |= {x for x in str(sex or '').split('+') if x in ('female', 'male')}
        p['lang'] |= {x for x in str(lang or '').split('+') if x and x not in ('not stated', 'la')}   # 'la' was the latin style tag
        if accent and accent != 'not stated':
            p['accent'].add(accent)
        p['hint'] |= {x.strip() for x in str(hint or '').replace(' (from the tags)', '').split(';') if x.strip()}
        p['secs'] += secs or 0

    names = {'ccmixter': 'Sung: ccMixter (uploaders; the uploader is usually the singer)',
             'stems': 'Sung: MUSDB18-HQ (the artist of each song; many are bands)',
             'packs': 'Sung: sample packs (how many singers is not stated)',
             'gtsinger-more': 'Sung: GTSinger clips fetched here (singers the model already has)'}
    seen, tracks, track_artists = set(), 0, set()
    for name in MINE:
        for r in read_jsonl(os.path.join(REC, name + '.jsonl')):
            if r.get('key') in seen or not r.get('path'):
                continue
            seen.add(r.get('key'))
            if r.get('kind') == 'track':
                tracks += 1
                track_artists.add((name, r.get('artist') or r.get('uploader') or r.get('group')))
            if r.get('role') != 'voice':
                continue
            person = None if name == 'packs' else (r.get('singer') or r.get('speaker') or r.get('uploader') or r.get('artist') or r.get('group'))
            row = names.get(name) or ('Spoken: accented speech sets' if name == 'speech' else 'Sung: %s' % (r.get('dataset') or name))
            add(row, person, r.get('sex'), r.get('language'), r.get('accent'), r.get('accent_hint'), r.get('seconds'))

    def sexes(people):
        f = sum(1 for p in people if p['sex'] == {'female'})
        m = sum(1 for p in people if p['sex'] == {'male'})
        b = sum(1 for p in people if len(p['sex']) == 2)
        return f, m, b, len(people) - f - m - b

    old = names['gtsinger-more']
    out = ['Made %s; the job rewrites this every 15 minutes (by hand: `python3 research/voice/tools/gather.py forecast --write`). Different people with a '
           'voice-only file on disk, as the sources state them. Nothing here was listened to.' % time.strftime('%m-%d %H:%M'), '',
           '| Voice-only material on disk | Different people | Women | Men | Both on one upload | Sex not stated | Hours |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    total = [0, 0, 0, 0, 0, 0.0]
    # most people first; the packs (no count) and the singers the model already has last
    order.sort(key=lambda row: (row == old, row == names['packs'], -sum(1 for (r, _) in who if r == row), row))
    for row in order:
        people = [p for (r, person), p in who.items() if r == row]
        hours = sum(p['secs'] for p in people) / 3600
        if row == names['packs']:
            out.append('| %s | not stated | | | | | %.1f |' % (row, hours))
            total[5] += hours
            continue
        f, m, b, n = sexes(people)
        out.append('| %s | %d | %d | %d | %d | %d | %.1f |' % (row, len(people), f, m, b, n, hours))
        if row != old:
            total = [total[0] + len(people), total[1] + f, total[2] + m, total[3] + b, total[4] + n, total[5] + hours]
    out.append('| **All that the model did not have** | **%d** | %d | %d | %d | %d | %.1f |' % tuple(total))
    new = [p for (r, person), p in who.items() if r not in (old, names['packs'])]
    langs = {}
    for p in new:
        for x in p['lang']:
            langs[x] = langs.get(x, 0) + 1
    out += ['', 'Language stated: %s; not stated for %d. A person with files in two languages counts in both.' % (
        ', '.join('%s %d' % (k, v) for k, v in sorted(langs.items(), key=lambda x: (-x[1], x[0]))) or 'for nobody',
        sum(1 for p in new if not p['lang']))]
    acc = {}
    for p in new:
        for x in p['accent']:
            a = acc.setdefault(x, [0, 0, 0])
            a[0 if p['sex'] == {'female'} else 1 if p['sex'] == {'male'} else 2] += 1
    out.append('Accent stated (speakers only; no source states the accent of a singer): %s.' % (
        '; '.join('%s: %d women, %d men%s' % (k, v[0], v[1], ', %d not stated' % v[2] if v[2] else '') for k, v in sorted(acc.items())) or 'for nobody yet'))
    hints = {}
    for p in new:
        for x in p['hint']:
            h = hints.setdefault(x, [0, 0, 0])
            h[0 if p['sex'] == {'female'} else 1 if p['sex'] == {'male'} else 2] += 1
    out.append('Accent hints (a style or language tag on a sung upload, not a statement about the singer): %s.' % (
        '; '.join('%s: %d people (%d women, %d men)' % (k, sum(v), v[0], v[1]) for k, v in sorted(hints.items(), key=lambda x: -sum(x[1]))) or 'none yet'))
    held = []
    g = {}
    for r in read_jsonl(os.path.join(REC, 'gtsinger.jsonl')):         # the model agent's records, read only
        singer = r.get('singer') or ''
        kind = singer.split('-')[1] if singer.count('-') else ''
        g[singer] = 'f' if kind in ('Soprano', 'Alto') else 'm' if kind in ('Tenor', 'Bass') else '?'
    if g:
        held.append('GTSinger %d singers (%d women, %d men)' % (len(g), sum(1 for v in g.values() if v == 'f'), sum(1 for v in g.values() if v == 'm')))
    v = set()
    for r in read_jsonl(os.path.join(REC, 'vocalset.jsonl')):
        m = re.search(r'/(female|male)(\d+)/', r.get('file') or '')
        if m:
            v.add((m.group(1), m.group(2)))
    if v:
        held.append('VocalSet %d singers (%d women, %d men)' % (len(v), sum(1 for x in v if x[0] == 'female'), sum(1 for x in v if x[0] == 'male')))
    if held:
        out.append('Held by the model before, fetched by its own downloader and not counted above: %s.' % ', '.join(held))
    out.append('Not counted: %d full tracks by %d artists on disk. Who sings on them is unknown until the voice is taken out.' % (tracks, len(track_artists)))
    return out


def voices():
    """Voices by sex, language and accent: how many singers or speakers and how many hours. Voice-only
    files only (full tracks are not counted: nobody knows yet who sings on them). Counts, no names."""
    table = {}

    def add(where, sex, lang, accent, who, secs):
        k = (where, sex or 'not stated', lang or 'not stated', accent or 'not stated')
        t = table.setdefault(k, [set(), 0.0])
        t[0].add(who)
        t[1] += secs or 0

    for r in read_jsonl(os.path.join(REC, 'gtsinger.jsonl')):         # the model agent's record, read only
        singer = r.get('singer') or ''
        kind = singer.split('-')[1] if singer.count('-') else ''
        sex = 'female' if kind in ('Soprano', 'Alto') else 'male' if kind in ('Tenor', 'Bass') else None
        try:
            secs = float(r.get('seconds') or 0)
        except (TypeError, ValueError):
            secs = 0
        add('GTSinger, fetched by the model', sex, singer.split('-')[0].lower(), None, singer, secs)
    for r in read_jsonl(os.path.join(REC, 'vocalset.jsonl')):         # the model agent's record, read only
        m = re.search(r'/(female|male)(\d+)/', r.get('file') or '')
        try:
            secs = float(r.get('seconds') or 0)
        except (TypeError, ValueError):
            secs = 0
        add('VocalSet, fetched by the model', m.group(1) if m else None, None, None, (m.group(1) + m.group(2)) if m else None, secs)
    seen = set()
    for name in MINE:
        for r in read_jsonl(os.path.join(REC, name + '.jsonl')):
            if r.get('key') in seen or not r.get('path') or r.get('role') != 'voice':
                continue
            seen.add(r.get('key'))
            who = r.get('singer') or r.get('speaker') or r.get('uploader') or r.get('artist') or r.get('group')
            accent = r.get('accent') if r.get('accent', 'not stated') != 'not stated' else (
                'hint: ' + r['accent_hint'].replace(' (from the tags)', '') if r.get('accent_hint') else None)
            if name == 'ccmixter' and r.get('language'):
                r['language'] = '+'.join(x for x in r['language'].split('+') if x != 'la') or 'not stated'
            if name == 'packs':
                who = None
            add({'gtsinger-more': 'GTSinger, fetched here', 'packs': 'sample packs', 'ccmixter': 'ccMixter',
                 'stems': 'MUSDB18-HQ voices', 'speech': 'speech: %s' % r.get('dataset')}.get(name, name)
                if name != 'sets' else r.get('dataset') or 'NUS-48E',
                r.get('sex'), r.get('language'), accent, who, r.get('seconds'))
    print('| Where | Sex | Language | Accent | Singers or speakers | Hours |')
    print('| --- | --- | --- | --- | --- | --- |')
    for k in sorted(table, key=lambda k: (k[0], k[2], k[1], k[3])):
        people, secs = table[k]
        print('| %s | %s | %s | %s | %s | %.1f |' % (k[0], k[1], k[2], k[3], len(people) if people != {None} else 'not stated', secs / 3600))


ASSUMED_RATE = {'archive': 0.055e6, 'sets': 0.45e6, 'gtsinger-more': 0.45e6, 'stems': 0.45e6, 'packs': 0.2e6,
                'jamendo': 0.3e6, 'speech': 0.15e6, 'ccmixter': 0.15e6}     # bytes a second, from earlier measurements here


def recent_rate(source):
    """Bytes a second of the source's current run (at most its last twenty minutes), from the
    record's own times. None when the run is too young to say."""
    start = 0
    try:
        with open(os.path.join(REC, 'progress-%s.json' % source)) as f:
            start = time.mktime(time.strptime(json.load(f)['started'], '%Y-%m-%dT%H:%M:%S'))
    except (OSError, ValueError, KeyError):
        pass
    rows = []
    for r in read_jsonl(os.path.join(REC, source + '.jsonl')):
        if r.get('fetched') and r.get('path'):
            try:
                rows.append((time.mktime(time.strptime(r['fetched'], '%Y-%m-%dT%H:%M:%S')), r.get('bytes') or 0))
            except ValueError:
                pass
    rows.sort()
    if not rows:
        return None
    win = [x for x in rows if x[0] >= max(rows[-1][0] - 1200, start)]
    if len(win) < 3:
        return None
    span = win[-1][0] - win[0][0]
    return sum(b for _, b in win[1:]) / span if span >= 120 else None


MILESTONES = [
    ('Every ccMixter uploader once: house and dance first, then every other sung style (a new singer with almost every file)',
     [('ccmixter', 'first acapella of each uploader: house'), ('ccmixter', 'first acapella of each uploader: electronic'),
      ('ccmixter', 'first acapella of each uploader: other'), ('ccmixter', 'first acapella of each uploader: voice files')]),
    ('Every house, dance and regional acapella of ccMixter (second and later ones of the same uploaders)', [('ccmixter', 'further acapellas: house')]),
    ('Every sung acapella of ccMixter in a compressed copy', [('ccmixter', 'further acapellas')]),
    ('Jamendo tracks with a voice tag in regional, house and dance styles', [('jamendo', 'voice tag')]),
    ('House releases tagged vocal on the Internet Archive', [('archive', 'releases tagged vocal')]),
    ('True voice files of the 150 MUSDB18-HQ songs and the 12 NUS-48E singers', [('stems', 'voice of each song'), ('sets', 'NUS')]),
    ('30 clips of each of the 20 M4Singer singers', [('sets', 'M4Singer: first')]),
    ('First 20 minutes of every accent and sex (speech)', [('speech', 'first 20 minutes')]),
]


def steady_rate(src):
    """(bytes a second, how it is known). A run that has gone ten minutes is measured from its own
    byte count; a younger run uses the last such measurement (kept in data-record/rates.json),
    so a restart does not swing the forecast; a source that never ran uses an assumed rate."""
    path = os.path.join(REC, 'rates.json')
    try:
        with open(path) as f:
            kept = json.load(f)
    except (OSError, ValueError):
        kept = {}
    try:
        with open(os.path.join(REC, 'progress-%s.json' % src)) as f:
            d = json.load(f)
        t0, t1 = [time.mktime(time.strptime(d[k], '%Y-%m-%dT%H:%M:%S')) for k in ('started', 'updated')]
        if t1 - t0 >= 600 and d.get('bytes_this_run', 0) > 20e6 and (time.time() - t1 < 120 or 'finished' in (d.get('note') or '') or 'stop' in (d.get('note') or '')):
            kept[src] = [d['bytes_this_run'] / (t1 - t0), time.strftime('%m-%d %H:%M', time.localtime(t1))]
            with open(path + '.tmp', 'w') as f:
                json.dump(kept, f)
            os.replace(path + '.tmp', path)
    except (OSError, ValueError, KeyError):
        pass
    if src in kept:
        return kept[src][0], '%.2f MB/s (measured %s)' % (kept[src][0] / 1e6, kept[src][1][-5:])
    rate = recent_rate(src)
    if rate:
        return rate, '%.2f MB/s' % (rate / 1e6)
    return ASSUMED_RATE.get(src, 0.2e6), '%.2f MB/s assumed' % (ASSUMED_RATE.get(src, 0.2e6) / 1e6)


def forecast_lines():
    """What is left per lane and when it ends at the measured rate. Nothing is fetched."""
    class A:
        limit, dry, retry, big, nolock, forecast = 0, True, False, False, True, True
    QUIET[0] = True
    failed = Failed()
    out = ['| Lane (connections) | Source | Part, in the order it is fetched | Files left | GB left | Rate | Done by |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    grand, last, shown, listed, done_by = 0, time.time(), set(), {}, {}
    for lane, conns, sources in LANES:
        t = time.time()
        for entry in sources:
            src, only = (entry.split(':', 1) + [None])[:2]
            if src not in TASKS:
                continue
            if src not in listed:
                rec, parts = Record(src), {}
                try:
                    for item in TASKS[src](A):
                        if rec.has(item[0]) or failed.count.get(item[0], 0) >= 2:
                            continue
                        c = parts.setdefault(item[4] if len(item) >= 5 else src, [0, 0])
                        c[0] += 1
                        c[1] += item[3] if len(item) >= 5 else 0
                except (SourceDown, Permanent, OSError) as e:
                    out.append('| %s | %s | could not be listed: %s | | | | |' % (lane, src, str(e)[:60]))
                listed[src] = parts
            rate, how = steady_rate(src)
            for part, (files, size) in listed[src].items():
                if (src, part) in shown or (only and only not in part):
                    continue
                shown.add((src, part))
                grand += size
                if size:
                    t += size / rate
                    done_by[(src, part)] = t
                    when = time.strftime('%m-%d %H:%M', time.localtime(t))
                else:
                    when = 'not sized yet'
                out.append('| %s (%d) | %s | %s | %d | %.2f | %s | %s |' % (lane, conns, src, part, files, size / 1e9, how, when))
        last = max(last, t)
    out.append('| all lanes | | | | %.1f | | %s |' % (grand / 1e9, time.strftime('%m-%d %H:%M', time.localtime(last))))
    head = ['Made %s by `python3 research/voice/tools/gather.py forecast`; the job rewrites it every 15 minutes. Rate: bytes over time of a run '
            'that has gone at least ten minutes; "assumed" where a source has not run yet. Times are this computer\'s clock.' % time.strftime('%m-%d %H:%M'), '',
            '| What is complete | When |', '| --- | --- |']
    for label, keys in MILESTONES:
        ts = [t for (src, part), t in done_by.items() if any(src == a and b in part for a, b in keys)]
        head.append('| %s | %s |' % (label, time.strftime('%m-%d %H:%M', time.localtime(max(ts))) if ts else 'already complete'))
    return head + [''] + out


def write_block(name, lines):
    """Replace the text between <!-- name --> and <!-- /name --> in the notes."""
    path = os.path.join(ROOT, 'research', 'voice', 'notes', 'sources.md')
    try:
        with open(path) as f:
            text = f.read()
        a, b = text.index('<!-- %s -->' % name), text.index('<!-- /%s -->' % name)
    except (OSError, ValueError):
        return False
    text = text[:a] + '<!-- %s -->\n' % name + '\n'.join(lines) + '\n' + text[b:]
    with open(path + '.tmp', 'w') as f:
        f.write(text)
    os.replace(path + '.tmp', path)
    return True


def forecast(write=False):
    lines = forecast_lines()
    if write:
        import io
        import contextlib
        write_block('forecast', lines)
        write_block('people', people_lines())
        for name, fn in (('status', status), ('voices', voices)):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                fn()
            text = [l for l in buf.getvalue().split('\n') if not l.startswith(('job:', 'progress ', 'failed attempts'))]
            write_block(name, ['Made %s.' % time.strftime('%m-%d %H:%M'), ''] + (['```'] + text + ['```'] if name == 'status' else text))
    else:
        print('\n'.join(lines))


# ---------------------------------------------------------------- main

TASKS = {'ccmixter': cc_tasks, 'jamendo': jam_tasks, 'stems': musdb_tasks, 'packs': packs_tasks, 'sets': sets_tasks,
         'archive': archive_tasks, 'gtsinger-more': gts_tasks, 'speech': speech_tasks}
SOURCES = {'ccmixter': src_ccmixter, 'jamendo': src_jamendo, 'stems': src_stems, 'packs': src_packs, 'sets': src_sets, 'archive': src_archive, 'gtsinger-more': src_gtsinger, 'speech': src_speech}


def take_lock():
    pid = job_alive()
    if pid and pid != os.getpid() and str(pid) != os.environ.get('GATHER_PARENT'):
        sys.exit('another gather job is running (pid %d); see data-record/progress.json' % pid)
    if not os.environ.get('GATHER_PARENT'):
        with open(os.path.join(REC, 'gather.lock'), 'w') as f:
            f.write('%d %s\n' % (os.getpid(), now()))


def run_all(args):
    """The one background job: every lane at once, each lane's sources in order, each source a fresh
    process. The plan is read again every minute, so a source or lane added to LANES while the job
    runs is picked up without a restart. A source that was stopped or went down is tried again."""
    me = os.path.abspath(__file__)
    finished, tries, wait_until, running = set(), {}, {}, {}
    lanes, read_at, noted = LANES, 0, time.time() - 600
    while True:
        asked = STOP.is_set() or os.path.exists(os.path.join(REC, 'STOP'))
        if time.time() - read_at > 60:
            read_at = time.time()
            try:
                lanes = json.loads(subprocess.run([sys.executable, me, 'plan'], capture_output=True, text=True).stdout)
            except ValueError:
                pass
        if time.time() - noted > 900:
            noted = time.time()
            subprocess.Popen(['nice', '-n', '15', sys.executable, me, 'forecast', '--write'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for lane in [x for x in running if x not in [l[0] for l in lanes]]:
            if running[lane][1].poll() is not None:
                log('all: %s ended with code %s (its lane left the plan)' % (running[lane][0], running[lane][1].returncode))
                running.pop(lane)
            elif STOP.is_set():
                running[lane][1].terminate()
        for lane, conns, sources in lanes:
            child = running.get(lane)
            if child and child[1].poll() is None:
                if STOP.is_set():
                    child[1].terminate()
                continue
            if child:
                name, code = child[0], child[1].returncode
                log('all: %s ended with code %s' % (name, code))
                running.pop(lane)
                if code == 0:
                    finished.add(name)
                elif code == 3:
                    asked = True
                    with open(os.path.join(REC, 'STOP'), 'w') as f:
                        f.write('disk limit reached %s\n' % now())
                else:
                    wait_until[name] = time.time() + (900 if code == 5 else 20)
            nxt = next((x for x in sources if x not in finished and tries.get(x, 0) < 30
                        and wait_until.get(x, 0) <= time.time()), None)
            if nxt and not asked:
                tries[nxt] = tries.get(nxt, 0) + 1
                env = dict(os.environ, GATHER_PARENT=str(os.getpid()), GATHER_CONNECTIONS=str(conns))
                log('all: lane %s starts %s with %d connections' % (lane, nxt, conns))
                running[lane] = (nxt, subprocess.Popen([sys.executable, me, nxt] + (['--retry'] if args.retry else [])
                                                       + (['--big'] if args.big else []), env=env))
        waiting = [x for _, _, src in lanes for x in src if x not in finished and tries.get(x, 0) < 30]
        if not running and (asked or not waiting):
            break
        time.sleep(5)
    log('all: ended; finished:', ' '.join(sorted(finished)) or 'nothing')


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('what')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--retry', action='store_true')
    ap.add_argument('--big', action='store_true', help='also take large and lossless files left out of the first pass')
    ap.add_argument('--write', action='store_true', help='with forecast: rewrite the tables in the notes')
    ap.add_argument('--nolock', action='store_true', help='for testing one source with --limit while the job runs')
    args = ap.parse_args()
    os.makedirs(REC, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    if args.what == 'status':
        return status()
    if args.what == 'plan':
        return print(json.dumps(LANES))
    if args.what == 'voices':
        return voices()
    if args.what == 'people':
        return print('\n'.join(people_lines()))
    if args.what == 'forecast':
        return forecast(args.write)
    if args.what == 'queue':
        return print('queue.jsonl:', build_queue(), 'files')
    if args.what == 'setup':
        os.makedirs(os.path.dirname(VENV), exist_ok=True)
        if not os.path.exists(os.path.join(VENV, 'bin', 'python')):
            subprocess.check_call(['uv', 'venv', VENV])
        return subprocess.check_call(['uv', 'pip', 'install', '--python', os.path.join(VENV, 'bin', 'python'), 'yt-dlp', 'pyarrow'])
    signal.signal(signal.SIGTERM, lambda *a: STOP.set())
    os.makedirs(TEMP, exist_ok=True)
    if not args.nolock:
        take_lock()
    if args.what == 'all':
        return run_all(args)
    args.only = None
    if ':' in args.what:
        args.what, args.only = args.what.split(':', 1)
    if args.what not in SOURCES:
        sys.exit('unknown source %r; known: %s' % (args.what, ' '.join(SOURCES)))
    lock = os.path.join(REC, 'lock-%s' % args.what)       # never two processes on one source: they would share .part files
    try:
        with open(lock) as f:
            other = int(f.read().split()[0])
        os.kill(other, 0)
        sys.exit('%s is already being fetched by pid %d' % (args.what, other))
    except (OSError, ValueError, IndexError):
        pass
    if not args.dry:
        with open(lock, 'w') as f:
            f.write('%d %s\n' % (os.getpid(), now()))
    BUDGET.used()
    try:
        stopped = SOURCES[args.what](args)
    finally:
        if not args.dry and os.path.exists(lock):
            os.remove(lock)
    write_queue()
    # 0 went through the whole source, 3 disk limit, 4 stopped on request, 5 the source is down
    sys.exit(0 if not stopped or stopped == 'limit reached' else 3 if stopped.startswith('disk limit')
             else 5 if stopped.startswith('source down') else 4)


if __name__ == '__main__':
    main()
