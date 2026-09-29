"""Small durable store. Only server-generated IDs become path components."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sqlite3
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(os.environ.get('BAGGAGE_STORAGE', ROOT / 'storage')).resolve()


@contextmanager
def connection():
    STORAGE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(STORAGE / 'studio.sqlite3', timeout=30)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize():
    with connection() as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE IF NOT EXISTS assets (id TEXT PRIMARY KEY, data TEXT NOT NULL)')
        db.execute('''CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL,
            payload TEXT NOT NULL, result TEXT, error TEXT, created REAL NOT NULL)''')


def new_id():
    return uuid.uuid4().hex


def directory(identifier):
    if not re.fullmatch(r'[a-f0-9]{32}', identifier):
        raise ValueError('Invalid asset identifier.')
    return STORAGE / identifier


def put_asset(identifier, data):
    with connection() as db:
        db.execute('INSERT INTO assets VALUES (?, ?)', (identifier, json.dumps(data)))


def asset(identifier):
    directory(identifier)
    with connection() as db:
        row = db.execute('SELECT data FROM assets WHERE id=?', (identifier,)).fetchone()
    if row is None:
        raise ValueError('Image was not found. Upload it again.')
    return json.loads(row['data'])


def new_job(kind, payload):
    identifier = new_id()
    with connection() as db:
        if db.execute("SELECT count(*) FROM jobs WHERE state IN ('queued','running')").fetchone()[0] >= 12:
            raise ValueError('The processing queue is full. Try again shortly.')
        db.execute('INSERT INTO jobs VALUES (?, ?, ?, ?, NULL, NULL, ?)',
                   (identifier, kind, 'queued', json.dumps(payload), time.time()))
    return get_job(identifier)


def get_job(identifier):
    directory(identifier)
    with connection() as db:
        row = db.execute('SELECT * FROM jobs WHERE id=?', (identifier,)).fetchone()
    if row is None:
        raise ValueError('Processing job was not found.')
    result = dict(row)
    result['result'] = json.loads(result['result']) if result['result'] else None
    del result['payload']
    return result


def claim():
    with connection() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created LIMIT 1").fetchone()
        if row:
            db.execute("UPDATE jobs SET state='running' WHERE id=?", (row['id'],))
            return dict(row)
    return None


def finish(identifier, result=None, error=None):
    with connection() as db:
        db.execute('UPDATE jobs SET state=?,result=?,error=? WHERE id=?',
                   ('failed' if error else 'succeeded', json.dumps(result), error, identifier))


def recover():
    with connection() as db:
        db.execute("UPDATE jobs SET state='failed',error='Processing was interrupted. Please retry.' WHERE state='running'")
