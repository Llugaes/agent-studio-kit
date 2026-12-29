"""Optional business-side storage. No Studio imports or default database."""
from contextlib import contextmanager
import asyncio
import json
import sqlite3
from typing import Protocol

def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)

async def _transaction(fn):
    # A cancelled coroutine cannot stop a database thread. Drain it before releasing the store.
    task = asyncio.create_task(asyncio.to_thread(fn))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class SessionStore(Protocol):
    async def edit(self, key, request, change):
        """Serialize by session. change(state, archived_result) returns (value, result_to_archive).
        Commit state and the optional immutable result together, or roll back on exception.
        Never call a model or a remote service inside change.
        """
        ...
    async def pending(self, prefix, limit=16):
        """List session keys with outstanding compression jobs for a namespace."""
        ...

class SQLStore:
    """One instance per business database. Pass a path or a PostgreSQL URI from the host."""
    def __init__(self, target):
        self.target = str(target)
        self.pg = self.target.startswith(('postgresql://', 'postgres://'))
        if not self.target or self.target == ':memory:' or ('://' in self.target and not self.pg):
            raise ValueError('Provide a business SQLite file or PostgreSQL URI')

    @contextmanager
    def _db(self):
        if self.pg:
            import psycopg
            with psycopg.connect(self.target, connect_timeout=5) as db:
                yield lambda sql, args=(): db.execute(sql.replace('?', '%s'), args)
        else:
            db = sqlite3.connect(self.target, timeout=5)
            try:
                with db:
                    db.execute('BEGIN IMMEDIATE')
                    yield db.execute
            finally:
                db.close()

    def install(self):
        """Run once at provisioning time, not during every runtime startup."""
        with self._db() as execute:
            execute('CREATE TABLE IF NOT EXISTS agent_session (key_id TEXT PRIMARY KEY, body TEXT NOT NULL, pending INTEGER NOT NULL)')
            execute('CREATE INDEX IF NOT EXISTS agent_pending ON agent_session (pending) WHERE pending=1')
            execute('CREATE TABLE IF NOT EXISTS agent_turn (key_id TEXT, request_id TEXT, body TEXT NOT NULL, PRIMARY KEY(key_id, request_id))')

    async def pending(self, prefix, limit=16):
        def query():
            with self._db() as execute:
                return [row[0] for row in execute('SELECT key_id FROM agent_session WHERE pending=1 AND key_id LIKE ? LIMIT ?', (prefix+'%',limit))]
        return await _transaction(query)

    async def pending_ready(self, prefix, revision, now, limit=16):
        """Filter before LIMIT so an occupied or backing-off batch cannot starve other sessions."""
        def query():
            if self.pg:
                rev = "body::jsonb->'job'->>'revision'"
                until = "CAST(body::jsonb->'job'->>'until' AS double precision)"
            else:
                rev = "json_extract(body, '$.job.revision')"
                until = "json_extract(body, '$.job.until')"
            with self._db() as execute:
                rows = execute(f"SELECT key_id FROM agent_session WHERE pending=1 AND key_id LIKE ? "
                               f"AND {rev}=? AND {until}<=? LIMIT ?", (prefix+'%', revision, now, limit))
                return [row[0] for row in rows]
        return await _transaction(query)

    async def history_range(self, key, first, last):
        """Read only missing summary material when the rolling view outran a worker."""
        def query():
            seq = "CAST(body::jsonb->'result'->>'seq' AS bigint)" if self.pg else "json_extract(body, '$.result.seq')"
            with self._db() as execute:
                rows = execute(f"SELECT body FROM agent_turn WHERE key_id=? AND {seq} BETWEEN ? AND ? ORDER BY {seq}",
                               (key, first, last))
                records = [json.loads(row[0]) for row in rows]
            return [dict(seq=r["result"]["seq"], user=r["text"], reply=r["result"]["answer"][:550])
                    for r in records]
        return await _transaction(query)

    async def edit(self, key, request, change):
        def txn():
            with self._db() as execute:
                execute("INSERT INTO agent_session VALUES (?, '{}', 0) ON CONFLICT DO NOTHING", (key,))
                lock = ' FOR UPDATE' if self.pg else ''
                state = json.loads(execute('SELECT body FROM agent_session WHERE key_id=?'+lock, (key,)).fetchone()[0])
                row = execute('SELECT body FROM agent_turn WHERE key_id=? AND request_id=?', (key, request)).fetchone() if request else None
                result, archive = change(state, json.loads(row[0]) if row else None)
                if archive is not None:
                    execute('INSERT INTO agent_turn VALUES (?,?,?)', (key, request, encode(archive)))
                execute('UPDATE agent_session SET body=?,pending=? WHERE key_id=?',
                        (encode(state), int(bool(state.get('job'))), key))
                return result
        return await _transaction(txn)
