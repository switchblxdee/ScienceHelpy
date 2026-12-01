"""Relay the sender outbox to a durable SQLite broker, then project its audit inbox."""

import argparse
from contextlib import closing, contextmanager
from dataclasses import asdict
import json
import logging
import os
from pathlib import Path
import sqlite3
from time import sleep, time

from . import EventStore, make_event
from .catalog import EVENT_STREAMS

log = logging.getLogger(__name__)


class PermanentError(ValueError):
    pass


class RetryableError(RuntimeError):
    pass


@contextmanager
def transaction(path):
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        yield db


class Broker:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS queue (
                    position INTEGER PRIMARY KEY,
                    event_id TEXT NOT NULL UNIQUE,
                    stream TEXT NOT NULL,
                    envelope TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    retry_at REAL NOT NULL DEFAULT 0,
                    state TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE INDEX IF NOT EXISTS ready_queue ON queue(position) WHERE state = 'pending';
                CREATE TABLE IF NOT EXISTS audit (
                    event_id TEXT PRIMARY KEY,
                    stream TEXT NOT NULL,
                    envelope TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dlq (
                    event_id TEXT PRIMARY KEY,
                    stream TEXT NOT NULL,
                    envelope TEXT NOT NULL,
                    attempts INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    failed_at REAL NOT NULL
                );
            """)

    def publish(self, event):
        with transaction(self.path) as db:
            db.execute("INSERT INTO queue (event_id, stream, envelope) VALUES (?, ?, ?) "
                       "ON CONFLICT(event_id) DO NOTHING",
                       (event.id, event.stream, json.dumps(asdict(event), ensure_ascii=False)))

    def receive_one(self, project=None):
        """Apply the audit projection and acknowledge in the same commit."""
        project = project or record_audit
        with transaction(self.path) as db:
            row = db.execute("SELECT event_id, stream, envelope, attempts, retry_at FROM queue "
                             "WHERE state = 'pending' ORDER BY position LIMIT 1").fetchone()
            if row is None or row[4] > time():
                return False
            event_id, stream, raw, attempts, _ = row
            attempts += 1
            if db.execute("SELECT 1 FROM audit WHERE event_id = ?", (event_id,)).fetchone():
                db.execute("UPDATE queue SET state = 'done' WHERE event_id = ?", (event_id,))
                return True
            db.execute("SAVEPOINT projection")
            try:
                envelope = json.loads(raw)
                if (not isinstance(envelope, dict) or envelope.get("id") != event_id
                        or envelope.get("stream") != stream or envelope.get("schema_version") != 1
                        or not isinstance(envelope.get("name"), str)
                        or EVENT_STREAMS.get(envelope["name"]) != stream
                        or not isinstance(envelope.get("payload"), dict)):
                    raise PermanentError("unsupported event envelope")
                project(db, envelope, raw)
            except (PermanentError, RetryableError, json.JSONDecodeError) as error:
                db.execute("ROLLBACK TO projection")
                db.execute("RELEASE projection")
                if isinstance(error, RetryableError) and attempts < 3:
                    db.execute("UPDATE queue SET attempts=?, retry_at=? WHERE event_id=?",
                               (attempts, time() + 2 ** (attempts - 1), event_id))
                else:
                    db.execute("INSERT INTO dlq VALUES (?, ?, ?, ?, ?, ?)",
                               (event_id, stream, raw, attempts, str(error), time()))
                    db.execute("UPDATE queue SET state='dead', attempts=? WHERE event_id=?", (attempts, event_id))
                    log.warning("dead-letter stream=%s id=%s attempts=%d", stream, event_id, attempts)
                return True
            db.execute("RELEASE projection")
            db.execute("UPDATE queue SET state='done', attempts=? WHERE event_id=?", (attempts, event_id))
            return True

    def redrive(self, event_id):
        """Requeue a letter after correcting the consumer or its configuration."""
        with transaction(self.path) as db:
            removed = db.execute("DELETE FROM dlq WHERE event_id = ?", (event_id,))
            if removed.rowcount != 1:
                return False
            db.execute("UPDATE queue SET state='pending', attempts=0, retry_at=0 WHERE event_id=?", (event_id,))
            return True

    def status(self, outbox):
        with closing(sqlite3.connect(outbox.path)) as db:
            pending = db.execute("SELECT COUNT(*), MIN(e.occurred_at) FROM outbox o JOIN events e "
                                 "USING(position) WHERE o.published_at IS NULL").fetchone()
        with closing(sqlite3.connect(self.path)) as db:
            states = dict(db.execute("SELECT state, COUNT(*) FROM queue GROUP BY state"))
            letters = db.execute("SELECT event_id, stream, attempts, reason FROM dlq ORDER BY failed_at").fetchall()
        return dict(outbox_pending=pending[0], oldest_unpublished=pending[1], queue=states, dlq=letters)


def record_audit(db, envelope, raw):
    db.execute("INSERT INTO audit VALUES (?, ?, ?) ON CONFLICT(event_id) DO NOTHING",
               (envelope["id"], envelope["stream"], raw))


def relay_once(outbox, broker, batch=16):
    # The source write lock is held for publication and marking, also across processes.
    # A crash after the broker commits rolls back the mark; the event ID is reused.
    with transaction(outbox.path) as db:
        rows = db.execute(
            "SELECT e.position, e.id, e.stream, e.name, e.occurred_at, e.payload, o.schema_version "
            "FROM outbox o JOIN events e USING(position) WHERE o.published_at IS NULL "
            "ORDER BY e.position LIMIT ?", (batch,),
        ).fetchall()
        for position, event_id, stream, name, occurred_at, payload, version in rows:
            broker.publish(make_event(position, event_id, stream, name, occurred_at, json.loads(payload), version))
            db.execute("UPDATE outbox SET published_at = CURRENT_TIMESTAMP WHERE position = ?", (position,))
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.getenv("SCIENCEHELPY_EVENTS_DB", ".sciencehelpy/events.sqlite3"))
    parser.add_argument("--broker")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("role", choices=("relay", "receiver", "status", "redrive"))
    parser.add_argument("event_id", nargs="?")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    outbox = EventStore(args.db)
    broker = Broker(args.broker or outbox.path.with_name("broker.sqlite3"))
    if outbox.path.resolve() == broker.path.resolve():
        parser.error("The outbox and broker must use different databases")
    if args.role == "status":
        print(json.dumps(broker.status(outbox), ensure_ascii=False, indent=2))
        return
    if args.role == "redrive":
        if not args.event_id or not broker.redrive(args.event_id):
            parser.error("No dead letter matches that ID")
        return
    while True:
        try:
            count = relay_once(outbox, broker) if args.role == "relay" else int(broker.receive_one())
            if count:
                log.info("%s processed=%d", args.role, count)
        except sqlite3.Error:
            if args.once:
                raise
            log.exception("%s will retry", args.role)
            count = 0
        if args.once:
            return
        if not count:
            sleep(0.5)


if __name__ == "__main__":
    main()
