from dataclasses import replace
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from chats import ChatStore
from event_delivery import EventStore
from event_delivery.worker import Broker, RetryableError, relay_once


class DeliveryPipelineTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.outbox = EventStore(self.root / "events.sqlite3")
        self.broker = Broker(self.root / "broker.sqlite3")

    def test_chat_and_outbox_share_commit_and_rollback(self):
        chats = ChatStore(self.root / "chats.sqlite3", self.outbox)
        thread = chats.create("owner", "paper.pdf")
        reply = {"answer": "example", "mode": "generated"}
        enqueue = self.outbox.enqueue

        def fail(*args, **kwargs):
            enqueue(*args, **kwargs)
            raise RuntimeError("before commit")

        with patch.object(self.outbox, "enqueue", side_effect=fail), self.assertRaises(RuntimeError):
            chats.append("owner", "paper.pdf", thread["id"], 0, "question", reply, question_id="q1")
        self.assertEqual(chats.get("owner", "paper.pdf", thread["id"])["revision"], 0)
        self.assertEqual(self.broker.status(self.outbox)["outbox_pending"], 1)
        chats.append("owner", "paper.pdf", thread["id"], 0, "question", reply, question_id="q1")
        self.assertEqual(relay_once(self.outbox, self.broker), 2)
        self.assertTrue(self.broker.receive_one())
        self.assertTrue(self.broker.receive_one())
        self.assertEqual(self.broker.status(self.outbox)["queue"], {"done": 2})

    def test_two_relay_processes_publish_one_batch_and_crash_replay_is_safe(self):
        events = [self.outbox.publish("paperImportRequested", paper_file=str(i)) for i in range(8)]
        original = self.broker.publish

        def fail_after_publish(event):
            original(event)
            raise RuntimeError("process stopped before marking")

        with patch.object(self.broker, "publish", side_effect=fail_after_publish), self.assertRaises(RuntimeError):
            relay_once(self.outbox, self.broker)
        command = [sys.executable, "-m", "event_delivery.worker", "--db", str(self.outbox.path),
                   "--broker", str(self.broker.path), "--once", "relay"]
        processes = [subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        messages = []
        for process in processes:
            _, error = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, error)
            messages.append(error)
        self.assertEqual(sum(b"relay processed=8" in line for line in messages), 1)
        for _ in events:
            self.assertTrue(self.broker.receive_one())
        # Simulate redelivery after already committing the receiver's projection.
        with sqlite3.connect(self.broker.path) as db:
            db.execute("UPDATE queue SET state='pending' WHERE event_id=?", (events[0].id,))
        self.assertTrue(self.broker.receive_one())
        with sqlite3.connect(self.broker.path) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM audit").fetchone()[0], len(events))
            self.assertEqual(db.execute("SELECT event_id FROM queue ORDER BY position").fetchall(),
                             [(event.id,) for event in events])

    def test_permanent_and_exhausted_transient_errors_go_to_dlq(self):
        event = self.outbox.publish("paperImportRequested", paper_file="first.pdf")
        bad = replace(event, schema_version=2)
        self.broker.publish(bad)
        self.assertTrue(self.broker.receive_one())
        self.assertEqual(self.broker.status(self.outbox)["dlq"][0][:3], (bad.id, bad.stream, 1))
        next_event = self.outbox.publish("paperImportRequested", paper_file="second.pdf")
        self.broker.publish(next_event)

        def transient(*_):
            raise RetryableError("temporary error")

        for instant in (0, 1, 3):
            with patch("event_delivery.worker.time", return_value=instant):
                self.assertTrue(self.broker.receive_one(transient))
        self.assertEqual(self.broker.status(self.outbox)["queue"], {"dead": 2})
        self.assertTrue(self.broker.redrive(next_event.id))
        self.assertTrue(self.broker.receive_one())
        self.assertEqual(self.broker.status(self.outbox)["queue"], {"dead": 1, "done": 1})
