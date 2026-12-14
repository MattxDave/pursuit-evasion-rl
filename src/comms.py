"""
Simulated radio: a publish/subscribe broker on the game clock
==============================================================

A synchronous version of K. Mbale's ``AsyncPubSub`` (topics, time-to-live,
retained messages), built to run inside ``env.step()``:

- Time is the game's ``current_time`` that the caller passes in, never wall
  time, so a seed always replays the same messages, in-process or inside
  ``SubprocVecEnv`` workers. There is no asyncio, no thread and no sleep.
- A message can carry a delivery ``delay``. Published at ``t``, it is readable
  from ``t + delay`` until ``t + delay + ttl``, and dropped after that.
- The sender's position travels with the message. A receiver further than
  ``comm_range`` from it when it reads gets nothing.
- ``drop_prob`` loses a message per receiver, drawn from the ``rng`` passed
  in (use the environment's seeded generator).
- Each inbox gets its own deep copy of the payload, so one agent cannot change
  what another agent reads.

Agents read with ``Inbox.drain(now, receiver_pos)``: every message that is due,
unexpired and in range, oldest first, each delivered once.

The broker also keeps an event list (``sent``, ``delivered``, ``expired``,
``lost``, ``out_of_range``) that the viewer can draw. ``pop_events()`` hands
over and clears it, and ``stats`` keeps the counts for the whole episode.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, List, Optional

import numpy as np

# Game time is a float that grows by dt every step (1.0 + 0.2 is 1.2000000000000002).
# Comparisons allow this much slack so a 0.2 s delay means exactly two 0.1 s steps.
TIME_EPS = 1e-6


@dataclass
class Message:
    """One message as one receiver sees it."""

    msg_id: int
    topic: str
    payload: Any
    sender: Optional[Hashable]
    sender_pos: Optional[np.ndarray]
    sent_at: float
    deliver_at: float
    expires_at: Optional[float]          # None = never expires
    retained: bool = False

    def is_due(self, now: float) -> bool:
        return now + TIME_EPS >= self.deliver_at

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now + TIME_EPS >= self.expires_at

    def age_fraction(self, now: float) -> float:
        """0 when just delivered, 1 at expiry (0 for messages that never expire)."""
        if self.expires_at is None:
            return 0.0
        span = self.expires_at - self.deliver_at
        if span <= 0:
            return 1.0
        return float(np.clip((now - self.deliver_at) / span, 0.0, 1.0))


@dataclass
class CommsEvent:
    """Something the viewer or a log may want to show."""

    kind: str                             # sent | delivered | expired | lost | out_of_range
    time: float
    msg_id: int
    topic: str
    sender: Optional[Hashable]
    receiver: Optional[Hashable] = None
    deliver_at: Optional[float] = None
    expires_at: Optional[float] = None
    sender_pos: Optional[np.ndarray] = None
    payload: Any = None                   # the receiver's copy (not copied again)


class Inbox:
    """One subscriber's queue on one topic."""

    def __init__(self, broker: "SimPubSub", topic: str, agent_id: Hashable):
        self._broker = broker
        self.topic = topic
        self.agent_id = agent_id
        self._pending: List[Message] = []

    def __len__(self) -> int:
        return len(self._pending)

    def _put(self, msg: Message) -> None:
        self._pending.append(msg)

    def peek(self) -> List[Message]:
        """Every queued message, delivered or not (for tests and the viewer)."""
        return list(self._pending)

    def drain(self, now: float, receiver_pos: Optional[np.ndarray] = None) -> List[Message]:
        """
        Take every message that is due, unexpired and (when both positions are
        known and the message has a range) within range. Expired messages are
        dropped. Messages not yet due stay queued.
        """
        out: List[Message] = []
        keep: List[Message] = []
        for msg in self._pending:
            if msg.is_expired(now):
                self._broker._log("expired", now, msg, self.agent_id)
                continue
            if not msg.is_due(now):
                keep.append(msg)
                continue
            rng_limit = self._broker._ranges.get(msg.msg_id)
            if (rng_limit is not None and receiver_pos is not None
                    and msg.sender_pos is not None
                    and float(np.linalg.norm(np.asarray(receiver_pos) - msg.sender_pos)) > rng_limit):
                self._broker._log("out_of_range", now, msg, self.agent_id)
                continue
            self._broker._log("delivered", now, msg, self.agent_id)
            out.append(msg)
        self._pending = keep
        return out

    def purge(self, now: float) -> int:
        """Drop expired messages without reading anything. Returns how many."""
        before = len(self._pending)
        keep = []
        for msg in self._pending:
            if msg.is_expired(now):
                self._broker._log("expired", now, msg, self.agent_id)
            else:
                keep.append(msg)
        self._pending = keep
        return before - len(keep)

    def clear(self) -> None:
        self._pending.clear()


class SimPubSub:
    """Publish/subscribe broker driven by the game clock (see module docstring)."""

    def __init__(self, record_events: bool = True):
        self._topics: Dict[str, List[Inbox]] = {}
        self._retained: Dict[str, Message] = {}
        self._ranges: Dict[int, float] = {}
        self._ids = itertools.count()
        self.record_events = record_events
        self._events: List[CommsEvent] = []
        self.stats: Dict[str, int] = {}
        self._reset_stats()

    # ----- lifecycle -----
    def _reset_stats(self) -> None:
        self.stats = {"sent": 0, "delivered": 0, "expired": 0, "lost": 0, "out_of_range": 0}
        self.topic_stats: Dict[str, Dict[str, int]] = {}

    def stats_for(self, topic: str) -> Dict[str, int]:
        """Episode counts for one topic (all zero if nothing happened on it)."""
        base = {k: 0 for k in self.stats}
        base.update(self.topic_stats.get(topic, {}))
        return base

    def reset(self) -> None:
        """Forget every subscription, message, retained value and statistic."""
        self._topics.clear()
        self._retained.clear()
        self._ranges.clear()
        self._ids = itertools.count()
        self._events.clear()
        self._reset_stats()

    # ----- subscriptions -----
    def subscribe(self, topic: str, agent_id: Hashable, now: Optional[float] = None) -> Inbox:
        """
        Register a subscriber. A retained message on the topic that has not
        expired (at ``now``, when given) is queued for it straight away.
        """
        inbox = Inbox(self, topic, agent_id)
        retained = self._retained.get(topic)
        if retained is not None:
            if now is not None and retained.is_expired(now):
                del self._retained[topic]
            else:
                inbox._put(self._copy_for_receiver(retained))
        self._topics.setdefault(topic, []).append(inbox)
        return inbox

    def unsubscribe(self, inbox: Inbox) -> None:
        subs = self._topics.get(inbox.topic)
        if subs and inbox in subs:
            subs.remove(inbox)
            if not subs:
                del self._topics[inbox.topic]

    def subscribers(self, topic: str) -> List[Inbox]:
        return list(self._topics.get(topic, []))

    # ----- publishing -----
    def publish(
        self,
        topic: str,
        payload: Any,
        *,
        now: float,
        sender: Optional[Hashable] = None,
        sender_pos: Optional[np.ndarray] = None,
        delay: float = 0.0,
        ttl: Optional[float] = None,
        retain: bool = False,
        comm_range: Optional[float] = None,
        drop_prob: float = 0.0,
        rng: Optional[np.random.Generator] = None,
        include_sender: bool = False,
    ) -> int:
        """
        Queue ``payload`` for every subscriber of ``topic`` (not the sender's
        own inbox unless ``include_sender``). Returns the number of inboxes it
        was queued for; range is checked when each receiver reads.
        """
        if delay < 0:
            raise ValueError("delay must be >= 0")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be > 0 or None")
        if drop_prob > 0 and rng is None:
            raise ValueError("drop_prob needs a seeded rng so runs stay repeatable")

        deliver_at = now + delay
        msg = Message(
            msg_id=next(self._ids),
            topic=topic,
            payload=copy.deepcopy(payload),
            sender=sender,
            sender_pos=None if sender_pos is None else np.array(sender_pos, dtype=np.float32),
            sent_at=now,
            deliver_at=deliver_at,
            expires_at=None if ttl is None else deliver_at + ttl,
        )
        if comm_range is not None:
            self._ranges[msg.msg_id] = float(comm_range)
        self._log("sent", now, msg, None)

        if retain:
            self._retained[topic] = Message(**{**msg.__dict__, "retained": True})

        queued = 0
        for inbox in self._topics.get(topic, []):
            if not include_sender and sender is not None and inbox.agent_id == sender:
                continue
            if drop_prob > 0 and rng.random() < drop_prob:
                self._log("lost", now, msg, inbox.agent_id)
                continue
            inbox._put(self._copy_for_receiver(msg))
            queued += 1
        return queued

    def retained(self, topic: str, now: Optional[float] = None) -> Optional[Message]:
        """The topic's retained message, if any and not expired at ``now``."""
        msg = self._retained.get(topic)
        if msg is not None and now is not None and msg.is_expired(now):
            del self._retained[topic]
            return None
        return msg

    def clear_retained(self, topic: str) -> None:
        self._retained.pop(topic, None)

    def purge_expired(self, now: float) -> int:
        """Drop expired messages from every inbox and the retained store."""
        n = 0
        for subs in self._topics.values():
            for inbox in subs:
                n += inbox.purge(now)
        for topic in [t for t, m in self._retained.items() if m.is_expired(now)]:
            del self._retained[topic]
        live = {m.msg_id for subs in self._topics.values() for ib in subs for m in ib._pending}
        live |= {m.msg_id for m in self._retained.values()}
        for mid in [mid for mid in self._ranges if mid not in live]:
            del self._ranges[mid]
        return n

    # ----- events for the viewer -----
    def pop_events(self) -> List[CommsEvent]:
        events, self._events = self._events, []
        return events

    # ----- internals -----
    @staticmethod
    def _copy_for_receiver(msg: Message) -> Message:
        return Message(**{**msg.__dict__, "payload": copy.deepcopy(msg.payload)})

    def _log(self, kind: str, now: float, msg: Message, receiver: Optional[Hashable]) -> None:
        self.stats[kind] = self.stats.get(kind, 0) + 1
        ts = self.topic_stats.setdefault(msg.topic, {})
        ts[kind] = ts.get(kind, 0) + 1
        if self.record_events:
            self._events.append(CommsEvent(
                kind=kind, time=now, msg_id=msg.msg_id, topic=msg.topic,
                sender=msg.sender, receiver=receiver,
                deliver_at=msg.deliver_at, expires_at=msg.expires_at,
                sender_pos=msg.sender_pos, payload=msg.payload,
            ))


@dataclass
class RadioLink:
    """
    One agent's connection to one topic: its inbox plus its sending settings.
    The environment builds these at reset and hands them to the agents, so the
    agent code only calls ``send`` and ``receive``.
    """

    bus: SimPubSub
    inbox: Inbox
    agent_id: Hashable
    topic: str
    delay: float = 0.0
    ttl: Optional[float] = None
    comm_range: Optional[float] = None
    drop_prob: float = 0.0
    rng: Optional[np.random.Generator] = None

    def send(self, payload: Any, now: float, sender_pos: Optional[np.ndarray]) -> int:
        return self.bus.publish(
            self.topic, payload, now=now, sender=self.agent_id, sender_pos=sender_pos,
            delay=self.delay, ttl=self.ttl, comm_range=self.comm_range,
            drop_prob=self.drop_prob, rng=self.rng,
        )

    def receive(self, now: float, receiver_pos: Optional[np.ndarray]) -> List[Message]:
        return self.inbox.drain(now, receiver_pos)


@dataclass
class KnownEvader:
    """
    What one pursuer believes about one evader under radar-only sensing: the
    last position and velocity it saw on its own radar or heard on the radio.
    Has the attributes decide_action() reads from a real SmartEvader.
    """

    evader_id: int
    position: np.ndarray
    velocity: np.ndarray
    seen_at: float                       # game time the position was measured
    from_radio: bool = False
    age: float = 0.0                     # 0 = fresh, 1 = about to be forgotten
    is_captured: bool = False
    is_at_goal: bool = False
