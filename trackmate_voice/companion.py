"""Smart Companion Pack: local time, free RSS news headlines, and background timers."""

from __future__ import annotations

import asyncio
import datetime
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

log = logging.getLogger('trackmate-voice.companion')

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MAX_TIMER_SECONDS = 86400  # 24 hours
MAX_ACTIVE_TIMERS = 10


def get_current_time() -> dict[str, Any]:
    """Return current local wall-clock time and date from the Pi system clock."""
    now = datetime.datetime.now().astimezone()
    return {
        'ok': True,
        'time_12h': now.strftime('%I:%M %p').lstrip('0'),
        'time_24h': now.strftime('%H:%M'),
        'day_of_week': now.strftime('%A'),
        'date': now.strftime('%B %d, %Y'),
        'timezone': now.tzname() or 'local',
    }


def parse_rss_headlines(xml_bytes: bytes, max_items: int = 5, offset: int = 0) -> list[dict[str, str]]:
    """Parse titles & publish times from an RSS 2.0 XML document with optional offset."""
    root = ET.fromstring(xml_bytes)
    all_items: list[dict[str, str]] = []
    for item in root.findall('.//item'):
        title_el = item.find('title')
        if title_el is None or not (title_el.text or '').strip():
            continue
        title = ' '.join((title_el.text or '').split())
        source_el = item.find('source')
        source = (source_el.text or '').strip() if source_el is not None else ''
        pub_el = item.find('pubDate')
        published = (pub_el.text or '').strip() if pub_el is not None else ''
        all_items.append({'title': title, 'source': source, 'published': published})
    start = max(0, int(offset or 0))
    return all_items[start : start + max_items]


def fetch_news_rss(
    topic: str = '',
    max_items: int = 5,
    default_location: str = '',
    timeout_sec: float = 5.0,
    offset: int = 0,
) -> dict[str, Any]:
    """Fetch live news headlines from free public Google News RSS (no API key)."""
    max_items = max(1, min(8, int(max_items or 5)))
    offset = max(0, min(30, int(offset or 0)))
    clean_topic = ' '.join(topic.strip().split())

    if clean_topic:
        qs = urllib.parse.urlencode({'q': clean_topic, 'hl': 'en', 'gl': 'US', 'ceid': 'US:en'})
        url = f'https://news.google.com/rss/search?{qs}'
        label = clean_topic
    elif default_location.strip():
        qs = urllib.parse.urlencode(
            {'q': default_location.strip(), 'hl': 'en', 'gl': 'US', 'ceid': 'US:en'}
        )
        url = f'https://news.google.com/rss/search?{qs}'
        label = f'{default_location.strip()} headlines'
    else:
        url = 'https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en'
        label = 'top headlines'

    req = urllib.request.Request(
        url,
        headers={'User-Agent': 'TrackMate-Voice/1.0 (+https://github.com/jkmind-set/trackmate-voice)'},
        method='GET',
    )
    try:
        with _DIRECT_OPENER.open(req, timeout=timeout_sec) as resp:
            if resp.status != 200:
                return {'ok': False, 'error': f'News feed HTTP {resp.status}'}
            xml_bytes = resp.read()
        headlines = parse_rss_headlines(xml_bytes, max_items=max_items, offset=offset)
        if not headlines:
            return {'ok': False, 'error': f'No more headlines found for "{label}" (offset {offset})'}
        return {'ok': True, 'topic': label, 'offset': offset, 'headlines': headlines}
    except Exception as exc:
        return {'ok': False, 'error': f'News lookup failed: {exc}'}


@dataclass
class ActiveTimer:
    timer_id: int
    label: str
    duration_sec: int
    fire_at: float
    task: asyncio.Task[None]

    def remaining_sec(self) -> int:
        return max(0, int(round(self.fire_at - time.monotonic())))


class TimerManager:
    """In-process asyncio timer scheduler that keeps ticking while TrackMate is in standby."""

    def __init__(
        self,
        on_fire: Callable[[ActiveTimer], Awaitable[None]] | None = None,
    ) -> None:
        self._on_fire = on_fire
        self._timers: dict[int, ActiveTimer] = {}
        self._next_id = 1
        self.active_speaker: Any | None = None

    def set_active_speaker(self, speaker: Any | None) -> None:
        self.active_speaker = speaker

    def set_timer(self, seconds: int, label: str = '') -> dict[str, Any]:
        try:
            dur = int(round(float(seconds)))
        except (TypeError, ValueError):
            return {'ok': False, 'error': 'Invalid timer duration'}
        if dur < 1 or dur > MAX_TIMER_SECONDS:
            return {
                'ok': False,
                'error': f'Timer duration must be between 1 second and {MAX_TIMER_SECONDS} seconds (24 hours).',
            }
        if len(self._timers) >= MAX_ACTIVE_TIMERS:
            return {'ok': False, 'error': f'Too many active timers (max {MAX_ACTIVE_TIMERS}).'}

        tid = self._next_id
        self._next_id += 1
        clean_label = ' '.join(label.strip().split())[:64] or f'Timer {tid}'
        fire_at = time.monotonic() + dur

        async def _runner() -> None:
            try:
                await asyncio.sleep(dur)
                entry = self._timers.pop(tid, None)
                if entry is None:
                    return
                log.info('[TIMER FIRED] #%d "%s" (%ds)', entry.timer_id, entry.label, entry.duration_sec)
                if self._on_fire is not None:
                    await self._on_fire(entry)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                log.error('Timer #%d callback error: %s', tid, exc)

        task = asyncio.create_task(_runner(), name=f'timer_{tid}')
        self._timers[tid] = ActiveTimer(
            timer_id=tid,
            label=clean_label,
            duration_sec=dur,
            fire_at=fire_at,
            task=task,
        )
        log.info('[TIMER SET] #%d "%s" for %ds', tid, clean_label, dur)
        return {
            'ok': True,
            'timer_id': tid,
            'label': clean_label,
            'duration_seconds': dur,
        }

    def list_timers(self) -> dict[str, Any]:
        items = [
            {
                'timer_id': t.timer_id,
                'label': t.label,
                'remaining_seconds': t.remaining_sec(),
            }
            for t in sorted(self._timers.values(), key=lambda x: x.fire_at)
        ]
        return {'ok': True, 'count': len(items), 'timers': items}

    def cancel_timer(self, target: str = '') -> dict[str, Any]:
        clean = target.strip().lower()
        if not self._timers:
            return {'ok': False, 'error': 'No active timers to cancel.'}

        if not clean or clean == 'all':
            cancelled = list(self._timers.values())
            self._timers.clear()
            for t in cancelled:
                t.task.cancel()
            return {
                'ok': True,
                'cancelled': [t.label for t in cancelled],
                'message': f'Cancelled {len(cancelled)} timer(s).',
            }

        # Match by numeric ID or substring of label.
        matched: list[ActiveTimer] = []
        for tid, t in list(self._timers.items()):
            if str(tid) == clean or clean in t.label.lower():
                matched.append(self._timers.pop(tid))
                t.task.cancel()
        if not matched:
            return {'ok': False, 'error': f'No active timer matching "{target}".'}
        return {
            'ok': True,
            'cancelled': [t.label for t in matched],
            'message': f'Cancelled {", ".join(t.label for t in matched)}.',
        }
