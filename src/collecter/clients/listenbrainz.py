import asyncio
import time
from contextlib import AsyncExitStack
from functools import partial
from pprint import pprint

import httpx
from numpy import record

from .utils import get_secret, with_retry

LABS_URL = "https://labs.api.listenbrainz.org"
API_URL = "https://api.listenbrainz.org"

SIMILAR_ARTISTS_ALGORITHM = (
    "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
)

_stack: AsyncExitStack | None = None
_client: httpx.AsyncClient | None = None

# time.monotonic() until which the current rate limit window is used up
_resume_at: float = 0.0


async def _wait_for_window(request: httpx.Request) -> None:
    if (wait := _resume_at - time.monotonic()) > 0:
        await asyncio.sleep(wait)


async def _track_rate_limit(response: httpx.Response) -> None:
    # Reset-In is relative, so unlike X-RateLimit-Reset it doesn't depend on our clock
    global _resume_at

    try:
        reset_in = float(response.headers["X-RateLimit-Reset-In"])
        remaining = int(response.headers.get("X-RateLimit-Remaining", 1))
    except (KeyError, ValueError):
        return

    if response.status_code == 429 or remaining <= 0:
        _resume_at = max(_resume_at, time.monotonic() + reset_in)


async def start(email: str | None = None) -> httpx.AsyncClient:
    global _stack, _client
    if _client is not None:
        return _client
    _stack = AsyncExitStack()
    _client = await _stack.enter_async_context(
        httpx.AsyncClient(
            base_url=LABS_URL,
            headers={"User-Agent": f"Suggest/1.0 ({email or get_secret('musicbrainz/email')})"},
            timeout=15.0,
            event_hooks={"request": [_wait_for_window], "response": [_track_rate_limit]},
        )
    )
    return _client


async def stop() -> None:
    global _stack, _client, _resume_at
    if _stack is not None:
        await _stack.aclose()
    _stack = _client = None
    _resume_at = 0.0


def _get_client() -> httpx.AsyncClient:
    assert _client is not None, "Listenbrainz client not initialized yet."
    return _client


def _classify(exc: Exception) -> tuple[str, float] | str:
    """A 429 may carry its own Retry-After (seconds) - authoritative, no doubling.
    Without a usable one (missing, or an HTTP-date) with_backoff decides, as it
    does for 5xx and transport-level failures (connect errors, timeouts, resets).
    Anything else (400, 404, a malformed response) is fatal: retrying it would
    just fail the same way."""

    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code

        if status == 429:
            try:
                return "retry", float(exc.response.headers["Retry-After"])
            except (KeyError, ValueError):
                return "retry"
        if status >= 500:
            return "retry"

        return "fatal"
    if isinstance(exc, httpx.TransportError):
        return "retry"
    return "fatal"


retry = partial(with_retry, _classify)


def similar_artist_template(row: dict) -> dict:
    return {
        "mbid": row["artist_mbid"],
        "name": row["name"],
        "score": row["score"],
    }


@retry()
async def get_similar_artists(mbid: str, algorithm: str = SIMILAR_ARTISTS_ALGORITHM) -> list[dict]:
    response = await _get_client().post(
        "/similar-artists/json",
        json=[{"artist_mbids": [mbid], "algorithm": algorithm}],
    )
    response.raise_for_status()

    data = response.json()
    rows = data if isinstance(data, list) else data["data"]

    # The seed artist can show up in its own results
    return [similar_artist_template(r) for r in rows if r["artist_mbid"] != mbid]


@retry()
async def get_artist_top_tracks(mbid: str, k: int = 3) -> list[dict] | None:
    response = await _get_client().get(f"{API_URL}/1/popularity/top-recordings-for-artist/{mbid}")
    response.raise_for_status()

    recordings = response.json()
    if not recordings:
        return None

    return [
        {
            "name": rec["recording_name"],
            "album": rec["release_name"],
            "length_ms": rec["length"],
        }
        for rec in recordings[:k]
    ]


async def main():
    await start()

    pprint(await get_similar_artists("13501c7d-d181-45ba-af52-5f101d8516a0"))

    await stop()


if __name__ == "__main__":
    asyncio.run(main())
