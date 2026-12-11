import asyncio
from contextlib import AsyncExitStack
from dataclasses import asdict
from json import dump
from pprint import pprint
from typing import Callable

from musicbrainzpy import MusicBrainzClient
from rapidfuzz import fuzz

from collecter.clients import spotify

from .utils import get_secret

_stack: AsyncExitStack | None = None
_client: MusicBrainzClient | None = None


async def start(email: str | None = None) -> MusicBrainzClient:
    global _stack, _client
    if _client is not None:
        return _client
    _stack = AsyncExitStack()
    _client = await _stack.enter_async_context(
        MusicBrainzClient(
            "Suggest",
            "1.0",
            email or get_secret("musicbrainz/email"),
            # username=get_secret("musicbrainz/username"),
            # password=get_secret("musicbrainz/password"),
            max_retries=7,
        )
    )
    return _client


async def stop() -> None:
    global _stack, _client
    if _stack is not None:
        await _stack.aclose()
    _stack = _client = None


def _get_client() -> MusicBrainzClient:
    assert _client is not None, "Musicbrainz client not initialized yet."
    return _client


# No need for classify and retry, exact same logic already built into library.


def tag_genre_template(tag: dict) -> dict:
    # Basically the same thing, but genre's come from a centralized list
    # (https://musicbrainz.org/genres) so are a tad more streamlined

    return {"name": tag["name"], "count": tag["count"]}


def artist_template(artist: dict) -> dict:
    spotify_id = [
        relation["url"]["resource"].replace("https://open.spotify.com/artist/", "")
        for relation in artist["relations"]
        if "url" in relation
        and "https://open.spotify.com/artist/" in relation["url"].get("resource", "")
    ]
    spotify_id = spotify_id[0] if spotify_id else None

    return {
        "mbid": artist["id"],
        "spotify_id": spotify_id,
        "name": artist["name"],
        "tags": [tag_genre_template(t) for t in artist["tags"] or []],
        "genre": [tag_genre_template(t) for t in artist["genres"] or []],
    }


def track_template(track: dict) -> dict:
    return {
        "mbid": track["id"],
        "name": track["title"],
        "tags": [tag_genre_template(t) for t in track["tags"] or []],
        "genre": [tag_genre_template(t) for t in track["genres"] or []],
        "isrcs": track["isrcs"],
        "artists": [a["artist"]["id"] for a in track["artist_credit"]],
    }


async def _get_paginated_results(func: Callable, offset=0, limit=50):
    while True:
        response = await func(limit=limit, offset=offset)

        yield response.items

        if response.count < limit:
            return

        offset += limit


    limit: int = 5,
) -> list[dict]:
    query = (
        ""
        + (f" isrc:{isrc} " if isrc else "")
        + (f" artist:{artist_name} " if artist_name else "")
        + (f" album:{album_name} " if album_name else "")
        + (f" track:{track_name} " if track_name else "")
    )



async def search_track(
    isrc: str | None = None,
    artist_name: str | None = None,
    album_name: str | None = None,
    track_name: str | None = None,
    k: int = 3
    ) -> list[dict] | None:
    """Returns top k matches"""

    if isrc:
        matches = await _get_client().lookup_by_isrc(isrc, includes=["tags"])
        return track_template(matches[0].model_dump()) if matches.count else None

    def fuzzy(s: str) -> str:
        # ~ suffix allows for fuzzy search, only on long enough words
        return " AND ".join(f"{w}~" if len(w) > 3 else w for w in s.lower().split())

    candidates = await _get_client().search_typed(
        "recording",
        f"artistname:({fuzzy(artist_name)}) AND recording:({fuzzy(track_name)})",
        limit=25,
    )

    if candidates.count == 0:
        return None

    def album_sim(rec):
        album = album_name.lower()

        sim = max(
            (fuzz.ratio(r.title.lower(), album) for r in rec.releases or []),
            default=0,
        )

        # print(
        #     f"{rec.id} -> {(sim, len(rec.tags or []) + len(rec.genres or []), rec.disambiguation == '')}"
        # )

        # Similarity, then richness, then 'original version'
        return sim, len(rec.tags or []) + len(rec.genres or []), rec.disambiguation == ""

    return sorted(candidates.items, key=album_sim, reverse=True)[:k]


async def get_artist(mbid: str) -> dict:
    artist = await _get_client().lookup_typed(
        "artist", mbid, includes=["genres", "tags", "url-rels"]
    )

    return artist_template(artist.model_dump())


async def main():
    await start()

    # pprint(await search_track(isrc="DEX170420604"))
    # pprint(await search_track(artist="CAN", album="Tago Mago", track="Halleluhwah"))
    pprint(await get_artist("13501c7d-d181-45ba-af52-5f101d8516a0"))


if __name__ == "__main__":
    asyncio.run(main())
