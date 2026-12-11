import math
import re
import unicodedata
from collections import defaultdict

from async_spotify import SpotifyApiClient
from rapidfuzz import fuzz

from collecter.clients.listenbrainz import get_artist_top_tracks as mb_get_artist_top_tracks
from collecter.clients.listenbrainz import get_similar_artists
from collecter.clients.musicbrainz import get_artist as mb_get_artist
from collecter.clients.musicbrainz import search_track as mb_search_track
from collecter.clients.spotify import get_artist as sp_get_artist
from collecter.clients.spotify import get_artist_tracks as sp_get_artist_tracks
from collecter.clients.spotify import search_track as sp_search_track

VERSION = r"(?:remaster(?:ed)?|live|remix|mix|edit|version|mono|stereo|feat\.?|ft\.)"
SUFFIX = re.compile(
    rf"\s*(?:[(\[][^)\]]*\b{VERSION}(?!\w)[^)\]]*[)\]]|\s-\s.*\b{VERSION}(?!\w).*$)"
)


def _normalize(text: str) -> str:
    text = SUFFIX.sub("", unicodedata.normalize("NFKD", text).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split()) or text


def _similarity(a: str, b: str) -> float:
    return fuzz.ratio(_normalize(a), _normalize(b)) / 100


def _find_artist(artist_name: str, match: dict, isrc_hit: bool) -> str | None:
    best = max(match["artists"], key=lambda a: _similarity(artist_name, a["name"]))
    if _similarity(artist_name, best["name"]) >= 0.85:
        return best["id"]
    if isrc_hit and len(match["artists"]) == 1:
        return best["id"]
    return None


def _score_track(track: dict, match: dict, isrc_hit: bool) -> float:
    if isrc_hit:
        return 1.0

    title = _similarity(track["name"], match["name"])
    if title < 0.8:
        return 0.0

    duration = 0.5
    if track.get("length_ms") and match.get("length_ms"):
        duration = math.exp(-abs(track["length_ms"] - match["length_ms"]) / 10_000)

    score = 0.6 * title + 0.4 * duration

    if track.get("album") and _similarity(track["album"], match["album"]["name"]) >= 0.85:
        score += (1 - score) / 2

    return score


def _pick_artist(
    artist_name: str, searches: list[tuple[dict, list[dict]]], threshold: float = 0.8
) -> str | None:
    evidence = defaultdict(dict)
    isrc_hits = defaultdict(set)

    for i, (track, matches) in enumerate(searches):
        for match in matches:
            isrc_hit = bool(track.get("isrc")) and track["isrc"] == match.get("isrc")
            artist_id = _find_artist(artist_name, match, isrc_hit)
            score = _score_track(track, match, isrc_hit)

            if artist_id is None or score < threshold:
                continue

            evidence[artist_id][i] = max(score, evidence[artist_id].get(i, 0))
            if isrc_hit:
                isrc_hits[artist_id].add(i)

    if not evidence:
        return None

    def strength(artist_id):
        return len(isrc_hits[artist_id]), len(evidence[artist_id])

    best, *rest = sorted(evidence, key=strength, reverse=True)

    if rest and strength(rest[0]) == strength(best):
        return None

    if isrc_hits[best] or len(evidence[best]) >= 2:
        return best

    if len(searches) == 1 and max(evidence[best].values()) >= 0.9:
        return best

    return None


async def artist_spotify_to_musicbrainz(artist: dict) -> dict | None:
    tracks_iter = await sp_get_artist_tracks(artist["id"])

    tracks = [await anext(tracks_iter) for _ in range(3)]

    searches = [
        (
            track,
            await mb_search_track(track["isrc"], artist["name"], track["album"], track["name"]),
        )
        for track in tracks
    ]

    # TODO: Left off here, make sure the data shapes are good for this reverse

    if not (spotify_id := _pick_artist(artist["name"], searches, confidence_threshold)):
        return None

    return await sp_get_artist(client, spotify_id)


async def artist_musicbrainz_to_spotify(
    client: SpotifyApiClient, artist: dict, confidence_threshold: float = 0.7
) -> dict | None:
    """What do you think, man?"""

    if spotify_id := artist["spotify_id"]:
        return sp_get_artist(client, spotify_id)

    top_tracks = await mb_get_artist_top_tracks(artist["mbid"], k=3)

    if not top_tracks:
        return None

    searches = [
        (
            track,
            await sp_search_track(
                client, track["isrc"], artist["name"], track["album"], track["name"]
            ),
        )
        for track in top_tracks
    ]

    if not (spotify_id := _pick_artist(artist["name"], searches, confidence_threshold)):
        return None

    return await sp_get_artist(client, spotify_id)
