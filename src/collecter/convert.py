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

DISTINCT_VERSIONS = frozenset(
    "live remix edit acoustic instrumental karaoke demo acapella slowed sped reprise "
    "dub extended club radio piano orchestral unplugged stripped nightcore".split()
)
VERSION = (
    r"(?:remaster(?:ed)?|mix|version|mono|stereo|feat\.?|ft\.|"
    + "|".join(sorted(DISTINCT_VERSIONS))
    + ")"
)
SUFFIX = re.compile(
    rf"\s*(?:[(\[][^)\]]*\b{VERSION}(?!\w)[^)\]]*[)\]]|\s-\s.*\b{VERSION}(?!\w).*$)"
)
FEATURING = re.compile(r"\b(?:feat\.?|ft\.|featuring)\s[^)\]]*")


def _normalize(text: str) -> str:
    text = SUFFIX.sub("", unicodedata.normalize("NFKD", text).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w\s]", " ", text).split()) or text


def _similarity(a: str, b: str) -> float:
    return fuzz.ratio(_normalize(a), _normalize(b)) / 100


def _shares_isrc(track: dict, match: dict) -> bool:
    return not set(track["isrcs"]).isdisjoint(match["isrcs"])


def _first(values: list) -> str | None:
    return next(iter(values), None)


def _version(track: dict) -> tuple[frozenset[str], str]:
    suffix = FEATURING.sub("", " ".join(SUFFIX.findall(track["name"].casefold())))
    words = re.findall(r"\w+", f"{suffix} {track.get('version', '').casefold()}")
    return DISTINCT_VERSIONS.intersection(words), " ".join(re.findall(r"\w+", suffix))


def _same_version(track: dict, match: dict) -> bool:
    tags, suffix = _version(track)
    match_tags, match_suffix = _version(match)

    if tags != match_tags:
        return False

    return "remix" not in tags or fuzz.token_set_ratio(suffix, match_suffix) >= 85


def _find_artist(artist_name: str, match: dict, isrc_hit: bool) -> str | None:
    best = max(match["artists"], key=lambda a: _similarity(artist_name, a["name"]))
    if _similarity(artist_name, best["name"]) >= 0.85:
        return best["id"]
    if isrc_hit and len({a["id"] for a in match["artists"]}) == 1:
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

    if any(_similarity(a, b) >= 0.85 for a in track["albums"] for b in match["albums"]):
        score += (1 - score) / 2

    return score


def _score_same_recording(track: dict, match: dict) -> float:
    if _shares_isrc(track, match):
        return 1.0

    shares_artist = any(
        _similarity(a["name"], b["name"]) >= 0.85
        for a in track["artists"]
        for b in match["artists"]
    )
    if not shares_artist or not _same_version(track, match):
        return 0.0

    lengths = track.get("length_ms"), match.get("length_ms")
    if all(lengths) and abs(lengths[0] - lengths[1]) > 10_000:
        return 0.0

    return _score_track(track, match, isrc_hit=False)


def _pick_track(track: dict, matches: list[dict], threshold: float) -> dict | None:
    def rank(match):
        return _score_same_recording(track, match), _similarity(track["name"], match["name"])

    best = max(matches, key=rank, default=None)

    if best is None or _score_same_recording(track, best) < threshold:
        return None

    return best


def _pick_artist(
    artist_name: str, searches: list[tuple[dict, list[dict]]], threshold: float = 0.8
) -> str | None:
    evidence = defaultdict(dict)
    isrc_hits = defaultdict(set)

    for i, (track, matches) in enumerate(searches):
        for match in matches:
            isrc_hit = _shares_isrc(track, match)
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


async def artist_sp_to_mb(artist: dict, confidence_threshold: float = 0.8) -> dict | None:
    tracks = []
    async for track in await sp_get_artist_tracks(artist["id"]):
        tracks.append(track)
        if len(tracks) == 3:
            break

    searches = [
        (
            track,
            await mb_search_track(
                _first(track["isrcs"]), artist["name"], _first(track["albums"]), track["name"]
            ),
        )
        for track in tracks
    ]

    if not (mbid := _pick_artist(artist["name"], searches, confidence_threshold)):
        return None

    return await mb_get_artist(mbid)


async def artist_mb_to_sp(
    client: SpotifyApiClient, artist: dict, confidence_threshold: float = 0.8
) -> dict | None:
    if spotify_id := artist["spotify_id"]:
        return await sp_get_artist(client, spotify_id)

    top_tracks = await mb_get_artist_top_tracks(artist["mbid"], k=3)

    if not top_tracks:
        return None

    searches = [
        (
            track,
            await sp_search_track(
                client,
                _first(track["isrcs"]),
                artist["name"],
                _first(track["albums"]),
                track["name"],
            ),
        )
        for track in top_tracks
    ]

    if not (spotify_id := _pick_artist(artist["name"], searches, confidence_threshold)):
        return None

    return await sp_get_artist(client, spotify_id)


async def track_sp_to_mb(track: dict, confidence_threshold: float = 0.8) -> dict | None:
    matches = await mb_search_track(
        _first(track["isrcs"]),
        track["artists"][0]["name"],
        _first(track["albums"]),
        track["name"],
    )

    return _pick_track(track, matches or [], confidence_threshold)


async def track_mb_to_sp(
    client: SpotifyApiClient, track: dict, confidence_threshold: float = 0.8
) -> dict | None:
    matches = await sp_search_track(
        client,
        _first(track["isrcs"]),
        track["artists"][0]["name"],
        _first(track["albums"]),
        track["name"],
    )

    return _pick_track(track, matches or [], confidence_threshold)
