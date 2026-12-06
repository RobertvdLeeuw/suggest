import asyncio
import json
import re
from functools import partial
from pprint import pprint
from typing import Callable

from async_spotify import SpotifyApiClient
from async_spotify.authentification import SpotifyAuthorisationToken
from async_spotify.authentification.authorization_flows import AuthorizationCodeFlow
from async_spotify.spotify_errors import RateLimitExceeded, SpotifyBaseError

from .utils import get_secret

# from .utils import with_backoff, with_retry


def _classify(exc: Exception) -> tuple[str, float] | str:
    """A 429 carries its own Retry-After header - authoritative, no doubling.
    5xx and connection-level failures are retryable but don't know their own
    wait time (wait_s=0 - with_backoff decides). Anything else (401, 404, a
    malformed request) is fatal: retrying it would just fail the same way."""

    if isinstance(exc, RateLimitExceeded):
        return "retry", float(exc.retry_after)
    if isinstance(exc, SpotifyBaseError):
        http_status = exc.get_json()["error"]["status"]

        if http_status >= 500:
            return "retry"

        return "fatal"
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return "retry"
    return "fatal"


# retry = partial(with_retry, _classify)


SCOPES = [
    "user-library-read",
    "playlist-read-private",
    "playlist-read-collaborative",
    "user-read-currently-playing",
    "user-read-playback-state",
]
REDIRECT_URL = "http://127.0.0.1:8888/callback"
auth_flow = AuthorizationCodeFlow(
    application_id=get_secret("spotify/client/id"),
    application_secret=get_secret("spotify/client/secret"),
    scopes=SCOPES,
    redirect_url=REDIRECT_URL,
)

api_client = SpotifyApiClient(auth_flow)


def track_template(track: dict) -> dict:
    isrc = None

    if ext_ids := track.get("external_ids"):
        isrc = ext_ids.get("isrc")

    return {
        "id": track["id"],
        "name": track["name"],
        "length_ms": track["duration_ms"],
        "isrc": isrc,
        "artists": [artist_template(a) for a in track["artists"]],
        "album": album_template(track["album"]),
    }


def album_template(album: dict) -> dict:
    slim = "artists" not in album

    # upc = None
    #
    # if ext_ids := album.get("external_ids"):
    #     upc = ext_ids.get("upc")

    return {
        "id": album["id"],
        "name": album["name"],
        "release_date": album["release_date"],
        "release_date_precision": album["release_date_precision"],
        "total_tracks": album["total_tracks"],
    } | (
        {"slim": True}
        if slim
        else {
            "artists": [artist_template(a) for a in album["artists"]],
            "tracks": [track_template(t) for t in album["tracks"]["items"]],
            # "upc": upc,
        }
    )


def artist_template(artist: dict) -> dict:
    return {
        "id": artist["id"],
        "name": artist["name"],
    }


async def _get_paginated_results(func: Callable, offset=0, limit=50):
    while True:
        response = await func(limit=limit, offset=offset)
        yield [i["item"] for i in response["items"]]
        if response["next"] is None:
            return
        offset += limit


async def get_playlist_tracks(client: SpotifyApiClient, playlist_id: str) -> list[dict]:
    # TODO: Lots of redundant calls because calls like these already contain album and artist info we need. Look into re-using that.
    query = "next,items(item(type,id,name,duration_ms,external_ids(isrc),album(id,name, release_date,release_date_precision,total_tracks),artists(id,name)))"

    pages = _get_paginated_results(
        partial(client.playlists.get_tracks, playlist_id=playlist_id, fields=query)
    )

    return [track_template(track) async for page in pages for track in page]


# TODO: Make all these yield for batch processing


async def get_user_playlists(client: SpotifyApiClient) -> list[str]:
    playlists = _get_paginated_results(partial(client.playlists.current_get_all))

    return [pl["id"] async for pl in playlists]


async def get_artist_albums(client: SpotifyApiClient, artist_id: str) -> list[str]:
    albums = _get_paginated_results(partial(client.playlists.get_tracks, artist_id=artist_id))

    return [album_template(a) async for a in albums]


async def get_artist(client: SpotifyApiClient, artist_id: str) -> dict:
    response = await client.artists.get_one(artist_id)

    return artist_template(response)


async def get_album(client: SpotifyApiClient, album_id: str) -> dict:
    response = await client.albums.get_one(album_id)

    return {
        "id": album_id,
        "name": response["name"],
        "artists": [a["id"] for a in response["artists"]],
        "release_date": response["release_date"],
        "release_date_precision": response["release_date_precision"],
        "tracks": [t["id"] for t in response["tracks"]["items"]],
    }


async def get_track(client: SpotifyApiClient, track_id: str) -> dict:
    response = await client.tracks.get_one(track_id)

    return track_template(response)


async def get_playback_state(client: SpotifyApiClient) -> dict:
    state = await client.player.get_queue()

    return {
        "is_playing": state["is_playing"],
        "progress_ms": state["progress_ms"],
        "timestamp": state["timestamp"],
        "currently_playing": state["item"]["id"]
        if state["is_playing"] and state["item"]["type"] == "track"
        else None,
    }


async def search_track(
    client: SpotifyApiClient,
    name: str | None = None,
    album: str | None = None,
    artist: str | None = None,
    isrc: str | None = None,
) -> dict | None:
    raise NotImplementedError()

    query = (
        ""
        + (f"isrc:{isrc}," if isrc else "")
        + (f"isrc:{isrc}," if isrc else "")
        + (f"isrc:{isrc}," if isrc else "")
        + (f"isrc:{isrc}," if isrc else "")
    )

    await client.search.start(query, query_type=["track"])
    return


async def test():
    # auth_token: SpotifyAuthorisationToken = await api_client.get_auth_token_with_code(code)
    await api_client.refresh_token(
        SpotifyAuthorisationToken(
            access_token=get_secret("spotify/tokens/access"),
            refresh_token=get_secret("spotify/tokens/refresh"),
        )
    )

    # Create a new client
    await api_client.create_new_client(request_limit=1500)

    playlist_tracks = await get_playlist_tracks(api_client, "6SnClIO3EOvQFSulCxVRkv")
    pprint(playlist_tracks)

    with open("tmp.json", "w") as f:
        json.dump(playlist_tracks, f, indent=4)


if __name__ == "__main__":
    asyncio.run(test())
