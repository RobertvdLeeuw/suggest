import asyncio
import json
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Callable

from async_spotify import SpotifyApiClient
from async_spotify.spotify_errors import SpotifyAPIError
from loguru import logger as base_logger

from collecter.clients import spotify
from collecter.clients.downloader import (
    DOWNLOAD_DONE_LOC,
    DOWNLOADING_LOC,
    MAX_FILES_PER_EMBEDDER,
    download,
    get_track_to_embed,
)
from collecter.clients.listenbrainz import get_similar_artists
from collecter.clients.musicbrainz import get_artist as mb_get_artist
from collecter.clients.musicbrainz import get_track as mb_get_track
from collecter.clients.spotify import get_client
from collecter.clients.spotify import get_track as sp_get_track
from collecter.convert import artist_mb_to_sp, artist_sp_to_mb, track_sp_to_mb
from collecter.db_queries import (
    already_embedded,
    filter_unknown_tracks,
    get_track_info,
    get_unembedded,
    get_unprocessed_tracks,
    pick_artist_to_expand,
    push_downloading_error,
    push_embeddings,
    push_track,
)
from collecter.types import SpotifyTrackID
from logger import setup
from models import Track
from models import TrackSpotifyID as TrackSpotifyID_ORM

logger = base_logger.bind(component="collecter")


async def _get_tracks_to_download(embedder: str, k: int) -> list[dict]:
    """
    Returns tracks for an embedder to download/use.
    Checks already downloaded and downloading first to save API calls and throughput.
    """

    def slim_track_info(track: Track) -> dict:
        return {
            "name": track.name,
            "spotify_id": track.spoify_ids[0],
            "artists_names": [a.name for a in track.artists],
            "duration": (track.length_ms or 0) / 1000,
            "isrc": track.isrcs,
        }

    async def get_info_filtered(input_list: list[SpotifyTrackID]):
        info_batch = await asyncio.gather(*map(get_track_info, input_list))

        valid_returns = [slim_track_info(info) for info in info_batch if info is not None]

        for missing in [input_list[i] for i in range(k) if info_batch[i] is None]:
            logger.warning(
                "Track already downloaded but not found in database",
                spotify_track_id=missing,
            )
            # Think of something to actually handle this situation if it ever pops up

        return valid_returns

    already_downloaded = [
        file.name
        for file in DOWNLOAD_DONE_LOC.glob(f"**/*")
        if file.is_file() and embedder not in str(file)
    ]

    unembedded: list[SpotifyTrackID] = [
        track for track in already_downloaded if not await already_embedded(embedder, track)
    ]

    if len(unembedded) >= k:
        return await get_info_filtered(unembedded[:k])

    already_downloading = [
        file.name.split("-")[0]
        for file in DOWNLOAD_DONE_LOC.glob(f"**/*")
        if file.is_file() and embedder not in file.name
    ]

    unembedded += [
        track for track in already_downloading if not await already_embedded(embedder, track)
    ]

    if len(unembedded) == k:
        return await get_info_filtered(unembedded[:k])

    unembedded += [track.spotify_ids[0] for track in await get_unembedded(k - len(unembedded))]

    return await get_info_filtered(unembedded[:k])


# For reference count/garbage collection
background_tasks = []


def _fire_and_forget(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    return task


# TODO: This isn't thread-safe, does it have to be?
_QUEUE_LOCK = asyncio.Lock()


async def _expand_queue(client: SpotifyApiClient):
    """
    Tries to find more songs of known artists.
    If none, finds new artists via listenbrainz.
    """

    if _QUEUE_LOCK.locked():
        # So we don't ask again while it's still expanding
        return

    async with _QUEUE_LOCK:
        # Get unprocessed artists

        # If none: listenbrainz similar artists
        artist_mbid = await pick_artist_to_expand()

        similar = [
            sim_art | await mb_get_artist(sim_art["mbid"])
            for sim_art in await get_similar_artists(artist_mbid)
        ]

        similar_spotify = [
            await artist_mb_to_sp(client, sim_art["mbid"], sim_art["spotify_id"])
            for sim_art in similar
        ]


async def _nudge_downloader(client: SpotifyApiClient, embedder: str):
    """Sends out as many requests to the downloader as needed to fill capacity."""

    n_to_download = (
        MAX_FILES_PER_EMBEDDER
        - len(list(DOWNLOADING_LOC.glob(f"*-{embedder}.marker")))
        - len(list((DOWNLOAD_DONE_LOC / embedder).iterdir()))
    )

    if not n_to_download:
        return

    tracks = await _get_tracks_to_download(embedder, n_to_download)

    if not tracks:
        if not await get_unprocessed_tracks(k=3):
            _fire_and_forget(_expand_queue(client))

    for track_info in tracks:
        _fire_and_forget(download(embedder, track_info["spotify_id"], track_info))


async def listen_loop(interval_s: float = 3):
    """Polls playback state and infers + pushes listen chunks, along with any new songs"""
    pass


async def process_loop(client: SpotifyApiClient):
    """
    Fetches unprocessed songs and processes them.
    If all done, expands the queue.
    """

    async def process(track: Track) -> Track | None:
        if not (sp_info := await sp_get_track(client, track.spotify_ids[0])):
            return None

        mb_match = await track_sp_to_mb(sp_info)

        if not mb_match:
            mb_artist = await artist_sp_to_mb()

        if not mb_match:
            pass  # Don't error,

    tracks = await get_unprocessed_tracks(k=5)

    if not tracks:
        _fire_and_forget(_expand_queue(client))
        asyncio.sleep(15)

    asyncio.gather(*map(process, tracks))

    # TODO: If stub turns out to be duplicate, merge into existing


async def embed_loop(embedder: str, embed_func: Callable):
    await _nudge_downloader(embedder)

    while True:
        track_file = get_track_to_embed(embedder)

        if not track_file:
            await _nudge_downloader(embedder)

        while not track_file:
            await asyncio.sleep(5)
            track_file = get_track_to_embed(embedder)

        embeddings = embed_func(track_file, spotify_id)

        await push_embeddings(embeddings)

        track_file.unlink()
        await _nudge_downloader(embedder)


HISTORY_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


async def load_history(dir_path: Path):
    """Add listens and (new) songs from history to DB."""

    assert dir_path.exists() and dir_path.is_dir(), f"Couldn't find directory at '{dir_path}'"

    for file in dir_path.glob("*.json"):
        with open(file, "r") as f:
            listens = [
                {
                    "listened_at": datetime.strptime(l["ts"], HISTORY_TIMESTAMP_FORMAT),
                    "id": l["spotify_track_uri"].split(":")[-1],
                    "ms_played": l["ms_played"],
                    "reason_start": l["reason_start"],
                    "reason_end": l["reason_end"],
                    "shuffle": l["shuffle"],
                    "skipped": l["skipped"],
                }
                for l in json.load(f)
            ]

        tracks = {l["id"] for l in listens}

        new_tracks = [
            Track(status="pending", spotify_ids=TrackSpotifyID_ORM(spotify_id=track_id))
            for track_id in await filter_unknown_tracks(tracks)
        ]

        asyncio.gather(*map(push_track, new_tracks))

        # TODO: Construct and push listens


async def start():
    setup(log_dir="./logs/collecter/")

    sp_client = get_client(get_secret("spotify/client/id"), get_secret("spotify/client/secret"))


if __name__ == "__main__":
    asyncio.run(start())
