# Listen tracker loop
# Pushes to DB
# Processes new songs

import asyncio
import json

# Ingest history/playlist
# Populate DB
from datetime import strptime
from pathlib import Path
from typing import Callable

from async_spotify import SpotifyApiClient

from collecter.clients import spotify
from collecter.clients.downloader import (
    DOWNLOAD_DONE_LOC,
    DOWNLOADING_LOC,
    MAX_FILES_PER_EMBEDDER,
    download,
    get_track_to_embed,
)
from collecter.clients.listenbrainz import get_artist_top_track, get_similar_artists
from collecter.clients.musicbrainz import get_artist as mb_get_artist
from collecter.clients.spotify import get_artist as sp_get_artist
from collecter.clients.spotify import search_track
from collecter.db_queries import (
    filter_unknown_tracks,
    pick_artist,
    push_downloading_error,
    push_embeddings,
)
from collecter.types import SpotifyTrackID


def get_tracks_to_download(embedder: str, k: int) -> list[tuple[SpotifyTrackID, dict]]:
    # Look for already downloaded for other embedder, but not embedded by this one yet - saves a download
    already_downloaded = list(
        filter(
            lambda file: file.is_file() and embedder not in str(file),
            DOWNLOAD_DONE_LOC.glob(f"**/*"),
        )
    )

    if len(already_downloaded) >= k:
        pass  # Query DB for those

    already_downloading = list(
        filter(
            lambda file: file.is_file() and embedder not in file.name,
            DOWNLOADING_LOC.glob("*.marker"),
        )
    )

    if len(already_downloaded + already_downloading) >= k:
        pass  # Query DB for those

    # Query DB for any N unembedded

    # name: str,
    # artists: list[str],
    # duration: int,
    # isrc: str | None = None,


# For reference count/garbage collection
background_tasks = []


def fire_and_forget(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    return task


def nudge_downloader(embedder: str):
    n_to_download = (
        MAX_FILES_PER_EMBEDDER
        - len(list(DOWNLOADING_LOC.glob(f"*-{embedder}.marker")))
        - len(list((DOWNLOAD_DONE_LOC / embedder).iterdir()))
    )

    tracks = get_tracks_to_download(embedder, n_to_download)

    if not tracks:
        # Scrape known artists more first,
        # then try new artists via listenbrainz

        pass

    [
        fire_and_forget(download(embedder, spotify_id, track_info))
        for spotify_id, track_info in tracks
    ]


async def _artist_musicbrainz_to_spotify(client: SpotifyApiClient, artist: dict) -> dict | None:
    if spotify_id := artist["spotify_id"]:
        return sp_get_artist(client, spotify_id)

    top_tracks = await get_artist_top_track(artist["mbid"], k=3)

    sp_track_match = None
    for track in top_tracks:
        matches = search_track(client, track["isrc"], artist["name"], track["album"], track["name"])

        # TODO: Check match confidence (duration_ms at least)
    else:
        return None

    # TODO: This can misalign when multiple artists on album and in different order
    return sp_get_artist(sp_track_match["spotify_id"])


async def _expand_queue():
    pass

    # Get unprocessed artists

    # If none: listenbrainz similar artists
    artist_mbid = pick_artist()

    similar = [
        sim_art | await mb_get_artist(sim_art["mbid"])
        for sim_art in get_similar_artists(artist_mbid)
    ]

    similar_spotify = [
        await _artist_musicbrainz_to_spotify(sim_art["mbid"], sim_art["spotify_id"])
        for sim_art in similar
    ]


async def scrape_loop():
    pass

    # Get k unprocessed songs
    # Process them


async def embed_loop(embedder: str, embed_func: Callable):
    nudge_downloader(embedder)

    while True:
        track_file = get_track_to_embed(embedder)

        if not track_file:
            nudge_downloader(embedder)

        while not track_file:
            await asyncio.sleep(5)
            track_file = get_track_to_embed(embedder)
            # get_song_to_download(embedder)

        embeddings = embed_func(track_file, spotify_id)

        # Push to db
        push_embeddings(embeddings)

        track_file.unlink()
        nudge_downloader(embedder)


HISTORY_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S%z"


def load_history(dir_path: Path):
    assert dir_path.exists() and dir_path.is_dir(), f"Couldn't find directory at '{dir_path}'"

    for file in dir_path.glob("*.json"):
        with open(filepath, "r") as f:
            listens = [
                {
                    "listened_at": strptime(l["ts"], HISTORY_TIMESTAMP_FORMAT),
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

        # Get all objects whose ID not yet in DB
        new_tracks = filter_unknown_tracks(tracks)

        # Add new tracks to DB with processed=False

        #
