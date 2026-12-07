# Listen tracker loop
# Pushes to DB
# Processes new songs

# Ingest history/playlist
# Populate DB


import asyncio
from pathlib import Path
from typing import Callable

from collecter.clients import spotify
from collecter.clients.downloader import (
    DOWNLOAD_DONE_LOC,
    DOWNLOADING_LOC,
    MAX_FILES_PER_EMBEDDER,
    download,
    get_track_to_embed,
)
from collecter.db_queries import push_downloading_error, push_embeddings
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


async def scrape_loop():
    pass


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


def load_history(filepath: Path):
    assert filepath.exists() and filepath.suffix == "json", (
        f"Couldn't find a JSON file at '{filepath}'"
    )

    raise NotImplementedError()
