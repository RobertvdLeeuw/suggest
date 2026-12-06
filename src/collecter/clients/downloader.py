import asyncio
from contextlib import AsyncExitStack
from datetime import timedelta
from datetime.datetime import fromtimestamp, now
from pathlib import Path

import spotdl.download.downloader as dl_mod
from spotdl import Spotdl
from spotdl.types.options import DownloaderOptions

# So we don't need to pass genres to avoid the spotify API hit (see _prepopulate_song)
dl_mod.embed_metadata = lambda *a, **kw: None

from spotdl.types.song import Song
from spotipy import Spotify
from spotipy.cache_handler import MemoryCacheHandler
from spotipy.oauth2 import SpotifyOAuth

from collecter.clients.spotify import REDIRECT_URL, SCOPES
from collecter.clients.utils import get_secret

DOWNLOADING_LOC = Path("./data/downloading")
DOWNLOAD_DONE_LOC = Path("./data/downloaded")
MAX_FILE_AGE = timedelta(days=1)

_stack: AsyncExitStack | None = None
_spotipy_client: Spotify | None = None
_spotdl_client: Spotdl | None = None


async def start(email: str | None = None) -> MusicBrainzClient:
    global _stack, _spotipy_client, _spotdl_client

    if _spotdl_client is not None:
        return _spotdl_client

    token_info = {
        "access_token": get_secret("spotify/tokens/access"),
        "token_type": "Bearer",
        "expires_in": 3600,
        "scope": SCOPES,
        # Set expires_at to 0 if you don't know when the access token expires.
        # Spotipy will automatically use the refresh_token to fetch a fresh one on the first call.
        "expires_at": 0,
        "refresh_token": get_secret("spotify/tokens/refesh"),
    }

    cache_handler = MemoryCacheHandler()
    cache_handler.save_token_to_cache(token_info)

    _spotipy_client = Spotify(
        auth_manager=SpotifyOAuth(
            client_id=get_secret("spotify/client/id"),
            client_secret=get_secret("spotify/client/secret"),
            scope=SCOPES,
            redirect_uri=REDIRECT_URL,
            cache_handler=cache_handler,
            open_browser=False,
        )
    )

    _stack = AsyncExitStack()
    _spotdl_client = await _stack.enter_async_context(
        Spotdl(
            client_id=get_secret("spotify/client/id"),
            client_secret=get_secret("spotify/client/secret"),
            spotify_client=_spotipy_client,
            downloader_settings=DownloaderOptions(
                format="wav",
                output=str(DOWNLOADING_LOC / "{track-id}.{output-ext}"),
                simple_tui=True,
                print_download_errors=False,
                overwrite="force",
            ),
        )
    )
    return _spotdl_client


async def stop() -> None:
    global _stack, _spotdl_client, _spotipy_client
    if _stack is not None:
        await _stack.aclose()
    _stack = _spotdl_client = _spotipy_client = None


def _get_client() -> Spotdl:
    assert _spotdl_client is not None, "SpotDl client not initialized yet."
    return _spotdl_client


def _prepopulate_song(
    song_id: str,
    name: str,
    artists: list[str],
    duration: int,
    isrc: str | None = None,
) -> Song:
    """Thin Song from DB fields. Dummies for the rest so spotDL skips reinit_song."""
    return Song.from_missing_data(
        # real data (used by matching)
        name=name,
        artists=artists,
        artist=artists[0],
        duration=duration,  # seconds
        song_id=song_id,
        url=f"https://open.spotify.com/track/{song_id}",
        isrc=isrc or "",
        # non-None dummies: these six only exist to dodge the reinit_song check
        genres=[],
        disc_count=0,
        tracks_count=0,
        track_number=0,
        album_id="",
        album_artist="",
        # dummies for the tag writer (embed_wav_file)
        album_name="",
        disc_number=0,
        year=0,
        date="",
        publisher="",
        # stay None: skips the cover download and the copyright tag
        copyright_text=None,
        cover_url=None,
    )


async def _get_or_await_existing(embedder_name: str, spotify_id: str) -> Path | None:
    def copy_songfile_if_existing() -> Path | None:
        # If already downloaded for other embedder, hardlink and return

        matches = list(DOWNLOAD_DONE_LOC.glob(f"**/{spotify_id}.*"))
        match = matches[0] if matches else None

        if match:
            destination_filepath = DOWNLOAD_DONE_LOC / embedder_name / match.name
            match.hardlink_to(destination_filepath)
            return destination_filepath

    if copy := copy_songfile_if_existing():
        return copy

    marker_path = DOWNLOADING_LOC / f"{spotify_id}.marker"
    if not marker_path.exists():
        return None

    while marker_path.exists():
        await asyncio.sleep(5)

        if copy := copy_songfile_if_existing():
            return copy


async def download(embedder_name: str, spotify_id: str, song_info: dict) -> Path | None:
    if match := await _get_or_await_existing(embedder_name, spotify_id):
        return match

    (DOWNLOADING_LOC / f"{spotify_id}.marker").touch()

    _, filepath = await _get_client().downloader.pool_download(
        _prepopulate_song(song_id=spotify_id, **song_info)
    )

    assert filepath and filepath.exists(), f"Downloaded song under '{filepath}' but file not found"
    filepath.rename(DOWNLOAD_DONE_LOC / embedder_name / f"{spotify_id}.{filepath.suffix}")

    (DOWNLOADING_LOC / f"{spotify_id}.marker").unlink()

    return filepath


def get_song_to_embed(embedder: str) -> Path | None:
    files = list((DOWNLOAD_DONE_LOC / embedder).iterdir())

    if not files:
        return None

    oldest = min(files, key=lambda file: file.stat().st_mtime)

    return oldest


def discard_old():
    """Removes song files over a day old, as a catch-all for any desyncs"""

    for file in DOWNLOADING_LOC.glob("**/*"):
        if file.is_dir():
            continue

        if fromtimestamp(file.stat().st_mtime) > now() - MAX_FILE_AGE:
            continue

        file.unlink(missing_ok=True)
