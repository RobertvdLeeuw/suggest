from datetime import timedelta
from datetime.datetime import fromtimestamp, now
from pathlib import Path

from spotdl import Spotdl

_client = None


def start(client: Spotify):
    spotdl = Spotdl(spotify_client=spotify_client,
                    downloader_settings=DownloaderOptions(format="wav",
                                                          simple_tui=True,
                                                          print_download_errors=False,
                                                          output=DOWNLOAD_LOC),

DOWNLOAD_LOC = Path("./downloads")
DOWNLOAD_LOC = Path("./downloading")
MAX_FILE_AGE = timedelta(days=1)


def _get_client(): pass





def download(embedder_name: str, spotify_id: str) -> str | None:
    matches = list(DOWNLOAD_LOC.glob(f"**/{spotify_id}.*"))
    match = matches[0] if matches else None

    if match:
        destination_filepath = DOWNLOAD_LOC / embedder_name / match.name
        match.hardlink_to(destination_filepath)
        return str(destination_filepath)

    matches = _get_client().search([f"https://open.spotify.com/track/{spotify_id}"])
    match = matches[0] if matches else None

    if not match: return None

    _, filepath = spotdl.download(match)

    assert filepath and filepath.exists(), f"Downloaded song under '{filepath}' but file not found"
    filepath.rename(DOWNLOAD_LOC / embedder_name / f"{spotify_id}.{filepath.suffix}")

    return str(filepath)


def discard_old():
    """Removes song files over a day old, as a catch-all for any desyncs"""

    for file in DOWNLOAD_LOC.glob("**/*"):
        if file.is_dir():
            continue

        if fromtimestamp(file.stat().st_mtime) > now() - MAX_FILE_AGE:
            continue

        file.unlink()
