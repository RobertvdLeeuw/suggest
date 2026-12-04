
def _get_client():



async def search(self, spotify_id: str) -> dict | None:
    songs = await _get_client().search, [f"https://open.spotify.com/track/{spotify_id}"]

    if not songs:
        return None

    song = songs[0]
    return {"spotify_id": spotify_id, "name": song.name, "artist": song.artist, "song": song}


async def download(self, candidate: dict) -> Path:
    _, file_path = await _get_client().download(candidate["song"])

    if not file_path or not Path(file_path).exists():
        raise DownloaderError(f"Download failed or file not found: {file_path}")

    return Path(file_path)
