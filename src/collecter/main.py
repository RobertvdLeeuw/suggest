
# Listen tracker loop
    # Pushes to DB
        # Processes new songs

# Ingest history/playlist
    # Populate DB



def _embed_track():
    pass

def _get_track():
    # Look for already downloaded for other embedder, but not embedded by this one yet - saves a download
    already_downloaded = ()

    matches_downloaded = list(filter(lambda x: x.isfile(), DOWNLOAD_DONE_LOC.glob(f"**/*")))
    # Query DB for those

    matches_downloading = list(filter(lambda x: x.isfile(), DOWNLOAD_DONE_LOC.glob(f"**/*")))
    # Query DB for those

    # Query DB for any N unembedded

    # listenbrainz

def embed_loop(embedder_name: str, embed_func: Callable):
    while True:
        # Pulls unembedded from DB
        track = _get_track(embedder_name)

        filepath = download(track.spotify_id)

        embeddings = embed_func(filepath, track.spotify_id)

        # Push to db

        # Remove download



def load_history():


