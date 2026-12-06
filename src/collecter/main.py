
# Listen tracker loop
    # Pushes to DB
        # Processes new songs

# Ingest history/playlist
    # Populate DB



def _embed_track():
    pass

def _get_track():
    # Look for already downloaded for other embedder, but not embedded by this one yet - saves a download

    # listenbrainz

    pass

def embed_loop(embedder_name: str, embed_func: Callable):
    while True:
        # Pulls unembedded from DB
        track = _get_track(embedder_name)

        filepath = download(track.spotify_id)

        embeddings = embed_func(filepath, track.spotify_id)

        # Push to db

        # Remove download



def load_history():


