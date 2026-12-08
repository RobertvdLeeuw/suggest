from collecter.types import SpotifyTrackID


def get_track_info(spotify_id: SpotifyTrackID):
    pass


def push_track():
    pass


def push_artist():
    pass


def push_artist_similarity():
    pass


def push_album():
    pass


def pick_artist() -> str:
    pass


def get_unprocessed_artists():
    pass  # artist ID + already processed albums + already processed tracks from not-fully-processed albums


def push_listen():
    pass


def push_embeddings():
    pass


def get_unembedded() -> list[SpotifyTrackID]:
    pass


def filter_unknown_tracks(track_ids: list[SpotifyTrackID]) -> list[SpotifyTrackID]:
    pass


def push_downloading_error(spotify_id: SpotifyTrackID):
    pass
