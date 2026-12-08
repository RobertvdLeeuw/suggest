from collecter.types import SpotifyAlbumID, SpotifyArtistID, SpotifyTrackID
from models import Album, Artist, Listen, Track


def get_track_info(spotify_id: SpotifyTrackID):
    pass


def push_track(track: Track):
    # TODO: Handle duplicates
    # Spotify ID already known: skip.
    # ISRC matches: add it as another ID for that song.
    # Same primary artist, normalized title, and duration within about 5 s: same, add the ID.
    # Otherwise: new song, and this version is canon.

    pass


def push_artist(artist: Artist):
    pass


def push_artist_similarity():
    pass


def push_album(album: Album):
    pass


def pick_artist_to_expand() -> Artist:
    # NOTE: As soon as this func becomes more than just DB querying, try to find a better home for it
    pass


def get_unprocessed_tracks(k: int = 10) -> list[Track]:
    pass


def get_unprocessed_artists(k: int = 3) -> list[Artist]:
    pass  # artist ID + already processed albums + already processed tracks from not-fully-processed albums


def push_listen(listen: Listen):
    pass


def push_embeddings():
    pass


def get_unembedded() -> list[Track]:
    pass


def filter_unknown_tracks(ids: list[SpotifyTrackID]) -> list[SpotifyTrackID]:
    pass


def push_downloading_error(id: SpotifyTrackID):
    pass
