from collecter.types import SpotifyAlbumID, SpotifyArtistID, SpotifyTrackID
from models import Album, Artist, Embedding, Listen, Track


async def get_track_info(spotify_id: SpotifyTrackID) -> Track:
    pass


async def already_embedded(embedder: str, spotify_ids: SpotifyTrackID) -> bool:
    pass


async def push_track(track: Track):
    # TODO: Handle duplicates
    # Spotify ID already known: skip.
    # ISRC matches: add it as another ID for that song.
    # Same primary artist, normalized title, and duration within about 5 s: same, add the ID.
    # Otherwise: new song, and this version is canon.

    pass


async def push_artist(artist: Artist):
    pass


async def push_artist_similarity():
    pass


async def push_album(album: Album):
    pass


async def pick_artist_to_expand() -> Artist:
    # NOTE: As soon as this func becomes more than just DB querying, try to find a better home for it
    pass


async def get_unprocessed_tracks(k: int = 10) -> list[Track]:
    pass


async def get_unprocessed_artists(k: int = 3) -> list[Artist]:
    pass  # artist ID + already processed albums + already processed tracks from not-fully-processed albums


async def push_listen(listen: Listen):
    pass


async def push_embeddings(emb: Embedding):
    pass


async def get_unembedded(k: int) -> list[Track]:
    pass


async def filter_unknown_tracks(ids: list[SpotifyTrackID]) -> list[SpotifyTrackID]:
    pass


async def push_downloading_error(id: SpotifyTrackID):
    pass
