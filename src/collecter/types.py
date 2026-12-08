from enum import Enum

# Worth some extra hinting since this is our 'main' API
SpotifyTrackID = str
SpotifyAlbumID = str
SpotifyArtistID = str
SpotifyPlaylistID = str


class TrackStatus(Enum):
    pending = "pending"
    processced = "processed"


class StartStopReason(Enum):
    selected = "selected"
    skipped = "skipped"
    trackdone = "trackdone"
    restarted = "restarted"
    unknown = "unknown"
