from datetime import datetime
from enum import StrEnum

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, DateTime, Enum, ForeignKey, UniqueConstraint, text
from sqlalchemy.ext.associationproxy import association_proxy
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from collecter.types import StartStopReason, TrackStatus

JUKEMIR_DIM = 4800  # TODO: Verify this number
AUDITUS_DIM = 768

# TODO: Add more constraints


def _str_enum(enum: type[StrEnum]) -> Enum:
    # VARCHAR rather than a Postgres enum, so new members don't need a migration
    return Enum(enum, native_enum=False, length=32, values_callable=lambda e: [m.value for m in e])


def _fk(target: str, **kwargs):
    return mapped_column(ForeignKey(target), **kwargs)


class Base(DeclarativeBase):
    type_annotation_map = {datetime: DateTime(timezone=True)}


class Artist(Base):
    __tablename__ = "artists"
    __table_args__ = (
        CheckConstraint(
            "processed_at IS NULL OR n_albums IS NOT NULL", name="processed_artist_complete"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    spotify_id: Mapped[str | None] = mapped_column(unique=True)
    mbid: Mapped[str | None] = mapped_column(unique=True)
    name: Mapped[str]
    n_albums: Mapped[int | None]
    processed_at: Mapped[datetime | None]
    mb_checked_at: Mapped[datetime | None]


class Album(Base):
    __tablename__ = "albums"

    id: Mapped[int] = mapped_column(primary_key=True)
    spotify_id: Mapped[str | None] = mapped_column(unique=True)
    mbid: Mapped[str | None] = mapped_column(unique=True)
    title: Mapped[str]
    release_year: Mapped[int | None]
    n_tracks: Mapped[int]
    processed_at: Mapped[datetime | None]


class Track(Base):
    __tablename__ = "tracks"
    __table_args__ = (
        CheckConstraint(
            "status = 'pending' OR (album_id IS NOT NULL AND name IS NOT NULL"
            " AND name_normalized IS NOT NULL AND length_ms IS NOT NULL)",
            name="non_pending_track_complete",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    album_id: Mapped[int | None] = _fk("albums.id", index=True)
    mbid: Mapped[str | None] = mapped_column(index=True)
    name: Mapped[str | None]
    name_normalized: Mapped[str | None] = mapped_column(index=True)
    length_ms: Mapped[int | None]
    status: Mapped[TrackStatus] = mapped_column(
        _str_enum(TrackStatus), server_default=TrackStatus.PENDING, index=True
    )
    mb_checked_at: Mapped[datetime | None]
    download_error_at: Mapped[datetime | None]
    download_tries: Mapped[int] = mapped_column(server_default=text("0"))

    artists: Mapped[list["Artist"]] = relationship(
        secondary="artist_tracks", back_populates="tracks", lazy="selectin"
    )

    spotify_ids: Mapped[list["TrackSpotifyID"]] = relationship(
        back_populates="tracks", lazy="selectin"
    )

    @property
    def isrcs(self) -> set[str]:
        return {s.isrc for s in self.spotify_ids if s.isrc}


class TrackSpotifyID(Base):
    __tablename__ = "track_spotify_ids"

    spotify_id: Mapped[str] = mapped_column(primary_key=True)
    track_id: Mapped[int] = _fk("tracks.id", index=True)
    isrc: Mapped[str | None] = mapped_column(index=True)


class ArtistTrack(Base):
    __tablename__ = "artist_tracks"

    artist_id: Mapped[int] = _fk("artists.id", primary_key=True)
    track_id: Mapped[int] = _fk("tracks.id", primary_key=True, index=True)


class ArtistAlbum(Base):
    __tablename__ = "artist_albums"

    artist_id: Mapped[int] = _fk("artists.id", primary_key=True)
    album_id: Mapped[int] = _fk("albums.id", primary_key=True, index=True)


class ArtistSimilarity(Base):
    __tablename__ = "artist_similarity"

    artist_a_id: Mapped[int] = _fk("artists.id", primary_key=True)
    artist_b_id: Mapped[int] = _fk("artists.id", primary_key=True, index=True)
    source: Mapped[str] = mapped_column(primary_key=True)
    similarity: Mapped[float]


class Tag(Base):
    __tablename__ = "tags"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    type: Mapped[str]
    source: Mapped[str]


class TagParent(Base):
    __tablename__ = "tag_parents"
    __table_args__ = (CheckConstraint("parent_id <> child_id", name="no_self_parent"),)

    parent_id: Mapped[int] = _fk("tags.id", primary_key=True)
    child_id: Mapped[int] = _fk("tags.id", primary_key=True, index=True)
    relation: Mapped[str] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(primary_key=True)


class ArtistTag(Base):
    __tablename__ = "artist_tags"

    artist_id: Mapped[int] = _fk("artists.id", primary_key=True)
    tag_id: Mapped[int] = _fk("tags.id", primary_key=True, index=True)
    source: Mapped[str] = mapped_column(primary_key=True)
    count: Mapped[int | None]


class TrackTag(Base):
    __tablename__ = "track_tags"

    track_id: Mapped[int] = _fk("tracks.id", primary_key=True)
    tag_id: Mapped[int] = _fk("tags.id", primary_key=True, index=True)
    source: Mapped[str] = mapped_column(primary_key=True)
    count: Mapped[int | None]


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    spotify_id: Mapped[str] = mapped_column(unique=True)
    name: Mapped[str]


class Playlist(Base):
    __tablename__ = "playlists"

    id: Mapped[int] = mapped_column(primary_key=True)
    spotify_id: Mapped[str] = mapped_column(unique=True)
    name: Mapped[str]
    owner_id: Mapped[int | None] = _fk("users.id", index=True)


class PlaylistTrack(Base):
    __tablename__ = "playlist_tracks"

    playlist_id: Mapped[int] = _fk("playlists.id", primary_key=True)
    track_id: Mapped[int] = _fk("tracks.id", primary_key=True, index=True)
    added_at: Mapped[datetime | None]


class Listen(Base):
    __tablename__ = "listens"
    __table_args__ = (
        UniqueConstraint("user_id", "track_id", "ended_at"),
        CheckConstraint(
            "NOT from_history OR ms_played IS NOT NULL", name="history_listen_has_ms_played"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = _fk("users.id")
    track_id: Mapped[int] = _fk("tracks.id", index=True)
    ended_at: Mapped[datetime]
    reason_start: Mapped[StartStopReason] = mapped_column(
        _str_enum(StartStopReason), server_default=StartStopReason.UNKNOWN
    )
    reason_end: Mapped[StartStopReason] = mapped_column(
        _str_enum(StartStopReason), server_default=StartStopReason.UNKNOWN
    )
    from_history: Mapped[bool]
    ms_played: Mapped[int | None]


class ListenChunk(Base):
    __tablename__ = "listen_chunks"

    id: Mapped[int] = mapped_column(primary_key=True)
    listen_id: Mapped[int] = mapped_column(ForeignKey("listens.id", ondelete="CASCADE"), index=True)
    from_ms: Mapped[int]
    to_ms: Mapped[int]


class _EmbeddingChunk:
    track_id: Mapped[int] = _fk("tracks.id", primary_key=True)
    chunk_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    from_s: Mapped[float]
    to_s: Mapped[float]


class EmbeddingJukeMIR(_EmbeddingChunk, Base):
    __tablename__ = "embedding_chunks_jukemir"

    embedding = mapped_column(Vector(JUKEMIR_DIM), nullable=False)


class EmbeddingAuditus(_EmbeddingChunk, Base):
    __tablename__ = "embedding_chunks_auditus"

    embedding = mapped_column(Vector(AUDITUS_DIM), nullable=False)


Embedding = EmbeddingAuditus | EmbeddingJukeMIR


async def create_schema(engine: AsyncEngine) -> None:
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
