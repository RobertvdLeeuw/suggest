from enum import Enum

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Boolean, CheckConstraint, Column, DateTime
from sqlalchemy import Enum as SQLEnum
from sqlalchemy import (
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    Numeric,
    String,
    Time,
    UniqueConstraint,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func


class MetadataType(Enum):
    tag = "tag"
    genre = "genre"


class StartEndReason(Enum):
    selected = "selected"
    skipped = "skipped"
    trackdone = "trackdone"
    restarted = "restarted"
    unknown = "unknown"


Base = declarative_base()


class Song(Base):
    __tablename__ = "songs"

    song_id = Column(Integer, primary_key=True, autoincrement=True)
    spotify_id = Column(String(255), unique=True, nullable=False)
    song_name = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=func.now())

    artists = relationship("Artist", secondary="song_artist", back_populates="songs")
    extra_data = relationship("SongMetadata", back_populates="song", cascade="all, delete-orphan")
    listens = relationship("Listen", back_populates="song", cascade="all, delete-orphan")
    suggested_songs = relationship("Suggested", back_populates="song", cascade="all, delete-orphan")

    # Embeddings relationships
    jukemir_embeddings = relationship(
        "EmbeddingJukeMIR", back_populates="song", cascade="all, delete-orphan"
    )
    jukemir_pca_embeddings = relationship(
        "EmbeddingJukeMIRPCA250", back_populates="song", cascade="all, delete-orphan"
    )
    auditus_embeddings = relationship(
        "EmbeddingAuditus", back_populates="song", cascade="all, delete-orphan"
    )
    auditus_pca_embeddings = relationship(
        "EmbeddingAuditusPCA250", back_populates="song", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_songs_spotify_id", "spotify_id"),
        Index("idx_songs_name", "song_name"),
        Index("idx_songs_created_at", "created_at"),
    )


class Artist(Base):
    __tablename__ = "artists"

    artist_id = Column(Integer, primary_key=True, autoincrement=True)
    spotify_id = Column(String(255), unique=True, nullable=False)
    artist_name = Column(String(255), nullable=False)
    entirely_queued = Column(Boolean, default=False)
    similar_queued = Column(Boolean, default=False)

    songs = relationship("Song", secondary="song_artist", back_populates="artists")
    extra_data = relationship(
        "ArtistMetadata", back_populates="artist", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_artists_spotify_id", "spotify_id"),
        Index("idx_artists_name", "artist_name"),
        Index("idx_artists_queued_status", "entirely_queued", "similar_queued"),
    )


class SongArtist(Base):
    __tablename__ = "song_artist"

    song_id = Column(
        Integer,
        ForeignKey("songs.song_id", onupdate="CASCADE", ondelete="CASCADE"),
        primary_key=True,
    )
    artist_id = Column(
        Integer,
        ForeignKey("artists.artist_id", onupdate="CASCADE", ondelete="CASCADE"),
        primary_key=True,
    )

    __table_args__ = (
        Index("idx_song_artist_song_id", "song_id"),
        Index("idx_song_artist_artist_id", "artist_id"),
    )


class ArtistMetadata(Base):
    __tablename__ = "artist_metadata"

    metadata_id = Column(Integer, primary_key=True, autoincrement=True)
    artist_id = Column(Integer, ForeignKey("artists.artist_id"), nullable=False)
    type = Column(SQLEnum(MetadataType), default=MetadataType.genre)
    value = Column(String(255), nullable=False)
    source = Column(String(100), nullable=False)
    parent_id = Column(Integer, ForeignKey("artist_metadata.metadata_id"))

    artist = relationship("Artist", back_populates="extra_data")

    parent = relationship("ArtistMetadata", remote_side=[metadata_id], back_populates="children")
    children = relationship("ArtistMetadata", back_populates="parent")

    __table_args__ = (
        Index("idx_artist_metadata_artist_id", "artist_id"),
        Index("idx_artist_metadata_type", "type"),
        Index("idx_artist_metadata_value", "value"),
        Index("idx_artist_metadata_source", "source"),
        Index("idx_artist_metadata_parent_id", "parent_id"),
        # Prevent duplicate metadata for same artist
        UniqueConstraint("artist_id", "type", "value", "source", name="uq_artist_metadata"),
    )


class SongMetadata(Base):
    __tablename__ = "song_metadata"

    metadata_id = Column(Integer, primary_key=True, autoincrement=True)
    song_id = Column(Integer, ForeignKey("songs.song_id"), nullable=False)
    type = Column(SQLEnum(MetadataType), default=MetadataType.genre)
    value = Column(String(255), nullable=False)
    source = Column(String(100), nullable=False)
    parent_id = Column(Integer, ForeignKey("song_metadata.metadata_id"))

    song = relationship("Song", back_populates="extra_data")

    parent = relationship("SongMetadata", remote_side=[metadata_id], back_populates="children")
    children = relationship("SongMetadata", back_populates="parent")

    __table_args__ = (
        Index("idx_song_metadata_song_id", "song_id"),
        Index("idx_song_metadata_type", "type"),
        Index("idx_song_metadata_value", "value"),
        Index("idx_song_metadata_source", "source"),
        Index("idx_song_metadata_parent_id", "parent_id"),
        # Prevent duplicate metadata for same song
        UniqueConstraint("song_id", "type", "value", "source", name="uq_song_metadata"),
    )
