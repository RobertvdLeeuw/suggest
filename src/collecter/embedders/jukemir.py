SEGMENT_OVERLAP_S = 1
SEGMENT_LENGTH_S = 24
MODEL_LAYER = 36


NAME = "jukemir"

# TODO: RESOLVE CONFLICT BETWEEN OPENAI JUKEBOX AND SPOTDL JUKEBOX


def embed(filepath: str, track_id: str):
    import jukemirlib

    # LOGGER.debug(f"Starting JukeMIR embedding for file: {filepath}")

    length = floor(lr.get_duration(filename=filepath))
    # LOGGER.debug(f"Audio duration detected: {length} seconds for {filepath}")

    embeddings = []

    for i, offset in enumerate(range(0, length, SEGMENT_LENGTH_S - SEGMENT_OVERLAP_S), start=1):
        segment_duration = min(SEGMENT_LENGTH_S, length - offset)
        # LOGGER.debug(
        #     f"Processing segment {i} at offset {offset}s/{length}s of {filepath}, "
        #     f"duration {segment_duration}s"
        # )
        audio = jukemirlib.load_audio(filepath, offset=offset, duration=segment_duration)

        emb = jukemirlib.extract(audio, layers=[MODEL_LAYER], meanpool=True)[MODEL_LAYER]
        embeddings.append(
            EmbeddingJukeMIR(
                chunk_id=i,
                embedding=emb,
                track_id=track_id,
                from_ms=offset * 100,
                to_ms=(offset + segment_duration) * 1000,
            )
        )

    # LOGGER.info(f"JukeMIR embedding of '{filepath}' successful.")
    return embeddings
