from auditus.transform import AudioArray, AudioEmbedding, AudioLoader, Pooling, Resampling

SEGMENT_OVERLAP_S = 1
SEGMENT_LENGTH_S = 10
SAMPLE_RATE = 16_000  # Target rate audio is resampled to before embedding


_MODEL = None

NAME = "auditus"


def embed(filepath: str, track_id: str):
    global _MODEL

    # LOGGER.debug(f"Starting Auditus embedding for file: {filepath}")

    audio = AudioLoader.load_audio(filepath)
    audio = AudioArray(a=np.mean(audio, axis=1), sr=audio.sr)  # Stereo -> Mono
    audio = Resampling(target_sr=SAMPLE_RATE)(audio)

    length = floor(len(audio.a) / SAMPLE_RATE)

    embeddings = []
    for i, offset in enumerate(
        range(0, length, SEGMENT_LENGTH_S - SEGMENT_OVERLAP_S), start=1
    ):  # Seconds
        segment_duration = min(SEGMENT_LENGTH_S, floor(len(audio.a) / SAMPLE_RATE - offset))
        # LOGGER.debug(
        #     f"Processing segment {i} at offset {offset}s/{length}s of {filepath}, "
        #     f"duration {segment_duration}s"
        # )
        offset_sr = offset * SAMPLE_RATE

        audio_chunk = AudioArray(
            a=audio.a[offset_sr : (offset_sr + segment_duration) * SAMPLE_RATE], sr=SAMPLE_RATE
        )

        if _MODEL is None:
            # This loads the entire model every time, so we need to save it (whereas JukeMIR is a singleton).
            _MODEL = AudioEmbedding(return_tensors="pt")

        emb = _MODEL(audio_chunk)

        emb = Pooling(pooling="mean")(emb)
        embeddings.append(
            EmbeddingAuditus(
                chunk_id=i,
                embedding=emb.numpy(),
                track_id=track_id,
                from_ms=offset * 1000,
                to_ms=(offset + segment_duration) * 1000,
            )
        )

    # LOGGER.info(f"Auditus embedding of '{filepath}' successful.")
    return embeddings
