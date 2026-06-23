import os
import glob
from collections import defaultdict
from STFT import sampling, get_spectrogram
from constellation import get_constellation
from database_matching import get_pairs, match

# --- Parameters ---
f_sampling      = 8000
freq_neighborhood = 50
time_neighborhood = 2
margin           = 4       # threshold = mean(spectrogram) + margin
time_target_min  = 5
time_target_max  = 40


def fingerprint(signal, f_s=f_sampling):
    """Full pipeline: raw signal → list of (hash_key, t_anchor) pairs."""
    spectrogram   = get_spectrogram((signal, f_s))
    constellation = get_constellation(spectrogram, freq_neighborhood, time_neighborhood, margin)
    return get_pairs(constellation, time_target_min, time_target_max)


def create_database(data_dir):
    """
    Scan data_dir for .wav files and build a fingerprint database.

    Returns
    -------
    database : dict  {hash_key: [(song_id, t), ...]}
    songs    : dict  {song_id: song_name}
    """
    database = defaultdict(list)
    songs    = {}

    wav_files = sorted(glob.glob(os.path.join(data_dir, "*.wav")))
    if not wav_files:
        print(f"No .wav files found in '{data_dir}'.")
        return dict(database), songs

    for song_id, filepath in enumerate(wav_files):
        song_name = os.path.splitext(os.path.basename(filepath))[0]
        songs[song_id] = song_name
        print(f"  [{song_id}] Indexing '{song_name}'...")

        signal, _ = sampling(filepath, f_sampling)
        pairs = fingerprint(signal)

        for hash_key, t1 in pairs:
            database[hash_key].append((song_id, t1))

        print(f"       → {len(pairs)} hashes generated.")

    return dict(database), songs


def song_recognition(signal, database):
    """Return the song_id of the best match, or None if no match found."""
    sample_hashes = fingerprint(signal)
    return match(database, sample_hashes)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    data_dir = os.path.join(os.path.dirname(__file__), "data")

    print("=== Building database ===")
    database, songs = create_database(data_dir)
    print(f"\nDatabase: {len(database)} unique hashes across {len(songs)} song(s).\n")

    if not songs:
        print("No songs indexed. Add .wav files to the data/ folder and re-run.")
        exit(0)

    # --- Demo: extract a clip from the first song and try to recognise it ---
    first_song_path = sorted(glob.glob(os.path.join(data_dir, "*.wav")))[0]
    first_song_name = os.path.splitext(os.path.basename(first_song_path))[0]

    full_signal, sr = sampling(first_song_path, f_sampling)
    duration = len(full_signal) / sr
    print(f"=== Recognition demo ===")
    print(f"Song: '{first_song_name}' ({duration:.1f}s)")

    clip_start_sec = min(30.0, duration * 0.3)
    clip_len_sec   = min(15.0, duration - clip_start_sec)

    start = int(clip_start_sec * sr)
    end   = start + int(clip_len_sec * sr)
    clip  = full_signal[start:end]

    print(f"Clip: t={clip_start_sec:.0f}s → t={clip_start_sec + clip_len_sec:.0f}s ({clip_len_sec:.0f}s)\n")

    matched_id = song_recognition(clip, database)

    if matched_id is not None and matched_id in songs:
        matched_name = songs[matched_id]
        correct = matched_name == first_song_name
        print(f"Result : '{matched_name}'  {'✓ correct' if correct else '✗ wrong'}")
    else:
        print("Result : No match found.")
