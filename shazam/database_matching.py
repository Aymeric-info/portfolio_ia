from collections import Counter, defaultdict

def get_pairs(constellation:list, time_target_min:int, time_target_max:int):
    sample_hashes = []
    n = len(constellation)

    for i in range(n):
        t1, k1 = constellation[i]
        for j in range(i+1, n):
            t2, k2 = constellation[j]
            delta = t2 - t1
            if delta < time_target_min:
                continue
            if delta > time_target_max:
                break

            sample_hashes.append(((k1, k2, delta), t1))
    return sample_hashes

def match(database:dict, sample_hashes:list):
    """
    database = {hash_key:[(song_id1, t1), (song_id2, t2)...], ...}
    """
    match_counts = defaultdict(Counter)

    for hash_key, t_sample in sample_hashes:
        if hash_key in database:
            for song_id, t_db in database[hash_key]:
                
                offset = t_db - t_sample
                
                match_counts[song_id][offset] += 1

    # we search for the song_id with the biggest count of offset (which means it is approx. constant)
    best_song_id = None
    max_matches = 0
    
    for song_id, offsets_counter in match_counts.items():
        if not offsets_counter:
            continue
        
        # most_common(1) returns [(most_common_offset, counter)]
        _, count = offsets_counter.most_common(1)[0]

        if count > max_matches:
            max_matches = count
            best_song_id = song_id
    
    return best_song_id