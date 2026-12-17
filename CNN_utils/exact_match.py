import hashlib
from collections import defaultdict

def exact_match_dup(images):
    groups = defaultdict(list)
    for i, img in enumerate(images):
        groups[hashlib.md5(img.tobytes()).hexdigest()].append(i)

    duplicates = [idxs for idxs in groups.values() if len(idxs) > 1]
    return len(duplicates)

