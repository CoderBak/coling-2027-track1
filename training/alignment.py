"""Training-only alignment and paired excerpt selection on the official draft/revision pairs.

The character traceback is a portable NumPy implementation. Its plain Python loop
is intended for inspection and small examples. The training job compiled the
same function with numba.njit for speed.
"""
import unicodedata

import numpy as np

SEED = 20261223
EOS = 248044


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def trace(src, dst):
    """One byte per DP cell. Prefer diagonal, then deletion, then insertion."""
    m, n = len(src), len(dst)
    choice = np.empty((m, n), dtype=np.uint8)
    prev = np.arange(n + 1, dtype=np.int32)
    curr = np.empty_like(prev)
    for i in range(m):
        curr[0] = i + 1
        for j in range(n):
            delta = 0 if src[i] == dst[j] else 1
            cost = prev[j] + delta
            op = delta
            if prev[j + 1] + 1 < cost:
                cost = prev[j + 1] + 1
                op = 2
            if curr[j] + 1 < cost:
                cost = curr[j] + 1
                op = 3
            curr[j + 1] = cost
            choice[i, j] = op
        curr, prev = prev, curr
    changed = np.zeros(n, dtype=np.uint8)
    operations = np.zeros(4, dtype=np.int32)
    i, j = m, n
    while i or j:
        code = 3 if i == 0 else 2 if j == 0 else choice[i - 1, j - 1]
        operations[code] += 1
        if code <= 1:
            i -= 1
            j -= 1
            if code == 1:
                changed[j] = 1
        elif code == 2:
            i -= 1
            if n:
                changed[min(j, n - 1)] = 1
        else:
            j -= 1
            changed[j] = 1
    return changed, operations, int(prev[n])


def project(encoded, points):
    offsets = np.asarray(encoded.offsets)
    if offsets.shape != (len(encoded.ids), 2) or not len(offsets):
        raise ValueError("Offsets")
    a, b = offsets.T
    if a.min() < 0 or b.max() > len(points) or (a >= b).any():
        raise ValueError("Empty or out-of-range offset")
    indices = np.zeros(len(points) + 1, dtype=np.int32)
    np.add.at(indices, a, 1)
    np.add.at(indices, b, -1)
    if (np.cumsum(indices)[:-1] == 0).any():
        raise ValueError("Uncovered characters")
    counts = np.r_[0, np.cumsum(points)]
    return (counts[b] > counts[a]).astype(np.uint8)

def revision_marks(draft, revision, tokenizer):
    """Return one change bit per revision token before EOS or padding."""
    h, r = normalize(draft), normalize(revision)
    if not h or not r:
        raise ValueError("Empty draft or revision")
    marked, _, _ = trace(np.frombuffer(h.encode("utf-32-le"), "<u4"),
                         np.frombuffer(r.encode("utf-32-le"), "<u4"))
    return project(tokenizer.encode(r, add_special_tokens=False), marked)


def token_labels(label, size, marks=None):
    """Document targets in task order, with an ignored end token."""
    if label not in (0, 1, 2) or size < 1:
        raise ValueError("Expected a document class and a positive content length")
    tags = np.full(size + 1, label, dtype=np.int64)
    if label == 2:
        if marks is None or np.shape(marks) != (size,):
            raise ValueError("Each revision token needs a change bit")
        tags[:-1] = np.where(marks, 2, 0)
    tags[-1] = -100
    return tags


def shared_window(draft, revision, marks, width):
    """Find an unmarked window also occurring verbatim in the normalized draft.

    Scan the start of each qualifying unmarked run, then move the window
    if tokenization changed at its left boundary. Return token offsets.
    """
    changed = np.r_[-1, np.flatnonzero(marks), len(revision)]
    runs = np.flatnonzero(np.diff(changed) > width)
    if not len(runs):
        return None
    source = draft.tobytes()
    for k in runs:
        for start in range(changed[k] + 1, changed[k + 1] - width + 1):
            block = revision[start:start + width]
            target = block.tobytes()
            offset = source.find(target)
            while offset != -1:
                if offset % draft.itemsize == 0:
                    pos = offset // draft.itemsize
                    assert np.array_equal(draft[pos:pos + width], block)
                    assert not marks[start:start + width].any()
                    return int(pos), int(start)
                offset = source.find(target, offset + 1)
    return None


def lexical(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def sparse_pair(draft, revision, marks, candidates, tokenizer, rng):
    """Pick a 128-token revision window with two unique matching draft anchors.

    A matching span in the draft may have 112 to 144 tokens. The two inner
    passages must differ after ignoring punctuation, whitespace and case.
    Return half-open token intervals, never source IDs or offsets as features.
    """
    if not len(candidates):
        return None
    raw = draft.tobytes()
    unit = draft.itemsize
    for start in rng.permutation(candidates):
        start = int(start)
        end = start + 128
        if marks[start:start + 8].any() or marks[end - 8:end].any():
            continue
        a, b = revision[start:start + 8].tobytes(), revision[end - 8:end].tobytes()
        left, right = raw.find(a), raw.find(b)
        if left < 0 or right < 0 or left % unit or right % unit:
            continue
        if raw.rfind(a) != left or raw.rfind(b) != right:
            continue
        i, j = left // unit, right // unit + 8
        if not 112 <= j - i <= 144:
            continue
        original = tokenizer.decode(draft[i:j].tolist(), skip_special_tokens=False)
        edited = tokenizer.decode(revision[start:end].tolist(), skip_special_tokens=False)
        if "\ufffd" in original or "\ufffd" in edited:
            continue
        if not lexical(edited) or lexical(original) == lexical(edited):
            continue
        if lexical(edited) in lexical(tokenizer.decode(draft.tolist(), skip_special_tokens=False)):
            continue
        assert np.array_equal(draft[i:i + 8], revision[start:start + 8])
        assert np.array_equal(draft[j - 8:j], revision[end - 8:end])
        assert 1 <= marks[start:end].sum() <= 6
        return (i, j), (start, end)
    return None


def extend(start, end, n, size, left):
    # Use the same number of content tokens in the two passages. Never
    # remove any part of the verified anchors or omit the central edit.
    a = min(max(0, start-left, end-size), n-size)
    assert 0 <= a <= start < end <= a+size <= n
    return int(a)

def select_pairs(examples, tokenizer):
    """Yield (triple index, draft start, revision start, width, optional shared offsets).

    Examples are (family, draft IDs, revision IDs, revision marks) in training
    order. Supply one-dimensional int32 token arrays without EOS. Offsets are
    zero-based. A shared control has width 128, independent of the pair width.
    """
    pick = np.random.default_rng(SEED)
    jitter = np.random.default_rng(SEED + 1)
    seen = set()
    for index, (family, draft, revision, marks) in enumerate(examples):
        h, r = (np.asarray(x, dtype=np.int32) for x in (draft, revision))
        m = np.asarray(marks, dtype=np.uint8)
        if h.ndim != 1 or r.ndim != 1 or r.shape != m.shape or np.any(m > 1):
            raise ValueError("Expected token vectors and one bit per revision token")
        c = np.r_[0, np.cumsum(m, dtype=np.int64)]
        count = c[128:] - c[:-128]
        candidates = np.flatnonzero((count >= 1) & (count <= 6))
        found = sparse_pair(h, r, m, candidates, tokenizer, pick)
        if found is None or family in seen:
            continue
        (ha, hb), (ra, rb) = found
        low = max(hb - ha, rb - ra)
        high = min(len(h), len(r), 224)
        for size in jitter.permutation(np.arange(low, high + 1)):
            size = int(size)
            left = int(jitter.integers(size - low + 1))
            a = extend(ha, hb, len(h), size, left)
            b = extend(ra, rb, len(r), size, left)
            if c[b + size] - c[b] > 6 or np.array_equal(h[a:a + size], r[b:b + size]):
                continue
            seen.add(family)
            yield index, a, b, size, shared_window(h, r, m, 128)
            break
