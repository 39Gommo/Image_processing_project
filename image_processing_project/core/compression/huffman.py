"""Huffman coding for a grayscale image's byte stream."""
import heapq
import numpy as np


class _Node:
    def __init__(self, freq, symbol=None, left=None, right=None):
        self.freq = freq
        self.symbol = symbol
        self.left = left
        self.right = right

    def __lt__(self, other):
        return self.freq < other.freq


def _build_tree(freqs):
    heap = [_Node(f, sym) for sym, f in freqs.items() if f > 0]
    heapq.heapify(heap)
    if len(heap) == 1:  # edge case: only one distinct symbol
        only = heap[0]
        return _Node(only.freq, left=only)
    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, _Node(a.freq + b.freq, left=a, right=b))
    return heap[0]


def _build_codes(node, prefix="", codebook=None):
    if codebook is None:
        codebook = {}
    if node.symbol is not None:
        codebook[node.symbol] = prefix or "0"
        return codebook
    if node.left:
        _build_codes(node.left, prefix + "0", codebook)
    if node.right:
        _build_codes(node.right, prefix + "1", codebook)
    return codebook


def huffman_encode(gray_array):
    flat = gray_array.flatten()
    freqs = {i: 0 for i in range(256)}
    for v in flat:
        freqs[int(v)] += 1

    tree = _build_tree(freqs)
    codes = _build_codes(tree)

    bitstring = "".join(codes[int(v)] for v in flat)
    compressed_bits = len(bitstring)

    info = {
        "distinct_symbols": sum(1 for f in freqs.values() if f > 0),
        "avg_code_length": round(compressed_bits / len(flat), 3),
    }
    payload = {"bitstring": bitstring, "codes": codes}
    return payload, compressed_bits, info


def huffman_decode(payload, shape):
    reverse = {v: k for k, v in payload["codes"].items()}
    bitstring = payload["bitstring"]
    pixels = []
    buf = ""
    for bit in bitstring:
        buf += bit
        if buf in reverse:
            pixels.append(reverse[buf])
            buf = ""
    return np.array(pixels, dtype=np.uint8).reshape(shape)
