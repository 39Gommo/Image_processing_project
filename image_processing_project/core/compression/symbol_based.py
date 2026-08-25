"""
Symbol-based coding: the most frequently occurring multi-pixel PATTERNS
(byte pairs) are found and replaced by single new symbol codes, similar in
spirit to the symbol dictionaries used in fax/G4 or dictionary-substitution
schemes. This is distinct from LZW in that the dictionary is built once
up-front from global pair frequencies rather than grown adaptively.
"""
import numpy as np
from collections import Counter
import math


def symbol_based_encode(gray_array, num_symbols=64):
    data = list(gray_array.flatten())

    # 1) find the most frequent adjacent pairs
    pairs = Counter(zip(data[:-1], data[1:]))
    most_common = [p for p, _ in pairs.most_common(num_symbols)]
    symbol_table = {pair: 256 + idx for idx, pair in enumerate(most_common)}

    # 2) one greedy left-to-right pass substituting known pairs
    encoded = []
    i = 0
    n = len(data)
    while i < n:
        if i < n - 1 and (data[i], data[i + 1]) in symbol_table:
            encoded.append(symbol_table[(data[i], data[i + 1])])
            i += 2
        else:
            encoded.append(data[i])
            i += 1

    alphabet_size = 256 + len(symbol_table)
    bits_per_symbol = math.ceil(math.log2(alphabet_size))
    compressed_bits = len(encoded) * bits_per_symbol

    info = {
        "dictionary_entries": len(symbol_table),
        "output_symbols": len(encoded),
        "bits_per_symbol": bits_per_symbol,
    }
    payload = {
        "encoded": encoded,
        "reverse_table": {v: k for k, v in symbol_table.items()},
    }
    return payload, compressed_bits, info


def symbol_based_decode(payload, shape):
    reverse_table = payload["reverse_table"]
    out = []
    for sym in payload["encoded"]:
        if sym in reverse_table:
            out.extend(reverse_table[sym])
        else:
            out.append(sym)
    return np.array(out, dtype=np.uint8).reshape(shape)
