from .rle import rle_encode, rle_decode
from .huffman import huffman_encode, huffman_decode
from .golomb_rice import golomb_rice_encode, golomb_rice_decode
from .arithmetic import arithmetic_encode, arithmetic_decode
from .lzw import lzw_encode, lzw_decode
from .symbol_based import symbol_based_encode, symbol_based_decode
from .bitplane import bitplane_encode, bitplane_decode
from .block_transform import dct_encode, dct_decode
from .predictive import predictive_encode, predictive_decode
from .wavelet import wavelet_encode, wavelet_decode

REGISTRY = {
    "Run-Length Coding (RLE)": (rle_encode, rle_decode),
    "Huffman Coding": (huffman_encode, huffman_decode),
    "Golomb-Rice Coding": (golomb_rice_encode, golomb_rice_decode),
    "Arithmetic Coding": (arithmetic_encode, arithmetic_decode),
    "LZW Coding": (lzw_encode, lzw_decode),
    "Symbol-based Coding": (symbol_based_encode, symbol_based_decode),
    "Bit-plane Coding": (bitplane_encode, bitplane_decode),
    "Block Transform Coding (DCT)": (dct_encode, dct_decode),
    "Predictive Coding (DPCM)": (predictive_encode, predictive_decode),
    "Wavelet Coding (Haar)": (wavelet_encode, wavelet_decode),
}
