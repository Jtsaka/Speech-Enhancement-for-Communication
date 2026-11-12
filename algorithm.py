from numba import njit
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000 # 16 kHz wideband speech
FRAME_SIZE = 256 # 16 ms buffer latency (256 / 16000 = 16ms)
CHANNELS = 1 # Mono, 1D array
DTYPE = 'float32'
FILTER_TAPS = 1024 # 64 ms acoustic tail (Filter / frequency)

def compute_hpf_alpha(cutoff_hz, sample_rate=16000):
    return 1.0 / (1.0 + (2.0 * np.pi * cutoff_hz / sample_rate))

@njit
def high_pass_filter(prev_x, prev_y, signal, HPF_ALPHA = 0.995): 
    '''Blocks low frequencies (below 80kHz)'''
    output = np.empty_like(signal) #empty, but same data size as signal
    for n in range(len(signal)):
        current_x = signal[n]
        current_y = current_x - prev_x + HPF_ALPHA * prev_y
        output[n] = current_y
        prev_x = current_x
        prev_y = current_y
    
    return output, prev_x, prev_y

@njit
def normalized_lms():
    pass

