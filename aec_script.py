from numba import njit
import numpy as np

SAMPLE_RATE = 16000 #16 kHz wideband speech
FRAME_SIZE = 256 #16 ms buffer latency (256 / 16000 = 16ms)
FILTER_TAPS = 1024 #64 ms acoustic tail (Filter / frequency)

def compute_hpf_alpha(cutoff_hz, sample_rate=16000):
    return 1.0 / (1.0 + (2.0 * np.pi * cutoff_hz / sample_rate))

@njit
def high_pass_filter(prev_x, prev_y, signal, HPF_ALPHA = 0.995): 
    '''Blocks low frequencies (below 80Hz)'''
    output = np.empty_like(signal) #empty, but same data size as signal
    for n in range(len(signal)):
        current_x = signal[n]
        current_y = current_x - prev_x + HPF_ALPHA * prev_y
        output[n] = current_y
        prev_x = current_x
        prev_y = current_y
    
    return output, prev_x, prev_y

@njit
def normalized_lms(x_ref, d_mic, w, x_hist, mu=0.5, eps=1e-6):
    '''
    x_ref: reference (far-end/other speaker on call) frame, shape of M
    d_mic: microphone (so you, the user) frame, shape of M
    w: adaptive weights with shape N updated in place (weights start at 0)
    x_hist: last N-1 reference samples from the previous frame
    ''' 
    N = len(w) #filter length (the number of taps)
    M = len(d_mic) #frame size (the number of new audio samples in chunk ex. 256), controls how many times loop runs

    buf = np.concatenate((x_hist, x_ref))      #combines remaining speaker history from the previous frame with new speaker frame
    e_out = np.empty(M, dtype=d_mic.dtype) #blank array that holds the cleaned voice

    for n in range(M):
        window = buf[n:n + N] #takes N samples from buf, is in chronological order, oldest sample on the left and the newest sample on the right

        y_hat = 0.0
        energy = 0.0
        for k in range(N):
            y_hat += w[k] * window[k] #making an estimate about the echo using the weight multiplied by a sample
            energy += window[k] * window[k] #volume of sample

        e = d_mic[n] - y_hat #e = error = cleaned output, minimizing the leftover echo if possible
        g = mu * e / (energy + eps) #correction factor so that we can iterate the weight

        for k in range(N):
            w[k] += g * window[k] #iterate the weight

        e_out[n] = e #cleaned voice goes here

    return e_out, buf[M:].copy()   

@njit
def fir_error(x_ref, d_mic, w, x_hist):
    '''Same echo estimate as normalized_lms but with fixed weights (no adapting): e = d - w*x'''
    N = len(w)
    buf = np.concatenate((x_hist, x_ref))
    e_out = np.empty(len(d_mic), dtype=d_mic.dtype)
    for n in range(len(d_mic)):
        y_hat = 0.0
        for k in range(N):
            y_hat += w[k] * buf[n + k]
        e_out[n] = d_mic[n] - y_hat
    return e_out

class AcousticEchoCanceller:
    '''
    Two filters fix double-talk (both people talking at once):
    - background (self.w) always adapts, so it learns the room, but gets thrown off by your voice
    - foreground (self.w_fg) makes the output and only copies the background when the background
      is clearly better, so your voice never wrecks the output filter
    '''
    def __init__(self, sample_rate=SAMPLE_RATE, filter_taps=FILTER_TAPS, mu=0.5, eps=1e-6):
        #High-Pass Filter (separate memory for speaker x and mic d)
        self.alpha = compute_hpf_alpha(cutoff_hz=80.0, sample_rate=sample_rate)
        self.x_prev_x, self.x_prev_y = 0.0, 0.0
        self.d_prev_x, self.d_prev_y = 0.0, 0.0

        #NLMS
        self.w = np.zeros(filter_taps, dtype=np.float32)
        self.w_fg = np.zeros(filter_taps, dtype=np.float32)
        self.x_hist = np.zeros(filter_taps - 1, dtype=np.float32)
        self.mu = mu
        self.eps = eps
        self.powers = np.zeros(4)

    def process_frame(self, x_frame, d_frame):
        #High-Pass Filter both streams
        x_hpf, self.x_prev_x, self.x_prev_y = high_pass_filter(
            self.x_prev_x, self.x_prev_y, x_frame, self.alpha
        )
        d_hpf, self.d_prev_x, self.d_prev_y = high_pass_filter(
            self.d_prev_x, self.d_prev_y, d_frame, self.alpha
        )

        #Evaluate both filters before adapting
        e_fg = fir_error(x_hpf, d_hpf, self.w_fg, self.x_hist)
        e_bg = fir_error(x_hpf, d_hpf, self.w, self.x_hist)
        frame_powers = np.array([np.mean(d_hpf ** 2), np.mean(e_fg ** 2), np.mean(e_bg ** 2), np.mean(x_hpf ** 2)])
        self.powers = 0.7 * self.powers + 0.3 * frame_powers
        p_d, p_fg, p_bg, p_x = self.powers

        #Promote background weights if they beat foreground and cut mic energy by at least half
        if p_bg < 0.8 * p_fg and p_bg < 0.5 * p_d:
            self.w_fg[:] = self.w
            e_fg = e_bg

        #Adapt background filter and carry x_hist forward to the next frame
        _, self.x_hist = normalized_lms(
            x_hpf, d_hpf, self.w, self.x_hist, self.mu, self.eps
        )

        return e_fg

if __name__ == '__main__':
    #Usage: python aec.py [input.wav] [secondary.wav]
    #input.wav = your clean voice
    #secondary.wav = clean interference (the other person); it gets added as an echo, then cancelled
    #Writes mic_with_echo.wav (before) and cleaned.wav (after)
    import sys
    from math import gcd
    import soundfile as sf
    from scipy.signal import resample_poly

    voice_path, other_path = (sys.argv[1:] + ['input.wav', 'secondary.wav'][len(sys.argv) - 1:])[:2]

    def load(path):
        audio, sr = sf.read(path, dtype='float32', always_2d=True)
        audio = audio[:, 0] #stereo -> mono
        if sr != SAMPLE_RATE:
            g = gcd(sr, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // g, sr // g).astype(np.float32)
        return audio

    #Voice starts after 3 s so the filter can learn the echo while only the interference plays
    voice = load(voice_path)
    voice = np.concatenate((np.zeros(3 * SAMPLE_RATE, np.float32), voice * 0.1 / np.std(voice)))
    far = load(other_path)
    far = np.resize(far, len(voice)) #loop/trim to the same length
    far = (far * 0.1 / np.std(far)).astype(np.float32)

    #Echo: interference reaches the mic 20 ms late and half as loud
    echo = np.zeros_like(far)
    echo[320:] = 0.5 * far[:-320]
    mic = voice + echo

    aec = AcousticEchoCanceller()
    end = len(mic) - len(mic) % FRAME_SIZE
    cleaned = np.concatenate([aec.process_frame(far[i:i + FRAME_SIZE], mic[i:i + FRAME_SIZE])
                              for i in range(0, end, FRAME_SIZE)])

    target = high_pass_filter(0.0, 0.0, voice[:end], compute_hpf_alpha(80.0))[0]
    closeness = lambda x: 10 * np.log10(np.sum(target ** 2) / np.sum((x[:end] - target) ** 2))
    print(f'before (mic):  {closeness(mic):5.1f} dB')
    print(f'after (clean): {closeness(cleaned):5.1f} dB   (higher = closer to the clean voice)')

    peak = np.abs(mic).max() / 0.9
    sf.write('mic_with_echo.wav', mic / peak, SAMPLE_RATE)
    sf.write('cleaned.wav', cleaned / peak, SAMPLE_RATE)
    print('wrote mic_with_echo.wav (before) and cleaned.wav (after)')