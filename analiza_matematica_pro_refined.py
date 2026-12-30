# -------------------------------------------------
# This project aims to launch an international initiative in which mathematics 
# becomes the primary engine of musical creation, with artificial intelligence 
# serving only as an implementation tool. The goal is to establish a new global 
# chart of melodies generated exclusively through mathematical models, without 
# traditional human composition, transforming the process into an open challenge 
# for mathematicians who are passionate about both science and music.
#
# This idea — the first of its kind worldwide — proposes a competition where 
# musical hits are no longer composed through artistic intuition, but through 
# equations, Fourier series, dynamical systems, harmonic fields, stochastic 
# processes, and physical models, all orchestrated into a fully synthetic piece 
# of music. In this way, mathematics becomes a new language of sound creation, 
# capable of competing directly with classic hits produced by human musical talent.
#
# Production companies interested in supporting and promoting this unique 
# initiative internationally — the creation of melodies generated solely through 
# mathematical models and artificial intelligence as a new direction in the 
# music industry — are invited to contact me at: coveidragos@yahoo.com, 
# for collaboration and recognition of the authorship rights of this concept.
# -------------------------------------------------
import numpy as np
import scipy.signal as signal
from scipy.io.wavfile import write, read as wavread
import sys

from eta_riccati import nearest, riccati_gamma_line

# -------------------------------------------------
# CONFIG GLOBAL
# -------------------------------------------------
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

FS = 44100
BPM = 76.8
BEAT_DUR = 60.0 / BPM
MEASURE_DUR = 4 * BEAT_DUR

NUM_MEASURES = 96
NUM_BEATS = 4 * NUM_MEASURES
DURATION = NUM_MEASURES * MEASURE_DUR
NUM_SAMPLES = int(FS * DURATION)
t_global = np.linspace(0, DURATION, NUM_SAMPLES, endpoint=False)

# -------------------------------------------------
# ARMONIE
# -------------------------------------------------
CHORDS = {
    'C':  [130.81, 164.81, 196.00, 261.63],
    'G':  [123.47, 146.83, 196.00, 246.94],
    'Am': [110.00, 130.81, 164.81, 220.00],
    'F':  [87.31, 110.00, 130.81, 174.61],
    'Bb': [116.54, 146.83, 174.61, 233.08],
    'D':  [146.83, 184.99, 220.00, 293.66],
    'Em': [82.41, 123.47, 164.81, 246.94]
}

CHORD_ROOTS = {
    'C': 65.41,
    'G': 49.00,
    'Am': 55.00,
    'F': 43.65,
    'Bb': 58.27,
    'D': 73.42,
    'Em': 41.20
}

CHORD_SEMITONES = {
    'C':  [0, 4, 7, 12, 16, 19, 24],
    'G':  [-1, 2, 7, 11, 14, 19, 23],
    'Am': [0, 4, 9, 12, 16, 21, 24],
    'F':  [0, 5, 9, 12, 17, 21, 24],
    'Bb': [2, 5, 10, 14, 17, 22],
    'D':  [2, 6, 9, 14, 18, 21],
    'Em': [4, 7, 11, 16, 19, 23]
}

# -------------------------------------------------
# UTILS
# -------------------------------------------------
def normalize(sig, target=0.99):
    m = np.max(np.abs(sig) + 1e-12)
    if m == 0:
        return sig
    return sig * (target / m)

def song_dynamics_envelope(t_arr, total_dur=DURATION):
    x = t_arr / total_dur
    env = (0.25 + 1.6 * x - 0.8 * x**2 + 1.3 * x**3) * (1.0 - x**7)
    return np.clip(env, 0.0, 1.0)

def adsr_envelope(t, A=0.01, D=0.12, S=0.7, R=0.25, total_dur=None):
    if total_dur is None:
        total_dur = t[-1] + (t[1] - t[0])
    env = np.zeros_like(t)
    for i, ti in enumerate(t):
        if ti < A:
            env[i] = ti / A
        elif ti < A + D:
            env[i] = 1.0 - (1.0 - S) * (ti - A) / D
        elif ti < total_dur - R:
            env[i] = S
        elif ti < total_dur:
            env[i] = S * (1.0 - (ti - (total_dur - R)) / R)
        else:
            env[i] = 0.0
    return np.clip(env, 0.0, 1.0)

def get_chord_field_gradient(y, chord_name):
    semitones = CHORD_SEMITONES[chord_name]
    sigma = 0.85
    val = 0.0
    grad = 0.0
    for p in semitones:
        diff = y - p
        gauss = np.exp(-diff**2 / (2.0 * sigma**2))
        val += gauss
        grad += -(diff / (sigma**2)) * gauss
    return val, grad

# -------------------------------------------------
# MELODIE
# -------------------------------------------------
def generate_melody_sequence(chord_sequence):
    num_steps = NUM_BEATS * 2  # 8th notes
    pitches = np.zeros(num_steps)
    y = 12.0
    last_dir = 0.0
    contour, fluct = riccati_gamma_line(num_steps, a=1.0)

    for s in range(num_steps):
        measure = s // 8
        chord_name = chord_sequence[measure]

        # Target: eta_a rises, phi_a falls, plus f_a(X_t) - eta_a(t), mean zero (Thm. 3.1)
        target = 12.0 + 8.0 * contour[s] + 2.5 * fluct[s]

        _, grad = get_chord_field_gradient(y, chord_name)

        y_new = y + 0.60 * (target - y) + 0.35 * last_dir + 0.42 * grad
        y_new = np.clip(y_new, 0.0, 22.0)

        last_dir = np.sign(y_new - y)
        y = y_new
        pitches[s] = y

    return pitches

# -------------------------------------------------
# SINTETIZOARE
# -------------------------------------------------
class PianoSynth:
    def __init__(self, fs=FS):
        self.fs = fs

    def synth_chord(self, freqs, dur):
        n = int(dur * self.fs)
        t = np.linspace(0, dur, n, endpoint=False)
        sig = np.zeros_like(t)
        env = adsr_envelope(t, A=0.008, D=0.18, S=0.45, R=0.20, total_dur=dur)
        for f in freqs:
            for h in range(1, 9):
                amp = 1.0 / (h**1.6)
                sig += amp * np.sin(2 * np.pi * h * f * t)
        sig *= env
        return normalize(sig, 1.0)

class OrganSynth:
    def __init__(self, fs=FS):
        self.fs = fs
        self.harmonics = [(1, 1.0), (3, 0.32), (5, 0.12)]

    def synth_pad(self, chord_sequence):
        organ = np.zeros(NUM_SAMPLES)
        f_tracks = np.zeros((4, NUM_SAMPLES))
        for m in range(NUM_MEASURES):
            start = int(m * MEASURE_DUR * self.fs)
            end = int((m + 1) * MEASURE_DUR * self.fs)
            freqs = CHORDS[chord_sequence[m]]
            for i in range(4):
                f_tracks[i, start:end] = freqs[i]

        phases = 2.0 * np.pi * np.cumsum(f_tracks, axis=1) / self.fs
        for i in range(4):
            voice = np.zeros(NUM_SAMPLES)
            for h, w in self.harmonics:
                voice += w * np.sin(h * phases[i])
            organ += voice

        M = 28
        b_lp = np.ones(M) / M
        organ = signal.lfilter(b_lp, [1.0], organ)
        organ = normalize(organ, 1.0)

        t_gate = t_global
        gate = 0.5 * (1.0 + np.tanh((t_gate - 24 * MEASURE_DUR) / 3.0))
        organ *= gate
        return organ

class BassSynth:
    def __init__(self, fs=FS):
        self.fs = fs

    def synth_bass(self, chord_sequence):
        bass = np.zeros(NUM_SAMPLES)
        zi = np.zeros(2)
        samples_per_beat = int(BEAT_DUR * self.fs)

        for b in range(NUM_BEATS):
            m = b // 4
            chord_name = chord_sequence[m]
            f0 = CHORD_ROOTS[chord_name]

            start_idx = b * samples_per_beat
            end_idx = (b + 1) * samples_per_beat if b < NUM_BEATS - 1 else NUM_SAMPLES
            beat_len = end_idx - start_idx

            F_beat = np.zeros(beat_len)
            F_beat[0] = 1.0

            gamma = 3.0
            r = np.exp(-gamma / self.fs)
            theta = 2.0 * np.pi * f0 / self.fs

            c1 = 2.0 * r * np.cos(theta)
            c2 = -r**2
            c0 = (1.0 - r**2) * np.sin(theta)

            y_beat, zi = signal.lfilter([c0], [1.0, -c1, -c2], F_beat, zi=zi)
            bass[start_idx:end_idx] = y_beat

        b_lp = np.ones(14) / 14
        bass = signal.lfilter(b_lp, [1.0], bass)
        return normalize(bass, 1.0)

class DrumSynth:
    def __init__(self, fs=FS):
        self.fs = fs

    def kick(self, dur=0.32):
        t = np.linspace(0, dur, int(self.fs * dur), endpoint=False)
        f = 155 * np.exp(-40 * t) + 42
        phase = 2.0 * np.pi * np.cumsum(f) / self.fs
        sig = np.sin(phase) * np.exp(-10 * t)
        env = adsr_envelope(t, A=0.004, D=0.06, S=0.0, R=0.10, total_dur=dur)
        sig *= env
        return normalize(sig, 1.0)

    def snare(self, dur=0.32):
        n = int(self.fs * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        shell = np.sin(2.0 * np.pi * 190 * t) * np.exp(-16 * t)

        noise = np.random.normal(0, 1.0, n)
        r = np.exp(-1300.0 / self.fs)
        theta = 2.0 * np.pi * 1000.0 / self.fs
        c1 = 2.0 * r * np.cos(theta)
        c2 = -r**2
        c0 = (1.0 - r**2)
        filtered = signal.lfilter([c0], [1.0, -c1, -c2], noise)
        filtered *= np.exp(-15 * t)

        sig = 0.40 * shell + 0.70 * filtered
        env = adsr_envelope(t, A=0.003, D=0.07, S=0.0, R=0.11, total_dur=dur)
        sig *= env
        return normalize(sig, 1.0)

    def hihat(self, dur=0.085):
        n = int(self.fs * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        noise = np.random.normal(0, 1.0, n)
        hp = np.diff(noise, prepend=0)
        sig = hp * np.exp(-75 * t)
        env = adsr_envelope(t, A=0.001, D=0.018, S=0.0, R=0.035, total_dur=dur)
        sig *= env
        return normalize(sig, 1.0)

    def build_drum_track(self):
        track = np.zeros(NUM_SAMPLES)
        kick = self.kick()
        snare = self.snare()
        hat = self.hihat()

        samples_per_beat = int(BEAT_DUR * self.fs)
        start_measure = 24

        for b in range(start_measure * 4, NUM_BEATS):
            beat_start = int(b * BEAT_DUR * self.fs)

            self._add_hit(track, hat * 0.13, beat_start)
            self._add_hit(track, hat * 0.10, beat_start + samples_per_beat // 2)

            if b % 4 in (0, 2):
                self._add_hit(track, kick * 0.78, beat_start)
            if b % 4 in (1, 3):
                self._add_hit(track, snare * 0.68, beat_start)

        return normalize(track, 1.0)

    @staticmethod
    def _add_hit(track, hit, start_idx):
        end_idx = start_idx + len(hit)
        if end_idx <= len(track):
            track[start_idx:end_idx] += hit

class LeadSynth:
    def __init__(self, fs=FS):
        self.fs = fs

    def synth_lead(self, chord_sequence, pitches):
        lead = np.zeros(NUM_SAMPLES)
        step_dur = BEAT_DUR / 2.0
        step_samples = int(step_dur * self.fs)
        t_note = np.linspace(0, step_dur, step_samples, endpoint=False)

        for s in range(len(pitches)):
            measure = s // 8
            is_solo = (56 <= measure < 72)
            is_vocal = (24 <= measure < 56) or (72 <= measure < 96)
            if not (is_solo or is_vocal):
                continue

            pitch = pitches[s]
            if is_solo:
                if s > 0:
                    pitch = 0.65 * pitch + 0.35 * pitches[s - 1]
            else:
                pitch = np.round(pitch)

            # Snap to the nearest tone of the active chord
            pitch = nearest(pitch, CHORD_SEMITONES[chord_sequence[measure]])

            f0 = 261.63 * (2.0 ** (pitch / 12.0))
            note = np.zeros(step_samples)

            if is_solo:
                I = 1.8
                fm_rate = 6.0
                mod = np.sin(2.0 * np.pi * fm_rate * t_note)
                carrier_phase = 2.0 * np.pi * f0 * t_note + I * mod
                base = np.sin(carrier_phase)

                note += 1.0 * base
                note += 0.45 * np.sin(2 * carrier_phase)
                note += 0.20 * np.sin(3 * carrier_phase)

                env = adsr_envelope(t_note, A=0.018, D=0.20, S=0.75, R=0.24, total_dur=step_dur)
                note *= env
            else:
                harmonics = [(1, 1.0), (2, 0.22), (3, 0.07)]
                phase = 2.0 * np.pi * f0 * t_note
                for h, w in harmonics:
                    note += w * np.sin(h * phase)
                env = adsr_envelope(t_note, A=0.025, D=0.14, S=0.82, R=0.20, total_dur=step_dur)
                note *= env

            start_idx = int(s * step_dur * self.fs)
            end_idx = start_idx + step_samples
            if end_idx <= NUM_SAMPLES:
                lead[start_idx:end_idx] += note

        return normalize(lead, 1.0)

# -------------------------------------------------
# FX & MASTERING
# -------------------------------------------------
class FXChain:
    def __init__(self, fs=FS, ir_path="ir_plate.wav"):
        self.fs = fs
        self.ir_path = ir_path
        self.ir = None
        self._load_ir()

    def _load_ir(self):
        try:
            ir_fs, ir = wavread(self.ir_path)
            ir = ir.astype(np.float64)
            if ir.ndim > 1:
                ir = np.mean(ir, axis=1)
            if ir_fs != self.fs:
                factor = self.fs / ir_fs
                n_new = int(len(ir) * factor)
                ir = signal.resample(ir, n_new)
            self.ir = normalize(ir, 1.0)
        except Exception:
            self.ir = None

    def apply_reverb(self, x, wet=0.22):
        if self.ir is None:
            delay_sec = 0.38
            fb = 0.28
            delay_samples = int(delay_sec * self.fs)
            b = [1.0]
            a = np.zeros(delay_samples + 1)
            a[0] = 1.0
            a[delay_samples] = -fb
            y = signal.lfilter(b, a, x)
            return (1 - wet) * x + wet * y

        y = signal.fftconvolve(x, self.ir, mode='full')[:len(x)]
        return (1 - wet) * x + wet * y

class MasteringChain:
    def __init__(self, fs=FS):
        self.fs = fs

    def simple_eq(self, x):
        b_low, a_low = signal.butter(2, 200 / (self.fs / 2), btype='low')
        low = signal.lfilter(b_low, a_low, x)

        b_high, a_high = signal.butter(2, 6000 / (self.fs / 2), btype='high')
        high = signal.lfilter(b_high, a_high, x)

        mid = x - low - high
        y = 0.9 * low + 0.85 * mid + 1.12 * high
        return y

    def rms_compress(self, x, window_sec=0.18, strength=2.5):
        W = int(window_sec * self.fs)
        if W < 1:
            return x
        b = np.ones(W) / W
        rms = np.sqrt(signal.lfilter(b, [1.0], x**2) + 1e-12)
        y = x / (1.0 + strength * rms)
        return y

    def limiter(self, x, ceiling=0.98):
        x = normalize(x, ceiling)
        return x

    def process(self, x):
        y = self.simple_eq(x)
        y = self.rms_compress(y, window_sec=0.18, strength=2.4)
        y = self.limiter(y, ceiling=0.96)
        return y

# -------------------------------------------------
# ARANJAMENT & BUILD
# -------------------------------------------------
def build_chord_sequence():
    # 96 măsuri total

    intro_prog      = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'C']          # 8
    verse1_prog     = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'C'] * 2      # 16
    chorus1_prog    = ['Am', 'G', 'F', 'C', 'C', 'G', 'F', 'C'] * 2      # 16

    bridge_prog     = ['Em', 'C', 'G', 'D'] * 2                          # 8
    pre_solo_prog   = ['D', 'G', 'Em', 'C'] * 2                          # 8

    solo_prog       = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'C'] * 2      # 16
    chorus2_prog    = ['Am', 'G', 'F', 'C', 'C', 'G', 'F', 'C'] * 2      # 16
    outro_prog      = ['C', 'Bb', 'F', 'C'] * 2                          # 8

    seq = []
    seq.extend(intro_prog)       # 8
    seq.extend(verse1_prog)      # 16  -> 24
    seq.extend(chorus1_prog)     # 16  -> 40
    seq.extend(bridge_prog)      # 8   -> 48
    seq.extend(pre_solo_prog)    # 8   -> 56
    seq.extend(solo_prog)        # 16  -> 72
    seq.extend(chorus2_prog)     # 16  -> 88
    seq.extend(outro_prog)       # 8   -> 96

    assert len(seq) == 96
    return seq

def build_track():
    chord_sequence = build_chord_sequence()

    print("Pian...")
    piano_synth = PianoSynth()
    piano = np.zeros(NUM_SAMPLES)
    hit_dur = MEASURE_DUR / 2.0
    hit_samples = int(hit_dur * FS)
    for m in range(NUM_MEASURES):
        chord_name = chord_sequence[m]
        freqs = CHORDS[chord_name]
        for h in range(2):
            start_idx = int((m * MEASURE_DUR + h * hit_dur) * FS)
            chord_sig = piano_synth.synth_chord(freqs, hit_dur)
            end_idx = start_idx + hit_samples
            if end_idx <= NUM_SAMPLES:
                piano[start_idx:end_idx] += chord_sig
    piano = normalize(piano, 1.0)

    print("Orga...")
    organ_synth = OrganSynth()
    organ = organ_synth.synth_pad(chord_sequence)

    print("Bas...")
    bass_synth = BassSynth()
    bass = bass_synth.synth_bass(chord_sequence)

    print("Tobe...")
    drum_synth = DrumSynth()
    drums = drum_synth.build_drum_track()

    print("Melodie + Solo...")
    melody_pitches = generate_melody_sequence(chord_sequence)
    lead_synth = LeadSynth()
    lead = lead_synth.synth_lead(chord_sequence, melody_pitches)

    print("Mixare brută...")
    dyn_env = song_dynamics_envelope(t_global, DURATION)
    mix = (
        0.36 * piano +
        0.24 * organ +
        0.42 * bass +
        0.50 * drums +
        0.58 * lead
    )
    mix *= dyn_env
    mix = normalize(mix, 0.95)

    print("FX (Reverb convolutional / fallback delay)...")
    fx = FXChain(ir_path="ir_plate.wav")  # sau lasă fără fișier pentru fallback delay
    mix_fx = fx.apply_reverb(mix, wet=0.24)

    print("Mastering...")
    master = MasteringChain()
    final = master.process(mix_fx)
    final = normalize(final, 0.95)

    return final

# -------------------------------------------------
# MAIN
# -------------------------------------------------
if __name__ == "__main__":
    np.random.seed(2026)   # drum noise: reproducible output
    print("Generare piesă matematică 'top' (5 minute, versiune rafinată)...")
    track = build_track()
    print("Scriere fisier audio WAV...")
    sig_int16 = np.int16(track * 32767)
    write("math_top_hit_pro_refined_v1.wav", FS, sig_int16)
    print("Fisierul 'math_top_hit_pro_refined_v1.wav' a fost generat cu succes.")
