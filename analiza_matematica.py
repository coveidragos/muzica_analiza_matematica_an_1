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
from scipy.io.wavfile import write
import sys

from eta_riccati import nearest, riccati_gamma_line

# Reconfigure stdout to handle Unicode characters on Windows console
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# -----------------------------
# CONSTANTS & TIME GRID
# -----------------------------
FS = 44100                 # Sampling rate (CD quality)
DURATION = 300.0           # Exactly 5 minutes (300 seconds)
NUM_SAMPLES = int(FS * DURATION)
t = np.linspace(0, DURATION, NUM_SAMPLES, endpoint=False)

# Rhythmic Grid
BPM = 76.8                 # Beats Per Minute
BEAT_DUR = 60.0 / BPM      # 0.78125 seconds per beat
MEASURE_DUR = 4 * BEAT_DUR # 3.125 seconds per measure (4/4 time)
NUM_MEASURES = 96          # 96 measures * 3.125s = 300.0s
NUM_BEATS = 384            # 96 measures * 4 beats/measure = 384 beats

# -----------------------------
# MUSICAL HARMONY SYSTEM
# -----------------------------
# Chords mapped to voice frequencies in C Major (Beatles progression)
CHORDS = {
    'C':  [130.81, 164.81, 196.00, 261.63], # C3, E3, G3, C4
    'G':  [123.47, 146.83, 196.00, 246.94], # B2, D3, G3, B3 (voicing inversion)
    'Am': [110.00, 130.81, 164.81, 220.00], # A2, C3, E3, A3
    'F':  [87.31, 110.00, 130.81, 174.61],  # F2, A2, C3, F3
    'Bb': [116.54, 146.83, 174.61, 233.08]  # Bb2, D3, F3, Bb3 (for outro)
}

# Bass root notes frequencies
CHORD_ROOTS = {
    'C': 65.41,   # C2
    'G': 49.00,   # G1
    'Am': 55.00,  # A1
    'F': 43.65,   # F1
    'Bb': 58.27   # Bb1
}

# Chromatic semitone offsets for vocal/guitar melody generator
CHORD_SEMITONES = {
    'C':  [0, 4, 7, 12, 16, 19, 24],       # C, E, G chord tones
    'G':  [-1, 2, 7, 11, 14, 19, 23],      # B, D, G chord tones
    'Am': [0, 4, 9, 12, 16, 21, 24],       # A, C, E chord tones
    'F':  [0, 5, 9, 12, 17, 21, 24],       # F, A, C chord tones
    'Bb': [2, 5, 10, 14, 17, 22]           # Bb, D, F chord tones
}

# -----------------------------
# ENVELOPE GENERATORS (POWER SERIES)
# -----------------------------
def song_dynamics_envelope(t_arr, total_dur=300.0):
    """
    6th-degree polynomial power series representing the overall song intensity.
    Starts low, peaks during the solo/chorus, and fades out at the end.
    """
    x = t_arr / total_dur
    # P(x) = (0.25 + 1.8*x - 0.9*x^2 + 1.4*x^3) * (1 - x^8)
    env = (0.25 + 1.8 * x - 0.9 * x**2 + 1.4 * x**3) * (1.0 - x**8)
    return np.clip(env, 0.0, 1.0)

def note_decay_envelope(t_note, decay_rate=3.0, terms=5):
    """
    Taylor power series approximation of an exponential decay:
    e^(-decay_rate * t) = sum_{n=0}^{terms-1} (-1)^n * (decay_rate * t)^n / n!
    """
    val = np.zeros_like(t_note)
    dt = decay_rate * t_note
    fact = 1.0
    for n in range(terms):
        term = ((-1.0)**n) * (dt**n) / fact
        val += term
        fact *= (n + 1.0)
    val = np.clip(val, 0.0, 1.0)
    # Force smooth continuous termination to exactly 0 at the end boundary
    val *= np.maximum(0, 1.0 - t_note / (t_note[-1] + 1e-9))
    return val

# -----------------------------
# DRUM SYNTHESIS (PHYSICAL ODE MODELS)
# -----------------------------
def generate_kick_hit(dur=0.4):
    """
    Kick drum modeled as a swept-frequency oscillator.
    f(t) = 150*e^(-50*t) + 40. Phase is the continuous integral of f(t).
    """
    t_kick = np.linspace(0, dur, int(FS * dur), endpoint=False)
    phi = 2.0 * np.pi * (-3.0 * (np.exp(-50.0 * t_kick) - 1.0) + 40.0 * t_kick)
    kick = np.sin(phi) * np.exp(-15.0 * t_kick)
    return kick

def generate_snare_hit(dur=0.4):
    """
    Snare drum modeled as a damped shell resonator (180 Hz) and white noise.
    The noise is bandpass filtered using a 2nd-order resonator ODE.
    """
    num_s = int(FS * dur)
    t_snare = np.linspace(0, dur, num_s, endpoint=False)
    shell = np.sin(2.0 * np.pi * 180.0 * t_snare) * np.exp(-25.0 * t_snare)
    
    # White noise snare component
    noise = np.random.normal(0, 1.0, num_s)
    
    # ODE filter coefficients for bandpass around 1000 Hz
    r = np.exp(-1000.0 / FS)
    theta = 2.0 * np.pi * 1000.0 / FS
    c1 = 2.0 * r * np.cos(theta)
    c2 = -r**2
    c0 = (1.0 - r**2)
    
    filtered_noise = signal.lfilter([c0], [1.0, -c1, -c2], noise)
    filtered_noise *= np.exp(-12.0 * t_snare)
    
    snare = 0.4 * shell + 0.6 * filtered_noise
    snare /= np.max(np.abs(snare) + 1e-9)
    return snare

def generate_hihat_hit(dur=0.08):
    """
    Hihat modeled as high-pass filtered white noise.
    High-pass is implemented as a discrete first-order differential (limit).
    """
    num_s = int(FS * dur)
    t_hat = np.linspace(0, dur, num_s, endpoint=False)
    noise = np.random.normal(0, 1.0, num_s)
    
    # First difference (differential operator)
    hp_noise = np.diff(noise, prepend=0)
    hat = hp_noise * np.exp(-65.0 * t_hat)
    hat /= np.max(np.abs(hat) + 1e-9)
    return hat

def generate_drum_track():
    """
    Generates a full drum arrangement.
    Drums enter at Chorus 1 (measure 24) and play a steady rock beat until the end.
    """
    drums = np.zeros(NUM_SAMPLES)
    kick = generate_kick_hit()
    snare = generate_snare_hit()
    hihat = generate_hihat_hit()
    
    samples_per_beat = int(BEAT_DUR * FS)
    start_measure = 24
    
    for b in range(start_measure * 4, NUM_BEATS):
        beat_start = int(b * BEAT_DUR * FS)
        
        # Continuous Hi-hat pattern on eighth notes
        add_hit(drums, hihat * 0.12, beat_start)
        add_hit(drums, hihat * 0.08, beat_start + samples_per_beat // 2)
        
        # Kick on beats 1 and 3 of the measure (0 and 2)
        if b % 4 == 0 or b % 4 == 2:
            add_hit(drums, kick * 0.75, beat_start)
        # Snare on beats 2 and 4 of the measure (1 and 3)
        if b % 4 == 1 or b % 4 == 3:
            add_hit(drums, snare * 0.55, beat_start)
            
    return drums

def add_hit(track, hit, start_idx):
    end_idx = start_idx + len(hit)
    if end_idx <= len(track):
        track[start_idx:end_idx] += hit

# -----------------------------
# BASS SYNTHESIS (STATE-RETAINING ODE RESOCATOR)
# -----------------------------
def generate_bass(chord_sequence):
    """
    Generates a continuous bass line by solving a driven damped harmonic oscillator ODE:
    y'' + 2gamma y' + w0^2 y = F(t)
    Solved beat-by-beat via an IIR resonator filter, passing the state 'zi' 
    from note to note to guarantee physical velocity/displacement continuity.
    """
    bass_signal = np.zeros(NUM_SAMPLES)
    zi = np.zeros(2) # Initial state of the ODE solver
    
    samples_per_beat = int(BEAT_DUR * FS)
    
    for b in range(NUM_BEATS):
        m = b // 4
        chord_name = chord_sequence[m]
        f0 = CHORD_ROOTS[chord_name]
        
        start_idx = b * samples_per_beat
        end_idx = (b + 1) * samples_per_beat if b < NUM_BEATS - 1 else NUM_SAMPLES
        beat_len = end_idx - start_idx
        
        # Pluck impulse (Kronecker delta driving force)
        F_beat = np.zeros(beat_len)
        F_beat[0] = 1.0
        
        # ODE Parameter mapping
        gamma = 3.5 # Damping factor
        r = np.exp(-gamma / FS)
        theta = 2.0 * np.pi * f0 / FS
        
        # Discrete filter coefficients equivalent to damped ODE
        c1 = 2.0 * r * np.cos(theta)
        c2 = -r**2
        c0 = (1.0 - r**2) * np.sin(theta)
        
        # Solve the ODE step and save filter state
        y_beat, zf = signal.lfilter([c0], [1.0, -c1, -c2], F_beat, zi=zi)
        bass_signal[start_idx:end_idx] = y_beat
        zi = zf # Store boundary condition for next beat
        
    return bass_signal

# -----------------------------
# PIANO & ORGAN HARMONIES (FOURIER SYNTHESIS)
# -----------------------------
def synthesize_piano_chord(freqs, t_note):
    """
    Piano synthesis using 8 harmonics in a Fourier series.
    The higher harmonics decay faster, matching real string physics.
    Uses power series for note decay envelope.
    """
    chord_signal = np.zeros_like(t_note)
    decay_base = note_decay_envelope(t_note, decay_rate=1.4, terms=5)
    for f in freqs:
        for n in range(1, 9):
            harmonic_amp = 1.0 / (n**1.5)
            # Power series envelope raised to n-th power (faster decay for higher harmonics)
            decay_n = decay_base**n
            chord_signal += harmonic_amp * np.sin(2 * np.pi * n * f * t_note) * decay_n
            
    chord_signal /= np.max(np.abs(chord_signal) + 1e-9)
    return chord_signal

# -----------------------------
# MELODY GENERATION (GRADIENT ASCENT ON HARMONIC FIELDS)
# -----------------------------
def get_chord_field_gradient(y, chord_name):
    """
    Calculates the value and partial derivative of the harmonic landscape f(y) 
    for a given pitch (semitones) and active chord.
    Pitches closer to chord tones experience an attractive gradient.
    """
    semitones = CHORD_SEMITONES[chord_name]
    sigma = 0.85
    val = 0.0
    grad = 0.0
    for p in semitones:
        diff = y - p
        gauss = np.exp(-diff**2 / (2.0 * sigma**2))
        val += gauss
        # Gradient derivative df/dy
        grad += - (diff / (sigma**2)) * gauss
    return val, grad

def generate_melody_sequence(chord_sequence):
    """
    Melody pitch walk generator.
    The pitch is driven by the Riccati-Gamma line of the article
    (eta_a rising, phi_a falling, plus Gamma-process fluctuations),
    but is pulled towards the nearest chord tone via a gradient ascent step.
    """
    num_steps = NUM_BEATS * 2 # 8th notes (768 steps)
    pitches = np.zeros(num_steps)
    
    # Start at octave C5 (12 semitones above reference)
    y = 12.0
    contour, fluct = riccati_gamma_line(num_steps, a=1.0)
    
    for s in range(num_steps):
        measure = s // 8
        chord_name = chord_sequence[measure]
        
        # Dynamic drive representing melodic tension
        # Target: eta_a rises, phi_a falls, plus f_a(X_t) - eta_a(t), mean zero (Thm. 3.1)
        target = 12.0 + 8.0 * contour[s] + 2.5 * fluct[s]
        
        # Compute gradient attraction to current chord tones
        _, grad = get_chord_field_gradient(y, chord_name)
        
        # Gradient ascent step: y = y + step_target + step_gradient
        y = y + 0.60 * (target - y) + 0.48 * grad
        y = np.clip(y, 0.0, 22.0) # Restrict pitch to singing range
        
        pitches[s] = y
        
    return pitches

def synthesize_lead_track(chord_sequence, pitches):
    """
    Synthesizes the vocal melody and guitar solo tracks.
    Vocal lead uses rounded pitch steps and a warm gate.
    Guitar solo (Bridge) uses smooth pitch slides (portamento) and complex harmonics.
    """
    lead = np.zeros(NUM_SAMPLES)
    step_dur = BEAT_DUR / 2.0
    step_samples = int(step_dur * FS)
    
    t_note = np.linspace(0, step_dur, step_samples, endpoint=False)
    
    for s in range(len(pitches)):
        measure = s // 8
        is_solo = (72 <= measure < 88)
        is_vocal = (24 <= measure < 72) or (88 <= measure < 96)
        
        if not (is_solo or is_vocal):
            continue
            
        pitch = pitches[s]
        
        # Apply smooth portamento/slide if it is the guitar solo
        if is_solo:
            if s > 0:
                pitch = 0.65 * pitch + 0.35 * pitches[s-1]
        else:
            # Vocal is discrete: round to nearest semitone
            pitch = np.round(pitch)
            
        # Snap to the nearest tone of the active chord
        pitch = nearest(pitch, CHORD_SEMITONES[chord_sequence[measure]])

        f0 = 261.63 * (2.0 ** (pitch / 12.0))
        
        note_sig = np.zeros(step_samples)
        
        if is_solo:
            # Guitar timbre: rich harmonics Fourier series
            harmonics = [(1, 1.0), (2, 0.55), (3, 0.35), (4, 0.25), (5, 0.15)]
            # Vibrato (FM) modulated by LFO
            vibrato = 1.0 + 0.02 * np.sin(2.0 * np.pi * 6.5 * t_note)
            freq_arr = f0 * vibrato
            phase = 2.0 * np.pi * np.cumsum(freq_arr) / FS
            for h, weight in harmonics:
                note_sig += weight * np.sin(h * phase)
            env = note_decay_envelope(t_note, decay_rate=2.2, terms=5)
        else:
            # Vocal timbre: soft Fourier series
            harmonics = [(1, 1.0), (2, 0.25), (3, 0.08)]
            phase = 2.0 * np.pi * f0 * t_note
            for h, weight in harmonics:
                note_sig += weight * np.sin(h * phase)
            
            # Vocal envelope with continuous smooth limits at start/end
            env = np.ones(step_samples)
            fade_s = int(0.04 * FS)
            fade_in = np.linspace(0, 1, fade_s)
            fade_out = np.linspace(1, 0, fade_s)
            env[:fade_s] = fade_in
            env[-fade_s:] = fade_out
            
        note_sig *= env
        
        start_idx = int(s * step_dur * FS)
        end_idx = start_idx + step_samples
        if end_idx <= NUM_SAMPLES:
            lead[start_idx:end_idx] = note_sig
            
    lead /= np.max(np.abs(lead) + 1e-9)
    return lead

# -----------------------------
# EFFECTS FILTERS (CONVOLUTION & INTEGRAL COMPRESSION)
# -----------------------------
def apply_delay_lfilter(signal_in, delay_sec=0.375, feedback=0.25):
    """
    Feedback delay line implemented as a digital filter (IIR).
    y[n] = x[n] + feedback * y[n - D]
    Extremely fast vectorized operation.
    """
    delay_samples = int(delay_sec * FS)
    b = [1.0]
    a = np.zeros(delay_samples + 1)
    a[0] = 1.0
    a[delay_samples] = -feedback
    return signal.lfilter(b, a, signal_in)

# -----------------------------
# MAIN ASSEMBLY
# -----------------------------
def build_track():
    # 1. Arrange chord sequence
    intro_prog = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'C']
    verse_prog = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'C'] * 2
    chorus_prog = ['Am', 'G', 'F', 'C', 'C', 'G', 'F', 'C'] * 2
    solo_prog = ['C', 'G', 'Am', 'F', 'C', 'G', 'F', 'C'] * 2
    outro_prog = ['C', 'Bb', 'F', 'C'] * 2
    
    chord_sequence = []
    chord_sequence.extend(intro_prog)   # 8 measures
    chord_sequence.extend(verse_prog)   # 16 measures
    chord_sequence.extend(chorus_prog)  # 16 measures
    chord_sequence.extend(verse_prog)   # 16 measures
    chord_sequence.extend(chorus_prog)  # 16 measures
    chord_sequence.extend(solo_prog)    # 16 measures
    chord_sequence.extend(outro_prog)   # 8 measures
    
    # 2. Synthesize Piano
    print("Sintetizare Pian (Fourier Series)...")
    piano = np.zeros(NUM_SAMPLES)
    hit_dur = MEASURE_DUR / 2.0
    hit_samples = int(hit_dur * FS)
    t_hit = np.linspace(0, hit_dur, hit_samples, endpoint=False)
    for m in range(NUM_MEASURES):
        chord_name = chord_sequence[m]
        freqs = CHORDS[chord_name]
        for h in range(2):
            start_idx = int((m * MEASURE_DUR + h * hit_dur) * FS)
            piano_chord = synthesize_piano_chord(freqs, t_hit)
            end_idx = start_idx + hit_samples
            if end_idx <= NUM_SAMPLES:
                piano[start_idx:end_idx] = piano_chord
                
    # 3. Synthesize Organ Pad
    print("Sintetizare Orga (Continuous Phase Fourier Series)...")
    f_tracks = np.zeros((4, NUM_SAMPLES))
    for m in range(NUM_MEASURES):
        start_idx = int(m * MEASURE_DUR * FS)
        end_idx = int((m + 1) * MEASURE_DUR * FS)
        chord_freqs = CHORDS[chord_sequence[m]]
        for i in range(4):
            f_tracks[i, start_idx:end_idx] = chord_freqs[i]
            
    phases = np.zeros((4, NUM_SAMPLES))
    for i in range(4):
        phases[i] = 2.0 * np.pi * np.cumsum(f_tracks[i]) / FS
        
    organ_raw = np.zeros(NUM_SAMPLES)
    organ_harmonics = [(1, 1.0), (3, 0.35), (5, 0.15)]
    for i in range(4):
        voice_signal = np.zeros(NUM_SAMPLES)
        for h, weight in organ_harmonics:
            voice_signal += weight * np.sin(h * phases[i])
        organ_raw += voice_signal
        
    # Low-pass filter (running average integral) to warm up the organ
    M = 22
    b_lp = np.ones(M) / M
    organ = signal.lfilter(b_lp, [1.0], organ_raw)
    organ /= np.max(np.abs(organ) + 1e-9)
    
    # Continuous organ gate: active from Chorus 1 (measure 24) to end
    t_gate = np.linspace(0, DURATION, NUM_SAMPLES)
    organ_gate = 0.5 * (1.0 + np.tanh((t_gate - 24 * MEASURE_DUR) / 2.0))
    organ *= organ_gate
    
    # 4. Synthesize Bass (Damped Resonator ODE)
    print("Sintetizare Bas (Physical ODE Model)...")
    bass = generate_bass(chord_sequence)
    # Smooth bass sound with low pass running average
    b_bass_lp = np.ones(8) / 8
    bass = signal.lfilter(b_bass_lp, [1.0], bass)
    bass /= np.max(np.abs(bass) + 1e-9)
    
    # 5. Synthesize Drums
    print("Sintetizare Tobe (Kick & Snare ODE Filters)...")
    drums = generate_drum_track()
    
    # 6. Generate Melody (Gradient Walk)
    print("Generare Melodie si Solo (Gradient Walk on Multivariable Field)...")
    melody_pitches = generate_melody_sequence(chord_sequence)
    lead = synthesize_lead_track(chord_sequence, melody_pitches)
    
    # 7. Mix all components
    print("Mixare si aplicare envelope (Power Series)...")
    dyn_env = song_dynamics_envelope(t, DURATION)
    
    mixed = (
        0.42 * piano +
        0.18 * organ +
        0.45 * bass +
        0.50 * drums +
        0.48 * lead
    )
    
    mixed *= dyn_env
    
    # 8. Apply Reverb/Delay effect (Feedback Integration Filter)
    print("Aplicare delay si reverbratie...")
    mixed_delayed = apply_delay_lfilter(mixed, delay_sec=0.390, feedback=0.28)
    mixed = 0.82 * mixed + 0.18 * mixed_delayed
    
    # 9. RMS Dynamic Compression (Auto-Gain via Moving Average Integral)
    print("Compresie dinamica RMS...")
    W = int(0.18 * FS) # 180 ms integration window
    b_rms = np.ones(W) / W
    rms = np.sqrt(signal.lfilter(b_rms, [1.0], mixed**2))
    compressed = mixed / (1.0 + 2.8 * rms)
    
    # Normalization & Master gain
    compressed /= np.max(np.abs(compressed) + 1e-9)
    compressed *= 0.85
    
    return compressed

if __name__ == "__main__":
    np.random.seed(2026)   # drum noise: reproducible output
    print("Incepere generare melodie matematica (5 minute)...")
    track = build_track()
    
    # Save as 16-bit WAV file
    print("Scriere fisier audio WAV...")
    sig_int16 = np.int16(track * 32767)
    write("math_top_hit.wav", FS, sig_int16)
    print("Fisierul 'math_top_hit.wav' a fost generat cu succes.")
