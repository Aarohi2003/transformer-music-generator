import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from IPython.display import Audio, display

torch.manual_seed(42)
print("✅ Imports done. Let's make some music!")


training_data = [
    (["C", "D", "E"], "G"),
    (["D", "E", "G"], "A"),
    (["E", "G", "A"], "C"),
    (["G", "A", "C"], "D"),
    (["A", "C", "D"], "E"),
    (["C", "E", "G"], "A"),
    (["D", "G", "A"], "C"),
    (["E", "A", "C"], "D"),
]

all_notes = ["C", "D", "E", "G", "A"]
NOTE_FREQ  = {"C": 261.63, "D": 293.66, "E": 329.63, "G": 392.00, "A": 440.00}

print("Training examples:", len(training_data))
print("Notes in vocabulary:", all_notes)
for ctx, tgt in training_data:
    print(f"  {' → '.join(ctx)}  →  🎯 {tgt}")


vocab = {note: idx for idx, note in enumerate(all_notes)}

inv_vocab = {idx: note for note, idx in vocab.items()}

print("Note → ID:", vocab)
print("ID → Note:", inv_vocab)
# Expected: Note → ID: {'C': 0, 'D': 1, 'E': 2, 'G': 3, 'A': 4}


def tokenize(notes):
    """Turn a list of note names into a 1-D tensor of token IDs."""
    token_ids = [vocab[note] for note in notes]
    return torch.tensor(token_ids)

# Quick test — should print: tensor([0, 1, 2])
print("tokenize(['C','D','E']) =", tokenize(["C", "D", "E"]))


vocab_size = len(vocab)    # 5
d_model    = 8
d_ff       = d_model * 4   # 32

embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

W_q = nn.Linear(d_model, d_model, bias=False)
W_k = nn.Linear(d_model, d_model, bias=False)
W_v = nn.Linear(d_model, d_model, bias=False)

# FFN layers (provided)
linear_1 = nn.Linear(d_model, d_ff)
linear_2 = nn.Linear(d_ff, d_model)

output_layer = nn.Linear(d_model, vocab_size, bias=False)

print("✅ All layers created!")
print(f"   Embedding : ({vocab_size}, {d_model})")
print(f"   W_q/W_k/W_v : ({d_model}, {d_model}) each")
print(f"   FFN      : {d_model} → {d_ff} → {d_model}")
print(f"   Output   : {d_model} → {vocab_size}")


def transformer_forward(input_ids):
    # 1. Embed
    X = embedding_layer(input_ids)          # (seq_len, d_model)

    # 2. Q / K / V projections
    Q = W_q(X)                              # (seq_len, d_model)
    K = W_k(X)
    V = W_v(X)

    # 3. Dot product: Q @ K^T
    K_transposed = K.transpose(0, 1)        # (d_model, seq_len)
    raw_scores   = torch.matmul(Q, K_transposed)   # (seq_len, seq_len)

    # 4. Scale
    scaled_scores = raw_scores / math.sqrt(d_model)

    # 5. Softmax over last dimension → attention weights
    attention_weights = F.softmax(scaled_scores, dim=-1)   # rows sum to 1

    # 6. Weighted sum of values
    attention_output = torch.matmul(attention_weights, V)  # (seq_len, d_model)

    # 7. FFN: Linear → ReLU → Linear
    hidden    = linear_1(attention_output)  # (seq_len, d_ff)
    activated = F.relu(hidden)              # zeros out negatives
    ffn_output = linear_2(activated)        # (seq_len, d_model)

    # 8. Output head on the LAST token only
    last_token_repr = ffn_output[-1]        # (d_model,)
    logits = output_layer(last_token_repr)  # (vocab_size,) = (5,)
    return logits

# Sanity check
test_logits = transformer_forward(tokenize(["C", "D", "E"]))
print("Output logits (5 scores):", test_logits)
print("Shape:", test_logits.shape, "← should be torch.Size([5])")


all_params = (
    list(embedding_layer.parameters())
    + list(W_q.parameters()) + list(W_k.parameters()) + list(W_v.parameters())
    + list(linear_1.parameters()) + list(linear_2.parameters())
    + list(output_layer.parameters())
)

loss_fn = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(all_params, lr=0.05)

print("✅ Loss function:", loss_fn)
print("✅ Optimiser:    ", optimizer)


num_epochs = 300

for epoch in range(num_epochs):
    total_loss = 0.0

    for context, target_note in training_data:
        input_ids = tokenize(context)
        target_id = torch.tensor(vocab[target_note])

        logits = transformer_forward(input_ids)
        loss   = loss_fn(logits.unsqueeze(0), target_id.unsqueeze(0))

        optimizer.zero_grad()   # 6a — clear stale gradients
        loss.backward()         # 6b — compute gradients
        optimizer.step()        # 6c — update weights

        total_loss += loss.item()

    if (epoch + 1) % 50 == 0:
        avg = total_loss / len(training_data)
        bar = '█' * int(20 * (1 - min(avg / 2.0, 1.0))) + '░' * int(20 * min(avg / 2.0, 1.0))
        print(f"Epoch {epoch+1:>3} | avg loss = {avg:.4f}  [{bar}]")

print("\n🎵 Training complete!")

def predict_next_note(context_notes):
    input_ids = tokenize(context_notes)
    with torch.no_grad():
        logits = transformer_forward(input_ids)
    predicted_id = torch.argmax(logits).item()
    return inv_vocab[predicted_id]

print("Predictions after training:\n")
correct = 0
for context, expected in training_data:
    got  = predict_next_note(context)
    mark = "✅" if got == expected else "❌"
    if got == expected:
        correct += 1
    print(f"  {mark}  {' → '.join(context)}  →  {got:<3}  (expected: {expected})")

print(f"\nScore: {correct}/{len(training_data)} correct")
if correct == len(training_data):
    print("🎉 Perfect score! Your transformer learned the pentatonic scale!")

def generate_melody(seed_notes, num_new_notes=8):
    melody  = list(seed_notes)
    context = list(seed_notes)
    for _ in range(num_new_notes):
        next_note = predict_next_note(context)
        melody.append(next_note)
        context = context[1:] + [next_note]   # slide window
    return melody

seed   = ["C", "D", "E"]
melody = generate_melody(seed, num_new_notes=12)

print("Generated melody:")
print("  " + " → ".join(melody))
print(f"\n({len(seed)} seed notes + {len(melody)-len(seed)} generated notes)")

def note_to_sine(note_name, duration=0.35, sample_rate=44100, amplitude=0.4):
    freq = NOTE_FREQ[note_name]
    t    = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    wave = amplitude * np.sin(2 * np.pi * freq * t)
    fade_samples = int(0.01 * sample_rate)
    wave[:fade_samples]  *= np.linspace(0, 1, fade_samples)
    wave[-fade_samples:] *= np.linspace(1, 0, fade_samples)
    return wave

def play_melody(note_list, duration=0.35, sample_rate=44100):
    full_wave = np.concatenate([note_to_sine(n, duration, sample_rate) for n in note_list])
    display(Audio(full_wave, rate=sample_rate, autoplay=False))

print("🎵 Playing melody:", " → ".join(melody))
play_melody(melody)


print("Seed 1: E → G → A")
m1 = generate_melody(["E", "G", "A"], num_new_notes=10)
print(" → ".join(m1))
play_melody(m1)

print()

print("Seed 2: G → A → C")
m2 = generate_melody(["G", "A", "C"], num_new_notes=10)
print(" → ".join(m2))
play_melody(m2)


import matplotlib.pyplot as plt

def get_attention_weights(context_notes):
    input_ids = tokenize(context_notes)
    with torch.no_grad():
        X = embedding_layer(input_ids)
        Q, K, V = W_q(X), W_k(X), W_v(X)
        raw     = torch.matmul(Q, K.transpose(0, 1)) / math.sqrt(d_model)
        weights = F.softmax(raw, dim=-1)
    return weights.numpy()

def plot_attention(context_notes):
    weights = get_attention_weights(context_notes)
    fig, ax = plt.subplots(figsize=(4, 3))
    im = ax.imshow(weights, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(context_notes)))
    ax.set_yticks(range(len(context_notes)))
    ax.set_xticklabels([f"Key: {n}" for n in context_notes])
    ax.set_yticklabels([f"Query: {n}" for n in context_notes])
    ax.set_title(f"Attention weights\n{' → '.join(context_notes)}")
    plt.colorbar(im, ax=ax, fraction=0.046)
    for i in range(len(context_notes)):
        for j in range(len(context_notes)):
            ax.text(j, i, f"{weights[i,j]:.2f}",
                    ha="center", va="center", fontsize=9,
                    color="black" if weights[i,j] < 0.6 else "white")
    plt.tight_layout()
    plt.show()

print("Attention map for C → D → E  (predicts G)")
plot_attention(["C", "D", "E"])

print("Attention map for E → G → A  (predicts C)")
plot_attention(["E", "G", "A"])


# Key insight: adding a note means re-creating ALL layers from scratch
# because vocab_size changes from 5 to 6.

all_notes_b = ["C", "D", "E", "G", "A", "B"]
NOTE_FREQ_b  = {**NOTE_FREQ, "B": 493.88}

vocab_b    = {note: idx for idx, note in enumerate(all_notes_b)}
inv_vocab_b = {idx: note for note, idx in vocab_b.items()}

training_data_b = training_data + [
    (["G", "A", "B"], "C"),   # B leads back to the octave
    (["A", "B", "C"], "D"),
    (["E", "G", "B"], "C"),
]

def tokenize_b(notes):
    return torch.tensor([vocab_b[n] for n in notes])

# Re-create every layer with the new vocab size
vs_b = len(vocab_b)   # 6
emb_b  = nn.Embedding(vs_b, d_model)
wq_b, wk_b, wv_b = (nn.Linear(d_model, d_model, bias=False) for _ in range(3))
l1_b   = nn.Linear(d_model, d_ff)
l2_b   = nn.Linear(d_ff, d_model)
out_b  = nn.Linear(d_model, vs_b, bias=False)

params_b = (list(emb_b.parameters()) + list(wq_b.parameters())
            + list(wk_b.parameters()) + list(wv_b.parameters())
            + list(l1_b.parameters()) + list(l2_b.parameters())
            + list(out_b.parameters()))
opt_b  = torch.optim.Adam(params_b, lr=0.05)
loss_b = nn.CrossEntropyLoss()

def fwd_b(ids):
    X = emb_b(ids)
    Q, K, V = wq_b(X), wk_b(X), wv_b(X)
    scores  = torch.matmul(Q, K.transpose(0,1)) / math.sqrt(d_model)
    attn    = F.softmax(scores, dim=-1)
    out_attn = torch.matmul(attn, V)
    ffn = l2_b(F.relu(l1_b(out_attn)))
    return out_b(ffn[-1])

for epoch in range(400):
    for ctx, tgt in training_data_b:
        ids  = tokenize_b(ctx)
        tid  = torch.tensor(vocab_b[tgt])
        loss = loss_b(fwd_b(ids).unsqueeze(0), tid.unsqueeze(0))
        opt_b.zero_grad(); loss.backward(); opt_b.step()

print("Results with B added:")
for ctx, expected in training_data_b:
    ids  = tokenize_b(ctx)
    with torch.no_grad():
        got = inv_vocab_b[torch.argmax(fwd_b(ids)).item()]
    mark = "✅" if got == expected else "❌"
    print(f"  {mark}  {' → '.join(ctx)}  →  {got}  (expected: {expected})")

# A  C  D  E  G  (same 5 notes, different root = different feel)

minor_notes = ["A", "C", "D", "E", "G"]
minor_vocab = {n: i for i, n in enumerate(minor_notes)}
minor_inv   = {i: n for n, i in minor_vocab.items()}

minor_data = [
    (["A", "C", "D"], "E"),
    (["C", "D", "E"], "G"),
    (["D", "E", "G"], "A"),
    (["E", "G", "A"], "C"),
    (["G", "A", "C"], "D"),
    (["A", "D", "E"], "G"),
    (["C", "E", "G"], "A"),
    (["D", "G", "A"], "C"),
]

def tokenize_minor(notes):
    return torch.tensor([minor_vocab[n] for n in notes])

# New layers for the minor model
emb_m  = nn.Embedding(5, d_model)
wq_m, wk_m, wv_m = (nn.Linear(d_model, d_model, bias=False) for _ in range(3))
l1_m, l2_m = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)
out_m  = nn.Linear(d_model, 5, bias=False)

params_m = (list(emb_m.parameters()) + list(wq_m.parameters())
            + list(wk_m.parameters()) + list(wv_m.parameters())
            + list(l1_m.parameters()) + list(l2_m.parameters())
            + list(out_m.parameters()))
opt_m  = torch.optim.Adam(params_m, lr=0.05)

def fwd_m(ids):
    X = emb_m(ids)
    Q, K, V = wq_m(X), wk_m(X), wv_m(X)
    sc  = torch.matmul(Q, K.transpose(0,1)) / math.sqrt(d_model)
    aw  = F.softmax(sc, dim=-1)
    ffn = l2_m(F.relu(l1_m(torch.matmul(aw, V))))
    return out_m(ffn[-1])

for epoch in range(300):
    for ctx, tgt in minor_data:
        ids = tokenize_minor(ctx)
        tid = torch.tensor(minor_vocab[tgt])
        loss = nn.CrossEntropyLoss()(fwd_m(ids).unsqueeze(0), tid.unsqueeze(0))
        opt_m.zero_grad(); loss.backward(); opt_m.step()

# Generate and play a minor melody
def predict_minor(ctx):
    with torch.no_grad():
        return minor_inv[torch.argmax(fwd_m(tokenize_minor(ctx))).item()]

def gen_minor(seed, n=12):
    mel, ctx = list(seed), list(seed)
    for _ in range(n):
        nxt = predict_minor(ctx)
        mel.append(nxt); ctx = ctx[1:] + [nxt]
    return mel

major_mel = generate_melody(["C", "D", "E"], num_new_notes=12)
minor_mel = gen_minor(["A", "C", "D"], n=12)

print("Major pentatonic:", " → ".join(major_mel))
play_melody(major_mel)

print("\nMinor pentatonic:", " → ".join(minor_mel))
play_melody(minor_mel)

print("\n🎵 Same notes, different root — notice the darker feeling of the minor melody!")


def make_drum_track(num_notes, note_duration=0.35, sample_rate=44100):
    """
    Simple 4/4 drum loop synced to the melody.
    Beat pattern (per note slot): kick on 1&3, snare on 2&4.
    """
    samples_per_note = int(sample_rate * note_duration)
    total_samples    = num_notes * samples_per_note
    drum_track       = np.zeros(total_samples)

    def kick(start):
        """Short low sine burst decaying quickly — mimics a bass drum."""
        dur = int(0.08 * sample_rate)
        t   = np.linspace(0, 0.08, dur)
        env = np.exp(-t * 30)                      # fast decay
        return 0.5 * np.sin(2 * np.pi * 80 * t) * env

    def snare(start):
        """White noise burst with a short envelope — mimics a snare."""
        dur = int(0.06 * sample_rate)
        t   = np.linspace(0, 0.06, dur)
        env = np.exp(-t * 40)
        return 0.3 * np.random.randn(dur) * env

    for i in range(num_notes):
        start = i * samples_per_note
        beat  = i % 4
        if beat in (0, 2):                         # beats 1 and 3 → kick
            sig = kick(start)
        else:                                       # beats 2 and 4 → snare
            sig = snare(start)
        end = min(start + len(sig), total_samples)
        drum_track[start:end] += sig[:end - start]

    return drum_track

# Build the melody and the matching drum track
seed       = ["C", "D", "E"]
mel        = generate_melody(seed, num_new_notes=12)
sr         = 44100
note_dur   = 0.35

mel_wave   = np.concatenate([note_to_sine(n, note_dur, sr) for n in mel])
drum_wave  = make_drum_track(len(mel), note_dur, sr)

# Mix — ensure same length
length     = min(len(mel_wave), len(drum_wave))
mixed      = mel_wave[:length] + drum_wave[:length]

# Normalise to avoid clipping
mixed     /= np.max(np.abs(mixed)) + 1e-8

print("🥁 Melody + drums:", " → ".join(mel))
display(Audio(mixed, rate=sr, autoplay=False))

