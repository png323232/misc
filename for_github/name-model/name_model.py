"""
A tiny neural network that learns to invent names, one letter at a time.

    pip install numpy
    python name_model.py

It sees 3 letters, guesses the next one, and nudges its numbers whenever the
guess is off. Everything is written by hand in NumPy, including backpropagation.
"""
from pathlib import Path

import numpy as np

# ---------- Settings to play with ----------
CONTEXT = 3           # how many previous letters the model can see
EMBED = 8             # how many numbers describe each letter
HIDDEN = 64           # how many hidden neurons
STEPS = 5000          # how many rounds of training
LEARNING_RATE = 0.1   # how big each nudge is
BATCH = 32            # how many cards it looks at per round
SEED = 42             # same seed = same results every run
NAMES_FILE = Path(__file__).with_name("names.txt")   # one name per line

# ---------- 1. The data: turn names into flashcards ----------
WORDS = NAMES_FILE.read_text(encoding="utf-8").lower().split()

letters = ["."] + sorted(set("".join(WORDS)) - {"."})   # "." marks the start and end
to_number = {ch: i for i, ch in enumerate(letters)}     # letter -> its number
V = len(letters)                                        # 27 for a to z plus "."

# "mia" becomes 4 cards:   ... -> m    ..m -> i    .mi -> a    mia -> .
X, Y = [], []
for word in WORDS:
    context = [0] * CONTEXT
    for ch in word + ".":
        X.append(context)                               # front: the letters so far
        Y.append(to_number[ch])                         # back: the letter that came next
        context = context[1:] + [to_number[ch]]         # slide the window along
X, Y = np.array(X), np.array(Y)                         # X is (cards, 3), Y is (cards,)

# ---------- 2. The model: five grids of numbers ----------
# For the weights: rows are the inputs, columns are the outputs.
rng = np.random.default_rng(SEED)
C = rng.normal(size=(V, EMBED))                         # one row describes each letter
W1 = rng.normal(size=(CONTEXT * EMBED, HIDDEN)) / np.sqrt(CONTEXT * EMBED)
b1 = np.zeros(HIDDEN)
W2 = rng.normal(size=(HIDDEN, V)) * 0.01                # tiny, so first guesses are about even
b2 = np.zeros(V)
params = [C, W1, b1, W2, b2]


def forward(x):
    """Make a guess: cards in, chance of each possible next letter out."""
    emb = C[x].reshape(len(x), -1)                      # letters -> numbers     (cards, 24)
    h = np.tanh(emb @ W1 + b1)                          # hidden neurons         (cards, 64)
    scores = h @ W2 + b2                                # a score per letter     (cards, 27)
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    probs = exp / exp.sum(axis=1, keepdims=True)        # softmax: each row adds up to 1
    return emb, h, probs


def loss_on(x, y):
    """Grade the guesses: average penalty per card. Lower is better."""
    probs = forward(x)[2]
    return -np.log(probs[np.arange(len(y)), y]).mean()


def backward(x, y, emb, h, probs):
    """Trace the error back: how does the loss change if each number goes up?"""
    d_scores = probs.copy()                             # guess ...
    d_scores[np.arange(len(y)), y] -= 1                 # ... minus truth
    d_scores /= len(y)                                  # average over the cards

    d_hidden = (d_scores @ W2.T) * (1 - h ** 2)         # blame x slope of tanh
    d_emb = (d_hidden @ W1.T).reshape(len(x), CONTEXT, EMBED)

    d_C = np.zeros_like(C)
    np.add.at(d_C, x, d_emb)                            # file each blame under its letter
    d_W1 = emb.T @ d_hidden                             # input x blame
    d_b1 = d_hidden.sum(axis=0)
    d_W2 = h.T @ d_scores                               # input x blame
    d_b2 = d_scores.sum(axis=0)
    return [d_C, d_W1, d_b1, d_W2, d_b2]                # same order as params


def train():
    """Guess, trace the error back, nudge everything. Repeat."""
    for step in range(STEPS + 1):
        if step % 1000 == 0:
            print(f"step {step:5d}   loss {loss_on(X, Y):.3f}")
        pick = rng.integers(0, len(X), BATCH)           # random row numbers
        x, y = X[pick], Y[pick]                         # those cards and their answers
        grads = backward(x, y, *forward(x))
        for p, g in zip(params, grads):
            p -= LEARNING_RATE * g                      # step the way that lowers the loss


def invent_name(max_length=15):
    """Write a name: guess a letter, add it, slide the window, repeat."""
    context, name = [0] * CONTEXT, ""
    while len(name) < max_length:
        probs = forward(np.array([context]))[2][0]
        i = rng.choice(V, p=probs)                      # a loaded dice roll
        if i == 0:                                      # it picked ".", so the name is done
            break
        name += letters[i]
        context = context[1:] + [i]
    return name


if __name__ == "__main__":
    print(f"{len(WORDS)} names, {len(X)} cards, {sum(p.size for p in params)} parameters\n")
    print("Before training:", ", ".join(invent_name() for _ in range(5)), "\n")

    train()

    print("\nAfter training:")
    for _ in range(15):
        name = invent_name()
        print("  ", name, "(already in names.txt)" if name in WORDS else "")
