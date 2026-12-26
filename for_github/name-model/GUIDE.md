# A name-inventing neural network

How to set it up again, and how every part of it works.

This project trains a tiny neural network on 192 first names, then has it write new ones like **haiden**, **laylon** and **ezekiella**. It uses only Python and NumPy, so nothing is hidden inside a library. Training takes a second or so.

- [Part 1: Set it up again](#part-1-set-it-up-again)
- [Part 2: How it works](#part-2-how-it-works)
- [Part 3: Experiments](#part-3-experiments)
- [Part 4: Cheat sheet](#part-4-cheat-sheet)
- [Part 5: Put it on GitHub](#part-5-put-it-on-github)

## Part 1: Set it up again

### What's in the folder

| File | What it's for |
|---|---|
| `name_model.py` | The whole model: data, network, training and name writing |
| `names.txt` | The training names, one per line. Swap in your own |
| `requirements.txt` | The one library it needs: NumPy |
| `README.md` | The page people see on GitHub |
| `GUIDE.md` | This guide |
| `images/` | The pictures used in the README and this guide |

### Steps

1. Check that you have Python 3 by running `python --version`. If not, install it from [python.org](https://www.python.org).
2. Open a terminal in the project folder.
3. Install NumPy, then run the model:

```bash
pip install -r requirements.txt
python name_model.py
```

On a Mac or Linux, you may need to type `python3` and `pip3` instead.

### What you should see

```
192 names, 1307 cards, 3571 parameters

Before training: xdzuwmvhtchkhjv, ftbtujsxujmuguh, ...

step     0   loss 3.296
step  1000   loss 2.057
step  2000   loss 1.711
step  3000   loss 1.429
step  4000   loss 1.255
step  5000   loss 1.139

After training:
   ethan (already in names.txt)
   laylon
   joses
   haiden
```

The seed is fixed at 42, so you should get the same names each time. A different NumPy version could change them slightly. For new names on every run, set `SEED = None`.

### Use your own words

Replace what's in `names.txt` with anything: towns, bands, Pokémon. Aim for 150 or more. Don't put spaces inside a name, or it will be read as two names.

### If something goes wrong

| Problem | Fix |
|---|---|
| `No module named 'numpy'` | Run `pip install -r requirements.txt` again. If that doesn't help, use `python -m pip install numpy` |
| `externally-managed-environment` | Make a virtual environment first: `python3 -m venv .venv`, then `source .venv/bin/activate` (Windows: `.venv\Scripts\activate`) |
| `No such file ... names.txt` | Keep `names.txt` in the same folder as `name_model.py` |
| Loss shoots up, or shows `nan` | The learning rate is too high. Go back to 0.1 |

## Part 2: How it works

The model does one small thing: it looks at three letters and guesses the next one. Do that over and over and you get a whole name.

The file has three sections: **make the flashcards, build the student, do the studying**.

### 1. The data: flashcards

Each name is cut into "these three letters, then this one". The dots mean "nothing yet" at the start, and "the name is finished" at the end. So "mia" makes four cards:

```
...  →  m
..m  →  i
.mi  →  a
mia  →  .
```

The 192 names make 1,307 cards. `X` holds the fronts and `Y` holds the answers. Letters are stored as numbers, with `.` as 0, `a` as 1 and `z` as 26, so `oli` is `[15, 12, 9]`.

### 2. The model: five grids of numbers

These 3,571 numbers are everything the model knows. They're called **parameters**. The weights and `C` start out random, the biases start at zero, and training adjusts them all.

| Grid | Shape | What it does |
|---|---|---|
| `C` | 27 × 8 | Describes each character with 8 numbers |
| `W1` | 24 × 64 | Weights from the 24 inputs to the 64 hidden neurons |
| `b1` | 64 | One bias per hidden neuron |
| `W2` | 64 × 27 | Weights from the hidden neurons to the 27 characters |
| `b2` | 27 | One bias per character |

**Weights read as "from, to":** rows are the inputs and columns are the outputs. Each column of `W1` is one hidden neuron's 24 weights.

### 3. `forward()`: make a guess

![One card's trip through the network](images/forward_pass.png)

1. **Look up the letters.** `C[x]` swaps each letter for its 8 numbers, and `reshape` joins them into one row of 24, called `emb`.
2. **Look for patterns.** Each hidden neuron multiplies all 24 by its own weights, adds them up and adds its bias. `tanh` squashes the result to between -1 and 1. That's `h`.
3. **Score every letter.** Same idea again: each of the 27 characters adds up the 64 hidden values, times its weights.
4. **Turn scores into chances.** Softmax raises *e* to each score, then divides by the total, so they add up to 100%.

For the card `oli`, the model goes from guessing blindly to this:

| Next letter | Before training | After training |
|---|---|---|
| `v` (olivia, oliver) | 4.0% | 51.5% |
| `a` | 3.9% | 15.7% |
| `n` (caroline) | 3.5% | 13.1% |

### 4. `loss_on()`: grade the guess

The loss is the average penalty over all the cards, and lower is better. Each card's penalty is `-log(chance given to the right letter)`, so being sure and right costs almost nothing, while giving the right letter a tiny chance costs a lot.

| Loss | What it means |
|---|---|
| 3.30 | Pure guessing: a 1 in 27 chance |
| 1.14 | After 5,000 steps: roughly a 1 in 3 chance |
| 0.90 | The best possible with these names and 3 letters of context |
| 0 | Impossible here, because `oli` can lead to both `v` and `n` |

### 5. `backward()`: trace the error back

This works out one thing for every parameter: **if this number goes up, does the loss go up or down?** The answers are called **gradients**. It starts at the guess and works back towards the card.

| Line | In plain words |
|---|---|
| `d_scores` | Guess minus truth. If `v` got 51.5% and was right, that's 0.515 - 1 = -0.485, so its score should go up |
| `d_scores @ W2.T` | Each hidden neuron's share of the blame: every letter's error times the weight to that letter, added up |
| `* (1 - h ** 2)` | The slope of `tanh`: how much of a push would really get through |
| `d_emb` | The blame passed back once more, to the 24 numbers in `emb` |
| `d_C` | Those same blames, added into the row for each letter |
| `emb.T @ d_hidden` and `h.T @ d_scores` | The gradients for the weights: input × blame |

**Why the slope matters.** A neuron near the middle of the curve moves easily. One near the edge barely moves however hard you push, so there's little point pushing it. With the slope removed, training stalled at a loss of about 1.85, instead of reaching 1.14.

![The slope at three points on the tanh curve](images/tanh_slope.png)

### 6. `train()`: nudge and repeat

```
pick 32 cards  →  forward  →  backward  →  nudge all 5 grids  →  repeat
```

The nudge is `p -= LEARNING_RATE * g`. A positive gradient means "going up makes it worse", so the minus sign sends the number the other way. The learning rate keeps each step small.

### 7. `invent_name()`: write a name

Start from `...`, get the 27 chances, and roll a loaded die to pick a letter. Add it, slide the window along, and go again until it picks `.` or reaches 15 letters.

No training happens here. The dice roll is why the names vary.

### What training changes

Every square is one parameter. Red is positive, blue is negative and pale is near zero. Training fills in the blank grids and strengthens the others. That's all of what the model has learned.

![Every parameter before and after training](images/parameters_before_after.png)

## Part 3: Experiments

Change one setting at the top of `name_model.py`, guess what will happen, then run it. These are real results with the settings otherwise unchanged. "Copied" is how many of 2,000 invented names were already in the list.

| Change | Loss | Copied | What happens |
|---|---|---|---|
| None | 1.14 | 22% | A good balance of sensible and new |
| `CONTEXT = 1` | 2.28 | 0% | Sees one letter, so names fall apart: vilea, gesacavamen |
| `CONTEXT = 5` | 0.94 | 44% | Remembers more, and copies more |
| `EMBED = 1` | 2.28 | 1% | One number can't describe a letter well |
| `HIDDEN = 8` | 2.05 | 1% | Too few neurons to learn the patterns |
| `STEPS = 50000` | 0.94 | 58% | Memorizes the list. This is **overfitting** |
| `LEARNING_RATE = 0.001` | 2.76 | 0% | Steps are too small, so it hardly learns |
| `LEARNING_RATE = 10` | Over 30 | 0% | Overshoots wildly. Every name comes out as "mad" |

**The lesson:** the lowest loss isn't always the best model. For inventing things, you want it to learn the patterns without memorizing the examples.

## Part 4: Cheat sheet

### Easy things to mix up

- **`X` and `x`:** capital `X` is all 1,307 cards. Small `x` is the 32 picked for this step.
- **`pick`:** it holds 32 row numbers, not cards. `X[pick]` fetches the cards.
- **The seed (42):** it isn't a range or a limit. It fixes which random numbers come out, so each run repeats. Within a run, every step still gets different cards.
- **Gradient signs:** negative means go up, positive means go down.
- **`h` and its blame:** `h` is where a neuron is on the `tanh` curve. The blame is which way it should move.
- **`@` and `*`:** `@` multiplies and adds up. `*` only multiplies matching spots.

### Shapes for a batch of 32

```
x (32, 3)  →  emb (32, 24)  →  h (32, 64)  →  scores (32, 27)  →  probs (32, 27)
```

In all of these, one row is one card. For `A @ B`, the columns of `A` must match the rows of `B`.

### Words to know

| Word | Meaning |
|---|---|
| Parameters | Every number that training adjusts: weights, biases and embeddings |
| Embedding | A list of numbers that describes something, like a letter |
| Hidden neuron | Weighs its inputs, adds them up, adds a bias, then squashes the result |
| Activation function | The squashing step, such as `tanh`. It lets the network learn combinations |
| Softmax | Turns scores into chances that add up to 100% |
| Gradient | How the loss changes if a number goes up |
| Backpropagation | Working out all the gradients, from the end back to the start |
| Gradient descent | Stepping every parameter the way that lowers the loss |
| Batch | The handful of cards used in one step |
| Inference | Using the model without training it |

## Part 5: Put it on GitHub

**The easy way:** on github.com, make a new repository, choose "uploading an existing file", and drag in everything from inside the folder.

**With git:** make a new, empty repository called `name-model` on GitHub, then run this inside the project folder. Put your own username in the web address.

```bash
git init
git add .
git commit -m "Tiny neural network that invents names"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/name-model.git
git push -u origin main
```

To get it back on another computer, run `git clone` with the same address, then follow [Part 1](#part-1-set-it-up-again).

### Where to go next

- **[Zero to Hero](https://karpathy.ai/zero-to-hero.html)** by Andrej Karpathy: free videos that build this same kind of name model, then a small GPT.
- **Rebuild it in PyTorch:** `loss.backward()` replaces the whole `backward()` function.
- **Add a test set:** keep some names out of training, and check the loss on those to spot memorizing.
