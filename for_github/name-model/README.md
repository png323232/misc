# Name model

A tiny neural network that learns to invent names, one letter at a time. It's written from scratch in Python and NumPy, including the backpropagation, and trains in about a second.

```
Before training:  xdzuwmvhtchkhjv, ftbtujsxujmuguh
After training:   haiden, laylon, willison, thonabeth
```

## Run it

```
pip install -r requirements.txt
python name_model.py
```

## How it works

The model looks at three letters and guesses the next one. "mia" becomes four training examples:

```
...  →  m
..m  →  i
.mi  →  a
mia  →  .     (end of name)
```

For each batch of 32 examples, it:

1. **Guesses** a chance for each of the 27 possible next characters (`forward`)
2. **Traces the error back** to every parameter (`backward`)
3. **Nudges** all 3,571 parameters to do slightly better

To write a name, it starts from `...`, picks a letter using those chances, and repeats until it picks the end marker.

![The model's parameters before and after training](images/parameters_before_after.png)

*Every parameter in the model, before and after training. Red is positive, blue is negative.*

## Try your own words

Replace the contents of `names.txt` with one word per line, such as towns, bands or Pokémon. Aim for 150 or more.

The settings at the top of `name_model.py` are worth playing with too. Raising `CONTEXT` or `STEPS` lowers the loss, but the model starts repeating real names instead of inventing new ones.

## Learn more

[GUIDE.md](GUIDE.md) explains every part in plain language, with worked numbers, experiments and a glossary.

Inspired by Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).
