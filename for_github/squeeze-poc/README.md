# pysqueeze

A lossless compressor for Python scripts. It turns `script.py` into a smaller
`script.py.psq`, and back again, exactly.

This is a proof of concept. **Keep a zip or other backup of anything important.**

You need Python 3.9 or newer and the file `pysqueeze.py`. There is nothing to
install. No training is needed.

## Everyday use

Replace `SCRIPTS` with the path to your folder. Put quotes around any path that
contains spaces.

| I want to | Command |
|---|---|
| Compress one script | `python pysqueeze.py c script.py` |
| Get it back | `python pysqueeze.py d script.py.psq -o restored.py` |
| Compress a folder | `python pysqueeze.py c SCRIPTS -o COMPRESSED` |
| Get the folder back | `python pysqueeze.py d COMPRESSED -o RESTORED` |
| Compare sizes only | `python pysqueeze.py test script.py` |

Folders include their subfolders. Your original scripts are left alone.

### Weekly routine

    python pysqueeze.py c SCRIPTS -o COMPRESSED -f

`-f` replaces last week's `.psq` files. Then make a dated zip as the real backup
(PowerShell):

    Compress-Archive SCRIPTS "scripts_$(Get-Date -Format yyyy-MM-dd).zip"

## Swapping files in place

This **deletes the originals**. Make a zip first.

    python pysqueeze.py c SCRIPTS --replace      # every .py becomes a .psq
    python pysqueeze.py d SCRIPTS --replace      # every .psq becomes a .py

- It asks you to type `yes` before it changes anything.
- It deletes a file only after checking that the new one matches.
- It skips scripts too small to shrink, and never packs `pysqueeze.py` itself.
- Packed scripts cannot be run, edited or imported until you swap them back.

Best for old projects, not for scripts you use every week.

## Options

| Option | What it does |
|---|---|
| `-o NAME` | Where to put the result: a file, or a folder if you gave a folder |
| `-f` | Replace output files that already exist |
| `--replace` | Swap files in place (see above) |

Without `-f`, existing files are skipped. Be careful with `d -f`: it replaces the
`.py`, so newer edits are lost.

## Which files are included

Only `.py` and `.pyw`. Inside a folder, these subfolders are skipped: `venv`,
`.venv`, `env`, `.git`, `__pycache__`, `node_modules`, `site-packages`, `build`
and `dist`.

## Training (optional)

Training lets the compressor read some of your code first, so it guesses better.
Files get smaller, but each run takes much longer (about 10 seconds in testing).

    python pysqueeze.py train SCRIPTS

- **You never have to train, or retrain.** Everything works without it.
- After training, `c` uses the trained model by itself. `--replace` never does.
- Retrain only if you have written a lot of new code and want smaller files.
- **Keep the `models` folder.** Files made with a trained model cannot be opened
  without it. Retraining adds a model and keeps the old ones.
- The `models` folder holds readable copies of your code. Do not share it.
- To stop using training, delete only the file named `current` in `models`.

It is rarely worth it for a few scripts: it saved 96 and 208 bytes on two test
files, while the model itself took about 21,000 bytes.

## Results (bytes)

| File | Original | gzip | xz | pysqueeze | pysqueeze, trained |
|---|---|---|---|---|---|
| Rename script | 1,105 | 594 | 688 | 532 | 436 |
| `sla_report.py` | 1,988 | 911 | 996 | 819 | 611 |

## How it works

1. **Guess** the next bit, using the last few characters, the current word, the
   line above, open brackets, strings and indentation.
2. **Store** only what is needed to correct the guess.
3. **Learn** from the real bit, then move to the next one.

Unpacking makes the same guesses in the same order, so it can undo every step.

## Good to know

- Only `pysqueeze.py` can open `.psq` files. Keep a copy of it with them.
- One damaged byte can make a `.psq` file unrecoverable.
- It is not encryption. Anyone with `pysqueeze.py` can open a `.psq` file,
  unless it needs a trained model they do not have.
- Small files may not free any disk space, because Windows usually stores files
  in 4 KB blocks.

## If you get an error

| Message | What to do |
|---|---|
| `already exists` | Add `-f` to replace it, or choose another name with `-o` |
| `trained model ... is missing` | Put the `models` folder back next to `pysqueeze.py` |
| `checksum mismatch` or `damaged` | The `.psq` is corrupt. Restore from your backup |
| `no matching files found` | Check the path, and that it holds `.py` files (`.psq` for `d`) |

## The earlier version

`squeeze.py`, `benchmark.py`, `explain.py` and `tests` are the first experiment.
It handles any text file and makes `.sqz` files. The two programs cannot open
each other's files.
