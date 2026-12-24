#!/usr/bin/env python3
"""pysqueeze - a lossless compressor for Python source code.

    python pysqueeze.py train MY_SCRIPTS_FOLDER    learn from your code (once)
    python pysqueeze.py test  script.py            compare sizes, writes nothing
    python pysqueeze.py c     script.py            -> script.py.psq
    python pysqueeze.py d     script.py.psq        -> script.py
    python pysqueeze.py c     FOLDER -o OUT        every .py, subfolders too
    python pysqueeze.py d     OUT -o RESTORED      and back again

    python pysqueeze.py c     FOLDER --replace     swap every .py for a .psq
    python pysqueeze.py d     FOLDER --replace     swap them all back

"train" is optional. Everything works without it.

Or from your own code:

    import pysqueeze
    model  = pysqueeze.load_model()                # None if you never trained
    packed = pysqueeze.compress(data, model)       # bytes in, bytes out
    data   = pysqueeze.decompress(packed)          # finds the right model itself

It predicts each bit, then stores only what the predictions got wrong. It knows
three things about Python: which brackets are open, whether it is inside a
string or comment, and how far the line is indented.

Training picks sample code and saves it in the "models" folder. The model reads
those samples before every job. KEEP that folder: files made with a trained
model cannot be opened without it. The samples are readable copies of your
code, so treat the folder as you would the scripts themselves.
"""
import argparse
import os
import sys
import sysconfig
import zlib
from pathlib import Path

MAGIC = b"PSQ1"
HAS_MODEL, WINDOWS_NEWLINES = 1, 2          # flags in the file header
MODEL_DIR = Path(__file__).resolve().parent / "models"
SKIP_DIRS = {"venv", ".venv", "env", ".git", "__pycache__", "node_modules",
             "site-packages", "build", "dist"}

ORDERS = (1, 2, 3, 4, 6)      # how many previous bytes each simple model sees
N_TABLES = len(ORDERS) + 6
MIN_MATCH = 5                 # bytes that must repeat to start a match
LEARNING_RATE = 14            # how fast the mixer adapts
COUNT_LIMIT = 30              # higher = models change their mind slower

CODE, COMMENT, STRING, TRIPLE = range(4)


# --- Lookup tables: integer logistic function and its inverse ----------------

def _squash(x):
    t = (1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546,
         2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068,
         4079, 4085, 4089, 4092, 4093, 4094)
    w = x & 127
    i = (x >> 7) + 16
    return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7


SQUASH = [_squash(x) for x in range(-2047, 2048)]
STRETCH = []
for _x in range(-2047, 2048):
    while len(STRETCH) <= SQUASH[_x + 2047]:
        STRETCH.append(_x)
while len(STRETCH) < 4096:
    STRETCH.append(2047)
RATE = [131072 // (2 * n + 3) for n in range(COUNT_LIMIT + 1)]
CONFIDENCE = [min(256, 96 + 40 * n) for n in range(COUNT_LIMIT + 1)]


class Predictor:
    """Estimates the probability that the next bit is 1.

    With a trained `base`, this starts from what the base knows. The base is
    never changed: anything touched is copied first, so one trained base can
    be shared by many files.
    """

    def __init__(self, base=None):
        self.base = base
        self.tables = [{} for _ in range(N_TABLES)]
        self.weights = {}
        self.positions = {}
        self.partial, self.bits = 1, 0
        if base:
            self.history = bytearray(base.history)
            self.match_stats = [s[:] for s in base.match_stats]
            self.brackets = base.brackets[:]
            for name in ("match_ptr", "match_len", "word", "prev_word",
                         "line_start", "prev_line", "state", "quote",
                         "escaped", "indent", "at_start"):
                setattr(self, name, getattr(base, name))
        else:
            self.history = bytearray()
            self.match_stats = [[49152, 0] for _ in range(32)]
            self.brackets = []
            self.match_ptr = self.match_len = 0
            self.word = self.prev_word = 0
            self.line_start = self.prev_line = 0
            self.state, self.quote, self.escaped = CODE, 0, False
            self.indent, self.at_start = 0, True
        self._select_contexts()

    def _select_contexts(self):
        """Look up what each model has seen in this situation before."""
        h = self.history
        last = h[-1] if h else 0
        above = self.prev_line + len(h) - self.line_start
        keys = [0]
        keys += [bytes(h[-n:]) for n in ORDERS]
        keys.append(self.word)
        keys.append((self.word, self.prev_word))
        keys.append(bytes(h[above:min(above + 2, self.line_start)]))
        keys.append((self.state, self.brackets[-1] if self.brackets else 0,
                     last))
        keys.append((self.indent if self.at_start else -1, self.state,
                     self.word, last))

        self.slots = []
        for i, key in enumerate(keys):
            slot = self.tables[i].get(key)
            if slot is None:
                known = self.base.tables[i].get(key) if self.base else None
                slot = {p: c[:] for p, c in known.items()} if known else {}
                self.tables[i][key] = slot
            self.slots.append(slot)

    def predict(self):
        partial = self.partial
        inputs, counters = [], []
        for slot in self.slots:
            c = slot.get(partial)
            if c is None:
                c = slot[partial] = [32768, 0]
                inputs.append(0)
            else:
                inputs.append((STRETCH[c[0] >> 4] * CONFIDENCE[c[1]]) >> 8)
            counters.append(c)

        # If recent text appeared before, expect the same thing to follow.
        self.expected = None
        guess = 0
        if self.match_len:
            byte = self.history[self.match_ptr] | 256
            if byte >> (8 - self.bits) == partial:
                self.expected = (byte >> (7 - self.bits)) & 1
                guess = STRETCH[self.match_stats[min(self.match_len, 31)][0] >> 4]
                if not self.expected:
                    guess = -guess
            else:
                self.match_len = 0
        inputs.append(guess)

        key = (partial, self.expected is not None)
        w = self.weights.get(key)
        if w is None:
            known = self.base.weights.get(key) if self.base else None
            w = known[:] if known else [16000] * (N_TABLES + 1)
            self.weights[key] = w
        score = sum([a * b for a, b in zip(w, inputs)]) >> 16
        self.inputs, self.counters, self.w = inputs, counters, w
        self.p = SQUASH[max(-2047, min(2047, score)) + 2047]
        return self.p

    def update(self, bit):
        """Learn from the bit that really came next."""
        err = ((bit << 12) - self.p) * LEARNING_RATE
        w = self.w
        for i, x in enumerate(self.inputs):
            if x:
                w[i] += (x * err + 32768) >> 16

        target = 65535 if bit else 0
        for c in self.counters:
            n = c[1]
            c[0] += ((target - c[0]) * RATE[n]) >> 16
            if n < COUNT_LIMIT:
                c[1] = n + 1

        if self.expected is not None:
            stat = self.match_stats[min(self.match_len, 31)]
            hit = 65535 if self.expected == bit else 0
            stat[0] += (hit - stat[0]) * 2 // (2 * stat[1] + 3)
            stat[1] = min(stat[1] + 1, 127)
            if not hit:
                self.match_len = 0

        self.partial = (self.partial << 1) | bit
        self.bits += 1
        if self.bits == 8:
            self._end_of_byte(self.partial & 255)

    def _end_of_byte(self, byte):
        self._track_python(byte)
        h = self.history
        h.append(byte)
        if self.match_len:
            self.match_ptr += 1
            self.match_len += 1
        if len(h) >= MIN_MATCH:
            key = bytes(h[-MIN_MATCH:])
            if not self.match_len:
                ptr = self.positions.get(key)
                if ptr is None and self.base:
                    ptr = self.base.positions.get(key)
                if ptr is not None:
                    n = 0
                    while n < 31 and n < ptr and h[ptr - 1 - n] == h[-1 - n]:
                        n += 1
                    self.match_ptr, self.match_len = ptr, n
            self.positions[key] = len(h)

        if (48 <= byte <= 57 or 65 <= byte <= 90 or 97 <= byte <= 122
                or byte == 95 or byte >= 128):
            self.word = (self.word * 257 + byte + 1) & 0xFFFFFFFFFFFF
        elif self.word:
            self.prev_word, self.word = self.word, 0
        if byte == 10:
            self.prev_line, self.line_start = self.line_start, len(h)
        self.partial, self.bits = 1, 0
        self._select_contexts()

    def _track_python(self, byte):
        """Follow strings, comments, brackets and indentation.

        This is a rough guide, not a full parser. Getting confused only makes
        predictions worse; it can never damage the data.
        """
        if byte == 10:
            self.at_start, self.indent, self.escaped = True, 0, False
            if self.state in (COMMENT, STRING):
                self.state = CODE
            return
        if self.at_start:
            if byte == 32:
                self.indent += 1
            else:
                self.at_start = False

        tail = self.history[-2:]
        if self.state == CODE:
            if byte == 35:                                  # '#'
                self.state = COMMENT
            elif byte in (34, 39):                          # quotes
                triple = tail == bytes([byte, byte])
                self.state = TRIPLE if triple else STRING
                self.quote = byte
            elif byte in b"([{":
                self.brackets = self.brackets[-15:] + [byte]
            elif byte in b")]}" and self.brackets:
                self.brackets.pop()
        elif self.state == STRING:
            if self.escaped:
                self.escaped = False
            elif byte == 92:                                # backslash
                self.escaped = True
            elif byte == self.quote:
                self.state = CODE
        elif self.state == TRIPLE:
            if byte == self.quote and tail == bytes([byte, byte]):
                self.state = CODE


# --- Arithmetic coder --------------------------------------------------------

def _encode(data, base):
    model = Predictor(base)
    low, high = 0, 0xFFFFFFFF
    out = bytearray()
    for byte in data:
        for i in range(7, -1, -1):
            bit = (byte >> i) & 1
            mid = low + (((high - low) * model.predict()) >> 12)
            if bit:
                high = mid
            else:
                low = mid + 1
            model.update(bit)
            while (low ^ high) < 0x1000000:           # top byte is settled
                out.append(high >> 24)
                low = (low << 8) & 0xFFFFFFFF
                high = ((high << 8) & 0xFFFFFFFF) | 255
    out.append(high >> 24)          # one byte is enough; decoder pads with zeros
    return bytes(out)


def _decode(payload, size, base):
    model = Predictor(base)
    low, high = 0, 0xFFFFFFFF
    code = int.from_bytes(payload[:4].ljust(4, b"\0"), "big")
    pos = 4
    out = bytearray()
    for _ in range(size):
        byte = 0
        for _ in range(8):
            mid = low + (((high - low) * model.predict()) >> 12)
            bit = 1 if code <= mid else 0
            if bit:
                high = mid
            else:
                low = mid + 1
            model.update(bit)
            byte = (byte << 1) | bit
            while (low ^ high) < 0x1000000:
                low = (low << 8) & 0xFFFFFFFF
                high = ((high << 8) & 0xFFFFFFFF) | 255
                if pos > len(payload) + 8:
                    raise ValueError("file is damaged or cut short")
                nxt = payload[pos] if pos < len(payload) else 0
                code = ((code << 8) & 0xFFFFFFFF) | nxt
                pos += 1
        out.append(byte)
    return bytes(out)


# --- Trained models ----------------------------------------------------------

class Model:
    """Sample code, plus a predictor that has already read it."""

    def __init__(self, samples):
        self.samples = samples
        self.id = zlib.crc32(samples).to_bytes(4, "big")
        self._base = None

    @property
    def base(self):
        if self._base is None:                        # slow, so only when needed
            p = Predictor()
            for byte in self.samples:
                for i in range(7, -1, -1):
                    p.predict()
                    p.update((byte >> i) & 1)
            self._base = p
        return self._base


_loaded = {}


def load_model(model_id=None):
    """Load a trained model by id, or the newest. None if never trained."""
    if model_id is None:
        try:
            model_id = bytes.fromhex((MODEL_DIR / "current").read_text().strip())
        except FileNotFoundError:
            return None
    if model_id not in _loaded:
        path = MODEL_DIR / f"{model_id.hex()}.model"
        try:
            samples = zlib.decompress(path.read_bytes())
        except FileNotFoundError:
            raise ValueError(f"trained model {path.name} is missing from "
                             f"{MODEL_DIR}") from None
        except zlib.error:
            raise ValueError(f"trained model {path.name} is damaged") from None
        model = Model(samples)
        if model.id != model_id:
            raise ValueError(f"trained model {path.name} is damaged")
        _loaded[model_id] = model
    return _loaded[model_id]


def _find_files(folder, endings):
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP_DIRS)
        for name in sorted(names):
            if name.endswith(endings):
                yield Path(root) / name


def train(folders, size_kb=64):
    """Build a model from your scripts. Returns (model, scripts used, bytes)."""
    found = []
    for folder in folders:
        if not Path(folder).is_dir():
            raise ValueError(f"{folder} is not a folder")
        for path in _find_files(folder, (".py", ".pyw")):
            try:
                found.append((path.stat().st_mtime, str(path), path.read_bytes()))
            except OSError as e:
                print(f"skipped {path}: {e}", file=sys.stderr)
    found.sort(reverse=True)                          # newest first

    room = size_kb * 1024
    mine, seen, used = [], set(), 0
    for _, _, data in found:
        data = data.replace(b"\r\n", b"\n")
        if room > 0 and data.strip() and data not in seen:
            seen.add(data)
            mine.append(data[:room])
            room -= len(data)
            used += 1
    my_bytes = sum(map(len, mine))

    # Fill any space left with code from Python's own library.
    library = []
    for path in sorted(Path(sysconfig.get_paths()["stdlib"]).glob("*.py")):
        if room <= 0:
            break
        if not path.name.startswith("_") and path.stat().st_size > 2000:
            piece = path.read_bytes().replace(b"\r\n", b"\n")[:4000]
            library.append(piece[:room])
            room -= len(piece)

    # Your newest code goes last, so it has the most influence.
    model = Model(b"\n".join(library + mine[::-1]))
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / f"{model.id.hex()}.model").write_bytes(
        zlib.compress(model.samples, 9))
    (MODEL_DIR / "current").write_text(model.id.hex())
    _loaded[model.id] = model
    return model, used, my_bytes


# --- File format: magic, flags, size, checksum, [model id], payload ----------

def _normalise(data):
    """Turn Windows newlines into plain ones if that can be exactly undone."""
    plain = data.replace(b"\r\n", b"\n")
    if plain != data and plain.replace(b"\n", b"\r\n") == data:
        return plain, WINDOWS_NEWLINES
    return data, 0


def _pack(data, plain, flags, model):
    head = bytearray(MAGIC)
    head.append(flags | (HAS_MODEL if model else 0))
    n = len(plain)
    while n > 127:
        head.append(n & 127 | 128)
        n >>= 7
    head.append(n)
    head += zlib.crc32(data).to_bytes(4, "big")
    if model:
        head += model.id
    body = _encode(plain, model.base if model else None) if plain else b""
    return bytes(head) + body


def compress(data, model=None):
    """Compress bytes. With a model, tries with and without; keeps the smaller."""
    plain, flags = _normalise(data)
    best = _pack(data, plain, flags, None)
    if model and plain:
        best = min(best, _pack(data, plain, flags, model), key=len)
    return best


def decompress(blob):
    """Return the original bytes, or raise ValueError."""
    if blob[:4] != MAGIC:
        raise ValueError("not a .psq file")
    try:
        flags, pos, size, shift = blob[4], 5, 0, 0
        while True:
            b = blob[pos]
            pos += 1
            size |= (b & 127) << shift
            shift += 7
            if b < 128:
                break
    except IndexError:
        raise ValueError("file is damaged or cut short") from None
    crc = blob[pos:pos + 4]
    pos += 4
    base = None
    if flags & HAS_MODEL:
        base = load_model(bytes(blob[pos:pos + 4])).base
        pos += 4
    data = _decode(blob[pos:], size, base) if size else b""
    if flags & WINDOWS_NEWLINES:
        data = data.replace(b"\n", b"\r\n")
    if zlib.crc32(data).to_bytes(4, "big") != crc:
        raise ValueError("checksum mismatch: file is damaged")
    return data


# --- Command line ------------------------------------------------------------

def _cmd_train(a):
    model, used, my_bytes = train(a.folders, a.size)
    print(f"Read {used} of your scripts ({my_bytes:,} bytes). Total training "
          f"text: {len(model.samples):,} bytes.")
    print(f"Saved as {model.id.hex()}.model in {MODEL_DIR}")
    print("Keep that folder: you need it to open files made with this model.")


def _cmd_test(a):
    import gzip
    import lzma
    model = load_model()
    if not model:
        print('No trained model yet. Run "train" first to fill in that column.')
    print(f"{'file':32}{'original':>9}{'gzip':>8}{'xz':>8}{'untrained':>11}"
          f"{'trained':>9}")
    for name in a.files:
        data = Path(name).read_bytes()
        plain, flags = _normalise(data)
        cells = [_pack(data, plain, flags, None)]
        if model:
            cells.append(_pack(data, plain, flags, model))
        for blob in cells:
            if decompress(blob) != data:
                raise ValueError(f"{name}: round trip FAILED")
        trained = f"{len(cells[1]):,}" if model else "-"
        seen = model and plain.strip() and plain in model.samples
        print(f"{Path(name).name[:31]:32}{len(data):9,}"
              f"{len(gzip.compress(data, 9)):8,}{len(lzma.compress(data)):8,}"
              f"{len(cells[0]):11,}{trained:>9}{'  *' if seen else ''}")
    print("* = was in the training text, so that score is flattering")


def _jobs(a):
    """Work out (input, output) pairs from the files and folders given."""
    compressing = a.mode == "c"

    def output_name(path):
        if compressing:
            return path.with_name(path.name + ".psq")
        if path.suffix != ".psq":
            raise ValueError(f"{path}: use -o to name the output file")
        return path.with_suffix("")

    folders = [Path(p) for p in a.paths if Path(p).is_dir()]
    if a.output and not folders:
        if len(a.paths) > 1:
            raise ValueError("-o only works with one file or one folder")
        return [(Path(a.paths[0]), Path(a.output))]
    if a.output and len(a.paths) > 1:
        raise ValueError("-o only works with one file or one folder")

    jobs = []
    for path in map(Path, a.paths):
        if path.is_dir():
            found = _find_files(path, (".py", ".pyw") if compressing else (".psq",))
            for f in found:
                out = output_name(f)
                if a.output:                  # same layout, different folder
                    out = Path(a.output) / out.relative_to(path)
                jobs.append((f, out))
        else:
            jobs.append((path, output_name(path)))
    return jobs


def _remove_original(src, out, mode):
    """Delete src, but only after re-reading both files and comparing them."""
    old, new = src.read_bytes(), out.read_bytes()
    if mode == "c":
        same = decompress(new) == old
    else:
        same = decompress(old) == new
    if not same:
        raise ValueError(f"{out} does not match, so {src} was kept")
    info = src.stat()
    os.utime(out, ns=(info.st_atime_ns, info.st_mtime_ns))     # keep the date
    src.unlink()


def _cmd_convert(a):
    jobs = _jobs(a)
    if not jobs:
        raise ValueError("no matching files found")
    if a.replace:
        if a.output:
            raise ValueError("--replace and -o cannot be used together")
        # Never pack away the one program that can unpack everything.
        jobs = [j for j in jobs if j[0].resolve() != Path(__file__).resolve()]
        if not jobs:
            raise ValueError("no matching files found")
        print(f"This will turn {len(jobs)} file(s) into "
              f"{'.psq' if a.mode == 'c' else 'normal'} files and delete the "
              f"{'originals' if a.mode == 'c' else '.psq versions'}.")
        try:
            answer = input("Type yes to continue: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "yes":
            raise ValueError("cancelled, nothing changed")
    # With --replace, skip the trained model, so that getting your code back
    # never depends on the models folder.
    model = load_model() if a.mode == "c" and not a.replace else None
    before = after = done = skipped = failed = 0
    for src, out in jobs:
        try:
            if out.exists() and not a.force:
                print(f"skipped {src}: {out} already exists (-f replaces it)")
                skipped += 1
                continue
            data = src.read_bytes()
            if a.mode == "c":
                result = compress(data, model)
                if decompress(result) != data:        # never trust, always check
                    raise ValueError("round trip failed, nothing written")
                if a.replace and len(result) >= len(data):
                    print(f"skipped {src}: too small to shrink")
                    skipped += 1
                    continue
            else:
                result = decompress(data)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(result)
            if a.replace:
                _remove_original(src, out, a.mode)
        except (OSError, ValueError) as e:
            print(f"FAILED {src}: {e}", file=sys.stderr)
            failed += 1
            continue
        print(f"{src} -> {out}: {len(data):,} -> {len(result):,} bytes")
        before, after, done = before + len(data), after + len(result), done + 1
    if len(jobs) > 1:
        print(f"\n{done} done, {skipped} skipped, {failed} failed. "
              f"{before:,} -> {after:,} bytes")
    if failed or not done:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Lossless compressor for Python code.")
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("train", help="learn from folders of your scripts")
    p.add_argument("folders", nargs="+")
    p.add_argument("--size", type=int, default=64,
                   help="KB of sample code to use (default 64); more is slower")
    p = sub.add_parser("test", help="compare sizes without writing anything")
    p.add_argument("files", nargs="+")
    for mode, text in (("c", "compress"), ("d", "decompress")):
        p = sub.add_parser(mode, help=text)
        p.add_argument("paths", nargs="+", help="files or folders")
        p.add_argument("-o", "--output",
                       help="output file, or output folder for a folder")
        p.add_argument("-f", "--force", action="store_true",
                       help="overwrite existing output")
        p.add_argument("--replace", action="store_true",
                       help="delete each input file once its output is checked")
    a = ap.parse_args()
    try:
        if a.mode == "train":
            _cmd_train(a)
        elif a.mode == "test":
            _cmd_test(a)
        else:
            _cmd_convert(a)
    except (OSError, ValueError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()