# Getting started (Windows, new to Python)

## A note from Spencer

Yo again, this is Spencer. Sorry, I split this repo out of my main repo
because the main one is kind of cluttered. It still has all the stuff from
Tay's thesis and my original handwritten code. I then went back through,
cleaned my code up, and formalized it more using object-oriented
programming (with help from some AI), because I really like the
organization of it. This repo is just for you: it cuts everything down to
just the analysis portion you asked for.

Sorry to use AI this much, but Sydney just gave birth and my hands are kind
of messed up right now, so dictation is the best way for me to get this
done.

I know you have more experience with MATLAB than Python, so the goal was
for this to be easy to install, look at, see how it was done, and then rip
off for your own analysis. Sorry if any of the steps below are dumb. I
figured that if you're starting from never having used Python, this could
help. I don't think you're dumb; I just had Claude write the steps out, so
sorry if it comes across as demeaning. Skip to whatever you need.

**What to expect:** you modify a config file (`config.py`) and run one
script. It saves the output of the analysis you asked for in a new folder
named with the date and time. It's not too crazy to use once you get used
to the workflow. It is a workflow, though, so it's something to learn.

If you do want to install it, the whole install is one command (Part 2
below explains where to type it):

```
py -m pip install -r requirements.txt
```

I think that's everything, but I could be wrong. Just message me, though
I'll probably be slow to respond for a while between the baby, Sydney, and
my hands.

---

This guide takes you from nothing installed to looking at the results. You
only do Parts 1 and 2 once. After that, running it again is Part 3, one
command.

---

## Part 1. Install Python (once, about 5 minutes)

1. Go to **https://www.python.org/downloads/** and click the big yellow
   "Download Python 3.x" button.
2. Run the installer. **On the first screen, tick "Add python.exe to PATH"**
   at the bottom. Then click "Install Now".
3. Check it worked: open the Start menu, type **PowerShell**, open it, and
   type:

   ```
   py --version
   ```

   You should see something like `Python 3.13.1`. If you see an error, close
   PowerShell, open a new one and try again; if it still fails, rerun the
   installer and make sure the PATH box is ticked.

> **What's PowerShell?** A window where you type commands instead of
> clicking. Type a command, press Enter, wait for it to finish (you'll get a
> new line ending in `>`), then type the next one.

## Part 2. Get the code and its packages (once)

1. **Unzip** the folder Spencer sent you (right-click the .zip →
   "Extract All…"). Put it somewhere easy, e.g. `Documents\gpc_rheology_link`.
   Inside you should see `gpc_rheology_link.py`, `config.py`, `README.md`,
   a `data` folder, and so on.
2. **Open PowerShell in that folder.** The easy way: open the folder in File
   Explorer, click in the address bar at the top (where the folder path is),
   type `powershell` and press Enter. A PowerShell window opens already in
   the right place.
3. **Install the packages** the code needs (numpy, pandas, scikit-learn,
   matplotlib, and two Excel readers). Copy this line, paste it into
   PowerShell (right-click pastes) and press Enter:

   ```
   py -m pip install -r requirements.txt
   ```

   This takes a minute or two and prints a lot. It's done when the last
   line says `Successfully installed ...`.
4. **Optional check** that everything works on your computer (about a
   minute):

   ```
   py tests\run_all.py
   ```

   The last line should be `OK - all 2 test files passed`.

## Part 3. Run the analysis

In PowerShell, in the folder (see Part 2, step 2):

```
py gpc_rheology_link.py
```

It prints a line for each model it tries, then a summary, then
`Wrote ...\runs\20261203_141500` (the date and time). The whole thing takes
under a minute.

## Part 4. Look at the results

Open the new folder inside `runs` (the newest one). Start with:

1. **`plots\ranking_r2_cv.png`**: one row per kind of rheology data, best at
   the top. Look at the **orange diamonds**: "leave one lot out", the fair
   test where the model predicts a lot it never saw. Further right is better:
   **1 = perfect**, **0 = no better than guessing the average**.
2. **`plots\fit_frequency_tan_delta.png`** (or whichever row came out on
   top):
   - **Left panel:** each dot is one rheology run, coloured by lot, against
     its lot's GPC score. The line is the fit.
   - **Right panel:** each lot predicted by a model that never saw it. Dots
     close to the dotted diagonal are good predictions.
   - **Black rings:** PSTB. It has no GPC yet, so those are predictions.
3. **`summary.txt`** (opens in Notepad): the same numbers as tables.

What the words mean (view, feature, PC1, leave-one-lot-out, R²) is
explained in `README.md`, under "The idea in one paragraph" and "Method".

## Part 5. Change something

All settings are in **`config.py`**. Open it in Notepad (right-click → "Open
with" → Notepad), or better, in the free editor
[VS Code](https://code.visualstudio.com/), which colours the text so it's
easier to read. Each setting has a comment above it (lines starting with `#`)
saying what it does.

A safe first experiment: find the line

```python
FEATURES = ["tan_delta", "complex_modulus", "complex_viscosity", "storage_loss"]
```

change it to

```python
FEATURES = ["tan_delta"]
```

save, and run `py gpc_rheology_link.py` again. You get a new folder in
`runs` with only the tan δ models. Every run folder keeps a copy of the
`config.py` it used, so you can't lose track of what made what.

**Rules of the config file** (it's a Python file):
- Text values are in "quotes".
- Lists are in [square brackets], separated by commas.
- `True` / `False` start with a capital letter.
- Anything after a `#` is a comment that Python ignores. Putting a `#` at the
  start of a line "turns it off".

If you break something, the script tells you which setting is wrong. Or
copy `tests\reference\base_config.py` back over `config.py` to get the
original settings.

## Part 6. Adding new measurements

Each data folder (`data\polystyrene`, `data\polystyrene_testset_b`,
`data\polystyrene_gpc`) has a `manifest.csv`, a list of every file, one
row per sample. To add a run:

1. Copy the exported `.xls`/`.xlsx` into the matching `raw` folder, next to
   the others.
2. Open `manifest.csv` in Excel or Notepad. Add a row like the existing ones:
   - a new `sample_id`
   - `role` = `candidate` (or `target` for PSTB)
   - `batch` = the lot, e.g. `PS04`
   - `raw_file` = the path to your file, e.g. `raw/PS04/PS04_LVE9_200.xls`

   Keep the other columns the same as the lot's other rows.
3. Save it, keeping the CSV format if Excel asks, and run the script again.

The sheets are looked up by name ("Amplitude sweep - 2" and so on), so
exports with or without the extra "Details" sheet both work. Pa, kPa and MPa
exports are all converted automatically.

## If something goes wrong

| What you see | What to do |
|---|---|
| `'py' is not recognized` | Python isn't installed or wasn't added to PATH. Redo Part 1 and tick the PATH box. |
| `No module named 'sklearn'` (or pandas, xlrd, ...) | The packages aren't installed. Redo Part 2, step 3. |
| `can't open file ... gpc_rheology_link.py` | PowerShell isn't in the project folder. Redo Part 2, step 2. |
| `raw_file not found` | A `manifest.csv` row points at a file that isn't there. Check the spelling and folder. |
| `PermissionError` when writing | A file from an older run is open in Excel. Close it and run again. |
| Anything else | Send Spencer the last ~20 lines PowerShell printed (copy them, or take a screenshot). |
