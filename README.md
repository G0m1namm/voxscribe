# VoxScribe

Turn any video or audio file into clean text, **YouTube-ready subtitles** and translations.
Everything runs on your own computer: no cloud, no accounts, no API keys.

VoxScribe cleans background noise, writes the transcript with Whisper
([faster-whisper](https://github.com/SYSTRAN/faster-whisper)), and can translate it with
NLLB-200. A second tab, **Clean audio**, turns a video or audio file into a studio-quality voice
track. You use it from a simple web page that opens in your browser.

## Install (one line)

**macOS** (open the *Terminal* app, paste, press Enter):

```sh
curl -LsSf https://raw.githubusercontent.com/G0m1namm/voxscribe/main/install.sh | sh
```

**Windows** (open *PowerShell*, paste, press Enter):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/G0m1namm/voxscribe/main/install.ps1 | iex"
```

The installer does everything for you:

1. installs [uv](https://docs.astral.sh/uv/) (a small Python manager) if you do not have it;
   on Windows it also installs the free Microsoft Visual C++ Runtime if it is missing
   (Windows asks for permission once: click **Yes**);
2. puts VoxScribe in `~/VoxScribe/app` (Windows: `%USERPROFILE%\VoxScribe\app`);
3. installs Python 3.12 and the libraries (you do not need Python installed);
4. downloads the speech and translation models and the small noise-removal model (about 1 GB in
   total, one time);
5. creates a launcher and opens VoxScribe in your browser.

You do **not** need Python, Git or ffmpeg. You need about 3 GB of free disk space and an
internet connection for the install and the model download. Windows needs a regular
Intel/AMD (x64) PC; Windows on ARM (e.g. Snapdragon laptops) is not supported yet.
Running the same command again updates VoxScribe; your results are never touched.

### Open it again later

- **macOS:** double-click `VoxScribe.command` in the `VoxScribe` folder in your home folder.
  (The first time, macOS may ask you to confirm: right-click, **Open**.)
- **Windows:** double-click the **VoxScribe** shortcut on your Desktop, or `VoxScribe.bat` in
  `%USERPROFILE%\VoxScribe`.

A black window stays open while the program runs; close it to stop VoxScribe.

### From a source checkout (developers)

```sh
git clone https://github.com/G0m1namm/voxscribe && cd voxscribe
./start.sh          # macOS / Linux  (start.command also works by double-click)
start.bat           # Windows
```

or directly: `uv sync && uv run voxscribe`.

## How to use it

The page has two tabs, **Transcribe** and **Clean audio**, each with three numbered cards. A language switch (English / Espanol) at the top changes the
whole screen; it starts in your computer's language.

1. **Choose your file.** Drag a video or audio file onto the big box, or click it to browse.
   MP3, WAV, M4A, FLAC, MP4, MOV, MKV, WEBM and most other formats work. The **Transcribe**
   button stays disabled until a file is chosen.
2. **Options.**
   - *Clean background noise* (on by default) makes voices clearer before the text is written.
   - *Also translate into*: tick Spanish, English, Chinese (Traditional 繁體中文 or Simplified
     简体中文) or any other language you need.
   - *Advanced settings* (closed by default): *Accuracy* (the model size, see below), the noise
     cleaning strength, and the language spoken in the file (detected automatically by default).
3. **Get your transcript.** Press **Transcribe**. A progress bar shows what is happening and
   roughly how long is left. The first run downloads the model, which takes longer.

When it finishes you see a green **All done!** banner, one tab per language with the text and
subtle timestamps, a **Copy text** button, a player with the cleaned audio, download buttons for
every file and an **Open output folder** button.

## Clean audio

The **Clean audio** tab takes a video or audio file and gives you back a professionally cleaned voice
track: background noise removed, volume evened out and set to YouTube's loudness standard. Use it
for the audio of a video you are about to upload.

1. **Choose your file** (same as above).
2. **Options.**
   - *How much noise to remove*: **Light** keeps some natural room sound, **Medium**
     (recommended, the default) is a good balance, and **Strong** removes the most noise, but voices
     can sound less natural.
   - *Even out the volume* (on by default): makes quiet and loud parts more even and sets the
     volume to YouTube's standard (-14 LUFS, with a -1 dBFS peak ceiling). If you turn it off, the
     audio is only made as loud as possible without clipping.
3. **Clean audio.** The button stays disabled until a file is chosen. A progress bar shows each
   step.

When it finishes you get a green banner, two players, **Before** (your original) and **After**
(the cleaned voice), so you can compare, and two downloads: **Download WAV (best quality)** and
**Download MP3 (smaller file)**, plus **Open folder**. Both files have the same length as your
original, so they stay in sync with the video. They are saved in the run's output folder (see
[Where are my files?](#where-are-my-files)):

| File | What it is |
| --- | --- |
| `name.clean.wav` | Cleaned voice, 48 kHz, 16-bit, mono |
| `name.clean.mp3` | The same, as a 192 kbps MP3 (skipped if your system has no MP3 encoder) |

The "Before" preview is a temporary file and is not saved in the output folder.

How it works: the audio is converted to mono, rumble below 80 Hz is removed, and the neural noise
remover [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) (about 9 MB, runs on your CPU)
takes out the noise. The volume option then applies a gentle leveler that only touches speech
(never boosting the quiet noise between words), normalises the loudness to -14 LUFS (ITU-R BS.1770-4)
and finishes with a peak limiter. Long files are processed in 30-second pieces, so hour-long videos
do not need much memory. The transcription tab keeps its own, lighter noise cleaning.

## Subtitles for YouTube

Every language is saved as a separate set of files ending in `_` and its language code in capitals:

| File | What it is |
| --- | --- |
| `name_ES.srt`, `name_EN.srt`, `name_TW.srt`, `name_CN.srt` | **Subtitles to upload to YouTube** (the main result) |
| `name_<LANG>.vtt` | The same subtitles as WebVTT |
| `name_<LANG>.txt` | Plain text, one line per phrase, **no timestamps** (for YouTube's *Auto-sync*) |
| `name_<LANG>.timestamps.txt` | Readable transcript with `[hh:mm:ss]` before each line |
| `name_<LANG>.json` | Everything in a machine-readable file |
| `name.cleaned.wav` | The cleaned audio (48 kHz, 16-bit WAV) |
| `name-all.zip` | All of the above in one download |

Chinese files end in `_TW` or `_CN`: `name_TW.srt` is Traditional Chinese (繁體中文) and
`name_CN.srt` is Simplified Chinese (简体中文). Other languages use their own code, for example
`name_ES.srt` for Spanish and `name_EN.srt` for English.

The subtitle files are written the way YouTube likes them: UTF-8 without BOM, one line per caption
(at most about 50 characters, 16 for Chinese), captions between 0.7 and 7 seconds,
no overlaps and no empty captions. Long sentences are split at natural pauses using word timings.
Chinese subtitles and transcripts leave out commas and full stops, as Chinese subtitles usually
do: a pause inside a line becomes a space. Question and exclamation marks stay.

**To add them to your video:**

1. Open [YouTube Studio](https://studio.youtube.com) and click **Content**.
2. Click the video, then **Subtitles** in the left menu.
3. Click **Add language** and choose the language of the file (for example Spanish).
4. Under **Subtitles** click **Add**, then **Upload file**.
5. Choose **With timing** and select the `.srt` file for that language.
6. Click **Publish**.

Repeat for each language; each language is its own file. The same steps are shown in the app under
**How to add these to YouTube**.

## Models: size, memory and speed

Pick the *Accuracy* in **Advanced settings**. A model downloads the first time you use it.
Numbers are approximate.

| Setting in the app | Model | Download | Memory (RAM) | Notes |
| --- | --- | --- | --- | --- |
| Fastest (draft quality) | `tiny` | 75 MB | about 1 GB | quick drafts, clear speech only |
| Fast (lower accuracy) | `base` | 145 MB | about 1 GB | |
| **Balanced (recommended)** | `small` | 500 MB | about 2 GB | good default for most videos |
| Accurate (slower) | `medium` | 1.5 GB | about 5 GB | noisy audio, accents |
| Most accurate (slowest) | `large-v3-turbo` | 1.6 GB | about 6 GB | best quality |

Translation uses one extra model (NLLB-200 distilled 600M, about 600 MB, about 1.5 GB RAM) that
downloads the first time you tick a language to translate into.

The noise-removal model for the **Clean audio** tab (DeepFilterNet3, about 9 MB) downloads
with the other models during the install, or the first time you use the tab if it is missing.
Once downloaded it works offline.

To download a different model ahead of time: `uv run voxscribe --download-models --model medium`.

## Where are my files?

In `~/VoxScribe/outputs/` (Windows: `%USERPROFILE%\VoxScribe\outputs`), one folder per run named
`<file name>-<date>-<time>`. The **Open output folder** button in the app opens it. The
**Clean audio** tab saves `name.clean.wav` and `name.clean.mp3` there, too.

## Speed and GPU

VoxScribe works on any computer using the CPU (on Apple Silicon Macs too). If you have an NVIDIA
graphics card on Windows or Linux, VoxScribe first checks, in a separate process, that the speech
model really runs on it (this needs NVIDIA's CUDA 12 cuBLAS and cuDNN 9 libraries, not only the
driver). If the check passes the GPU is used (float16), which is much faster; if it fails, crashes
or takes more than 3 minutes, the CPU is used without asking you anything. To choose yourself, set
`VOXSCRIBE_DEVICE=cpu` or `VOXSCRIBE_DEVICE=cuda` before starting the app. Roughly, on a modern laptop CPU the `small` model transcribes about as fast as the
audio plays or faster.

## When something goes wrong

VoxScribe keeps a log in the `logs` folder next to your outputs (`~/VoxScribe/logs` on Mac and
Linux, `C:\Users\<you>\VoxScribe\logs` on Windows). `voxscribe.log` lists every step of every
job with its time, any error with its details, and, if a job stops moving for 5 minutes, what the
app was doing at that moment. `crash.log` holds the report written when the app itself crashes.
Send both files when you ask for help.

## Privacy

Your files never leave your computer. Audio cleaning, transcription and translation all run
locally. The only network use is downloading the models (from Hugging Face) and the installer.
The app listens on `127.0.0.1` only (the `--share` option, which would create a public link, is off
unless you explicitly pass it), Gradio analytics are turned off, and no web fonts or scripts are
loaded from other sites.

## Command line

```
voxscribe                      # start the app (opens your browser)
voxscribe --no-browser         # start without opening the browser
voxscribe --port 8080          # choose a port (a free one is picked if 7860 is busy)
voxscribe --download-models [--model small]   # speech, translation and noise-removal models
voxscribe --check              # check that everything needed is installed
voxscribe --help
```

Environment variables for the installers: `VOXSCRIBE_SOURCE_DIR` (install from a local folder),
`VOXSCRIBE_NO_LAUNCH=1` (do not start the app at the end), `VOXSCRIBE_SKIP_MODELS=1` (do not
download models during the install), `VOXSCRIBE_FORCE_VCREDIST=1` (Windows: reinstall the
Visual C++ Runtime even if it is present). `VOXSCRIBE_HOME` changes where `outputs/` lives.

## Troubleshooting

- **The page does not open.** Open <http://127.0.0.1:7860> yourself (the port is shown in the
  black window if 7860 was busy).
- **macOS says the launcher cannot be opened.** Right-click `VoxScribe.command`, choose **Open**,
  then **Open** again. You only need to do this once.
- **Windows: "VoxScribe cannot start because a free Microsoft component is missing".** Install the
  [Microsoft Visual C++ Runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe) (open the file,
  click Install), or simply run the install command again.
- **Windows: "permission denied" or "Access is denied" during the install.** Run the command
  again and check these, in order:
  1. When Windows asks for permission, click **Yes**. If it asks for an administrator password you
     do not have, ask the person who manages the PC to type it.
  2. Close any VoxScribe window that is still open (the installer also tries to close it).
  3. Antivirus programs sometimes hold new files for a moment: wait a minute and try again.
  4. Work or school computers may block installing programs; ask your IT team.

  Everything the installer showed is saved in `%USERPROFILE%\VoxScribe\install-log.txt`; send that
  file to whoever is helping you.
- **Windows SmartScreen or antivirus warns about the script.** The installer is a plain text file
  you can read first; choose "Run anyway" only if you trust it.
- **"Could not read this file."** The file may be damaged or an unsupported format. Try opening it in
  a media player first.
- **No speech found.** The file is silent or the voice is too quiet. Try turning on noise cleaning
  or a more accurate model.
- **Out of memory / very slow.** Choose a smaller model in **Advanced settings**.
- **The download stops halfway.** Run the install command again; finished downloads are reused.
- **Translation says a language is not supported.** NLLB does not cover every spoken language;
  the transcript in the original language is still saved.
- **Chinese text looks like boxes.** Install a font with Chinese characters on your system.

## Uninstall

1. Delete the `VoxScribe` folder in your home folder (on Windows also the Desktop shortcut).
   This removes the program and your saved results, so copy anything you want to keep first.
2. Optional: delete the downloaded models, `~/.cache/huggingface` (Windows:
   `%USERPROFILE%\.cache\huggingface`). Other programs may share this cache.
3. Optional: uv itself (`~/.local/bin/uv`) and its Python downloads (`uv cache clean`).

## Licenses

- VoxScribe code: **MIT** (see `LICENSE`).
- Speech models: OpenAI Whisper (**MIT**), converted for faster-whisper by Systran.
- Translation model: Meta **NLLB-200** (distilled 600M, CTranslate2 int8 conversion
  `JustFrederik/nllb-200-distilled-600M-ct2-int8`), licensed **CC-BY-NC-4.0**. This license
  allows **non-commercial use only**. If you use VoxScribe commercially, do not use the translation
  feature (transcription and noise cleaning are not affected), or obtain a license that permits it.
- Noise-removal model (Clean audio tab): **DeepFilterNet3** by Hendrik Schröter
  (MIT / Apache-2.0), run from the ONNX export `soniqo/DeepFilterNet3-ONNX` (MIT).
- Other libraries (Gradio, CTranslate2, noisereduce, SciPy and more) keep their own licenses.

## Development

```sh
uv sync                              # install everything, including pytest and ruff
uv run ruff check
uv run pytest                        # fast tests (one golden test downloads the 9 MB noise model,
                                     # and is skipped when offline)
uv run pytest -m e2e                 # real end-to-end run with the tiny model (downloads ~75 MB)
```

CI runs lint and tests on macOS, Windows and Linux, and also runs both installers.
