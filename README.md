# WhatHuh

Automatically Create Subtitles For Video Files

So if you have older movies or tv shows that are impossible to get subtitles for or you want to easily sub movies you create this is about as easy as it can be.

WhatHuh comes from the frustration of there not being an easy way to get or create subs so that I can still enjoy watching things despite my hearing loss.

<img width="1310" height="585" alt="image" src="https://github.com/user-attachments/assets/3b41b37e-43b6-4b94-a481-4c0e60f6153b" />

<img width="1504" height="1127" alt="image" src="https://github.com/user-attachments/assets/9cfd7da8-a8e4-4a7b-8a84-689847fbe63b" />

## Features

- **GUI and CLI** - A simple window, and a command line for scripting
- **Whole-Recording Transcription** - Cuts the audio at quiet moments, so no dialogue is skipped and repetition loops can't spread
- **Word-Accurate Timing** - Subtitles start when the first word is spoken
- **Readable Subtitles** - Never more than two lines at a time, split where the speaker pauses
- **Cohere Transcribe and Whisper** - Both run on WhatHuh's own GPU code, with no Python or CUDA toolkit to install
- **Voice Activity Detection (VAD)** - Silero VAD helps remove text the models make up over silence
- **Checked Downloads** - Every model comes straight from its maker, pinned to one version and checked against its SHA-256
- **Optional Audio Filter** - FFmpeg noise reduction and normalization (`--audio-filter`)
- **Native AOT** - Self-contained executables with no runtime dependency

## Requirements

- **Windows** and an **NVIDIA RTX 30 series** GPU or newer, with an up-to-date driver
- **[FFmpeg](https://ffmpeg.org/)** - Must be installed and available in PATH

## CLI Usage

### Commands

| Command | Alias | Description |
|---------|-------|-------------|
| `transcribe <input>` | `-t` | Transcribe video files to SRT subtitles |
| `setup` | `-s` | Download and configure dependencies |
| `info` | `-i` | Display system and configuration info |

### Transcribe Options

| Option | Alias | Default | Description |
|--------|-------|---------|-------------|
| `--output` | `-o` | (input).srt | Output SRT file path |
| `--model` | `-m` | base | Speech model (see below) |
| `--language` | `-l` | auto | Language code or 'auto' for detection |
| `--no-vad` | `-n` | false | Don't use voice detection to remove made-up text |
| `--audio-filter` | | false | Filter noise from the audio first (usually less accurate) |
| `--beam-size` | `-b` | 1 | Whisper beam size. Above 1 is slower and was less accurate on most of the TV episodes tried |

### Setup Options

| Option | Alias | Description |
|--------|-------|-------------|
| `--all` | `-a` | Setup all dependencies |
| `--ffmpeg` | `-f` | Check FFmpeg availability |
| `--vad` | `-v` | Download Silero VAD model |
| `--whisper` | `-w` | Download specified speech model |

### Examples

```bash
# Transcribe a single file
whathuh -t video.mp4

# Use Cohere Transcribe for best accuracy
whathuh -t video.mp4 -m cohere

# Use Whisper large-v3 for languages Cohere doesn't know
whathuh -t video.mp4 -m large-v3

# English only, disable VAD
whathuh -t video.mp4 -l en -n

# Transcribe entire folder with medium model
whathuh -t "C:\Videos" -m medium

# Transcribe MKV files in English with large-v3 model
whathuh -t *.mkv -m large-v3 -l en

# Setup all dependencies
whathuh -s -a

# Download large-v3 model
whathuh -s -w large-v3

# Show system info
whathuh -i
```

## Speech Models

Models are downloaded automatically on first use. **Use Cohere if it knows the language, and Large-v3 if it doesn't.**

They're kept in `%LOCALAPPDATA%\WhatHuh\models`, which the GUI and CLI share. A model next to the program is used from there instead.

| Model | Download | Description |
|-------|----------|-------------|
| Base | 290 MB | Fast and surprisingly accurate for most use cases |
| Small | 970 MB | Better accuracy |
| Medium | 3.1 GB | High accuracy |
| Large-v3 | 3.1 GB | The best of Whisper, 100 languages |
| Cohere | 4.3 GB | Best accuracy and word timing, 14 languages |

Base, Small and Medium also come in English-only versions: `base-en`, `small-en` and `medium-en`.

Words that differ from the official subtitles, on average over five TV episodes (official subtitles often shorten what's said, so none can reach zero):

| Model | Words that differ |
|-------|-------------------|
| Cohere | 6.7% |
| Large-v3 | 8.1% |

Cohere Transcribe 2 understands English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese and Korean. It needs about 5 GB of VRAM.

## Voice Activity Detection

The model hears the whole recording, in pieces of up to 28 seconds cut at quiet moments. Silero VAD then checks the result: stock phrases the models tend to make up, such as "Thank you.", are removed where no speech was detected. Other lines are always kept, because voice detection can miss quiet or shouted dialogue.

## Building from Source

```bash
# Clone the repository
git clone https://github.com/Echostorm44/WhatHuh.git
cd WhatHuh

# Build all projects
dotnet build

# Run GUI
dotnet run --project src/WhatHuh.Gui

# Run CLI
dotnet run --project src/WhatHuh.Cli -- --help
```

## Credits

- [Whisper](https://github.com/openai/whisper) by OpenAI
- [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere Labs
- [Silero VAD](https://github.com/snakers4/silero-vad) by Silero Team
- [Spectre.Console](https://spectreconsole.net/)
- [AvaloniaUI](https://avaloniaui.net/)
- Image icons by rsetiawan - Flaticon

## License

MIT License - See LICENSE for details
