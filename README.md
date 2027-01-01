# WhatHuh

Automatically Create Subtitles For Video Files

So if you have older movies or tv shows that are impossible to get subtitles for or you want to easily sub movies you create this is about as easy as it can be.

WhatHuh comes from the frustration of there not being an easy way to get or create subs so that I can still enjoy watching things despite my hearing loss.

<img width="1310" height="585" alt="image" src="https://github.com/user-attachments/assets/3b41b37e-43b6-4b94-a481-4c0e60f6153b" />

<img width="1504" height="1127" alt="image" src="https://github.com/user-attachments/assets/9cfd7da8-a8e4-4a7b-8a84-689847fbe63b" />

## Features

- **Cross-platform** - AvaloniaUI GUI works on Windows, macOS, and Linux
- **CLI Support** - Spectre.Console-powered command line interface for scripting
- **Whole-Recording Transcription** - Cuts the audio at quiet moments, so no dialogue is skipped and repetition loops can't spread
- **Word-Accurate Timing** - Subtitles start when the first word is spoken
- **Readable Subtitles** - Never more than two lines at a time, split where the speaker pauses
- **Cohere Transcribe** - The most accurate choice, run by WhatHuh's own GPU code, with no Python or CUDA toolkit to install
- **Voice Activity Detection (VAD)** - Silero VAD helps remove text the models make up over silence
- **Multiple Whisper Backends** - Automatically uses CUDA, Vulkan, CoreML, OpenVINO, or CPU
- **LLM Refinement** - Optional Ollama integration to clean up transcripts
- **Optional Audio Filter** - FFmpeg noise reduction and normalization (`--audio-filter`)
- **Native AOT** - Self-contained executables with no runtime dependency

## Requirements

- **[FFmpeg](https://ffmpeg.org/)** - Must be installed and available in PATH
- **[Ollama](https://ollama.com/)** (optional) - For LLM transcript refinement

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
| `--refine` | `-r` | false | Enable LLM refinement via Ollama |
| `--llm-model` | | phi3:mini | LLM model for refinement |
| `--beam-size` | `-b` | 1 | Whisper beam size. Above 1 is slower and was less accurate on most of the TV episodes tried |

### Setup Options

| Option | Alias | Description |
|--------|-------|-------------|
| `--all` | `-a` | Setup all dependencies |
| `--ffmpeg` | `-f` | Check FFmpeg availability |
| `--vad` | `-v` | Download Silero VAD model |
| `--whisper` | `-w` | Download specified speech model |
| `--ollama` | | Check Ollama availability |

### Examples

```bash
# Transcribe a single file
whathuh -t video.mp4

# Use Cohere Transcribe for best accuracy (NVIDIA RTX 30 series or newer)
whathuh -t video.mp4 -m cohere

# Use Whisper large-v3 on other hardware
whathuh -t video.mp4 -m large-v3

# English only, disable VAD
whathuh -t video.mp4 -l en -n

# Transcribe entire folder with medium model
whathuh -t "C:\Videos" -m medium

# Transcribe MKV files with LLM refinement
whathuh -t *.mkv -r

# Transcribe entire folder, use large-v3 model, English language, and LLM refinement with llama3.2
whathuh -t F:\Temp\ -m large-v3 -l en -r --llm-model llama3.2:latest

# Setup all dependencies
whathuh -s -a

# Download large-v3 model
whathuh -s -w large-v3

# Show system info
whathuh -i
```

## Speech Models

Models are downloaded automatically on first use. **Use Cohere if you have the GPU for it, and Large-v3 if you don't.**

| Model | Description |
|-------|-------------|
| Base | Fast and surprisingly accurate for most use cases |
| Base-en | Base with special English training |
| Small | Better accuracy, more resources |
| Medium | High accuracy, significant resources |
| Large-v3 | The best of Whisper, 99 languages, requires significant VRAM |
| Cohere | Best accuracy and word timing, 14 languages, NVIDIA RTX 30 series or newer on Windows |
| Canary | English only, NVIDIA RTX 30 series or newer on Windows. Less accurate than Large-v3 |

Words that differ from the official subtitles, on average over five TV episodes (official subtitles often shorten what's said, so none can reach zero):

| Model | Words that differ |
|-------|-------------------|
| Cohere | 6.5% |
| Large-v3 | 8.1% |
| Canary | 10.6% |

Cohere Transcribe 2 understands English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Arabic, Vietnamese, Chinese, Japanese and Korean. It needs about 5 GB of VRAM, and a 4.3 GB download from its maker.

## Runtime Selection

For Whisper, Whisper.net automatically selects the best available runtime:

1. **[CUDA](https://developer.nvidia.com/cuda-13-0-0-download-archive)** - NVidia GPUs with CUDA drivers
    Requires [CUDA](https://developer.nvidia.com/cuda-13-0-0-download-archive) 13.1 or later and updated NVIDIA drivers!
2. **Vulkan** - Vulkan support
3. **CoreML** - Apple Silicon Macs
4. **OpenVINO** - Intel hardware acceleration
5. **CPU** - Universal fallback

## Voice Activity Detection

The model hears the whole recording, in pieces of up to 28 seconds cut at quiet moments. Silero VAD then checks the result: stock phrases the models tend to make up, such as "Thank you.", are removed where no speech was detected. Other lines are always kept, because voice detection can miss quiet or shouted dialogue.

## LLM Refinement (Optional)

For possibly better results, enable LLM refinement with Ollama.
I really need to stress that this isn't always perfect and results vary widely based on model and on the text it is working with. 

With that said:

1. Install [Ollama](https://ollama.ai)
2. Pull a model: `ollama pull phi3:mini`
3. Enable refinement in GUI or use `--refine` in CLI

The LLM corrects:
- Spelling and grammar errors
- Disfluencies (um, uh, you know)
- Acronym capitalization
- Homophones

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

- [Whisper.net](https://github.com/sandrohanea/whisper.net) by Sandro Hanea
- [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) by Cohere Labs
- [Canary-Qwen](https://huggingface.co/nvidia/canary-qwen-2.5b) by NVIDIA, with word timing from [Granite Speech](https://huggingface.co/ibm-granite/granite-speech-5.0-2b) by IBM
- [Silero VAD](https://github.com/snakers4/silero-vad) by Silero Team
- [Spectre.Console](https://spectreconsole.net/)
- [AvaloniaUI](https://avaloniaui.net/)
- Image icons by rsetiawan - Flaticon

## License

MIT License - See LICENSE for details
