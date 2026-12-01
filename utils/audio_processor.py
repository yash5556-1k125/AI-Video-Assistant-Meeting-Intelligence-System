import yt_dlp
from pydub import AudioSegment
import os

FFMPEG_BIN = (
    r"C:\Users\Asus\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin"
)
os.environ["PATH"] = FFMPEG_BIN + os.pathsep + os.environ.get("PATH", "")
AudioSegment.converter = os.path.join(FFMPEG_BIN, "ffmpeg.exe")
AudioSegment.ffprobe = os.path.join(FFMPEG_BIN, "ffprobe.exe")

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    base_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "ffmpeg_location": FFMPEG_BIN,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
        "quiet": False,
    }

    # Strategy sequence: Browser cookies -> Android/web client bypass -> default
    strategies = [
        {"cookiesfrombrowser": ("chrome",)},
        {"cookiesfrombrowser": ("edge",)},
        {"extractor_args": {"youtube": {"player_client": ["android", "web"]}}},
        {"cookiesfrombrowser": ("firefox",)},
        {},
    ]

    last_error = None
    for strategy in strategies:
        ydl_opts = {**base_opts, **strategy}
        try:
            strat_name = list(strategy.keys())[0] if strategy else "default"
            print(f"Attempting YouTube audio download with strategy: {strat_name}...")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                filename = os.path.splitext(ydl.prepare_filename(info))[0] + ".wav"
                print(f"Successfully downloaded YouTube audio: {filename}")
                return filename
        except Exception as e:
            print(f"Strategy {strategy} failed ({str(e)[:80]}). Trying next strategy...")
            last_error = e

    raise RuntimeError(f"Failed to download YouTube audio after attempting browser cookies and client fallbacks: {last_error}")


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000) # mono audio 16khz -16 kilohz (most convinent)
    audio.export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunck_minutes: int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunck_minutes * 60 * 1000

    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk = audio[start: start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")

        chunks.append(chunk_path)
    return chunks


def process_input(source: str) -> list:
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
