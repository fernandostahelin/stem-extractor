#!/usr/bin/env python3
"""Extrai stems de uma música e abre um projeto do Reaper para ensaiar.

Motor padrão: BS-RoFormer-SW (RoFormer 6-stem) via ``audio-separator``.
Demucs (htdemucs_ft) é opcional (``--engine demucs|both``).

O modo padrão é ``full``: grava os 6 stems que o RoFormer já separou numa
passada. ``--mode bass`` grava só baixo e no_bass. No Demucs, ``--mode bass``
usa ``--two-stems`` e separa menos.

Também gera ``no_bass.wav`` (a música sem o contrabaixo), no mesmo ganho dos
outros stems, e ``rehearsal.rpp``: a faixa "Sem baixo" entra soando e "Baixo"
entra muda.

  output/<musica>/rehearsal.rpp
  output/<musica>/original.<ext>          # só quando a entrada é uma URL
  output/<musica>/bs_roformer/  bass, no_bass, drums, vocals, guitar, piano, other
  output/<musica>/demucs/       só com --engine demucs|both

Uso:
  uv run stem_extractor.py "examples/minha musica.mp3"
  uv run stem_extractor.py "https://www.youtube.com/watch?v=..."
  uv run stem_extractor.py "examples/minha musica.mp3" --no-open
  uv run stem_extractor.py "examples/minha musica.mp3" --duration 30
  uv run stem_extractor.py "examples/minha musica.mp3" --mode bass
  uv run stem_extractor.py "examples/minha musica.mp3" --force
  uv run stem_extractor.py --list-models
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
# Motor padrão: BS-RoFormer-SW (RoFormer 6-stem SOTA) via audio-separator.
# Produz 6 stems incl. "bass"; o "no bass" é a soma dos demais.
# Veja alternativas com --list-models.
ROFORMER_MODEL = "BS-Roformer-SW.ckpt"
ROFORMER_DIR = "bs_roformer"

# Motor opcional (--engine demucs|both).
DEMUCS_MODEL = "htdemucs_ft"
DEMUCS_DIR = "demucs"

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "output"

DEMUCS_STEMS = ("drums", "bass", "other", "vocals")

# Ordem das faixas no Reaper. A primeira entra soando; o resto entra mudo.
# "Sem baixo" é o play-along. Nomes de arquivo continuam em inglês.
REAPER_TRACKS: tuple[tuple[str, str, bool], ...] = (
    ("no_bass.wav", "Sem baixo", False),
    ("bass.wav", "Baixo", True),
    ("drums.wav", "Bateria", True),
    ("guitar.wav", "Guitarra", True),
    ("piano.wav", "Piano", True),
    ("vocals.wav", "Voz", True),
    ("other.wav", "Outros", True),
)

DONE_NAME = ".done"


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def die(msg: str) -> None:
    print(f"erro: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd: list[str]) -> None:
    print("  →", " ".join(cmd))
    subprocess.run(cmd, check=True)


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        die("ffmpeg não encontrado no PATH (necessário para ler/cortar áudio).")


def require_ytdlp() -> None:
    if shutil.which("yt-dlp") is None:
        die("yt-dlp não encontrado no PATH (necessário para URLs). Instale com: brew install yt-dlp")


def default_model_cache() -> Path:
    """Pesos do audio-separator. Fora de /tmp, que o macOS apaga ao reiniciar."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "audio-separator-models"
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "audio-separator-models"


def prepare_model_cache(path: Path) -> None:
    """Cria o cache e, se ele ainda estiver vazio, traz os pesos que o
    audio-separator guardava em /tmp."""
    path.mkdir(parents=True, exist_ok=True)
    legacy = Path("/tmp/audio-separator-models")
    if not legacy.is_dir() or any(path.iterdir()):
        return
    moved = False
    for item in legacy.iterdir():
        shutil.move(str(item), path / item.name)
        moved = True
    if moved:
        print(f"  pesos trazidos de {legacy}")


def done_token(mode: str, duration: float | None) -> str:
    span = "-" if duration is None else f"{duration:g}"
    return f"{mode}|{span}"


def separation_done(out_dir: Path, token: str) -> bool:
    marker = out_dir / DONE_NAME
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != token:
        return False
    return (out_dir / "bass.wav").is_file() and (out_dir / "no_bass.wav").is_file()


def mark_done(out_dir: Path, token: str) -> None:
    (out_dir / DONE_NAME).write_text(token + "\n", encoding="utf-8")


def prepare_input(src: Path, duration: float | None, workdir: Path) -> Path:
    """Devolve o caminho a processar. Com ``duration``, corta os primeiros N
    segundos para um wav temporário (teste rápido no M-series)."""
    if duration is None:
        return src
    trimmed = workdir / f"{src.stem}__first{int(duration)}s.wav"
    run(["ffmpeg", "-y", "-loglevel", "error", "-t", str(duration),
         "-i", str(src), str(trimmed)])
    return trimmed


def place(src: Path, dst: Path) -> None:
    """Move ``src`` para ``dst``. No mesmo volume isso é um rename, não uma cópia."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.move(src, dst)


def sum_stems(stem_files: list[Path], out_path: Path) -> None:
    """Soma vários stems wav numa mix e grava em ``out_path``.

    Não normaliza. O ``no_bass`` fica no mesmo ganho do baixo; se a soma
    passar de 0 dBFS o wav float guarda o pico e o Reaper reproduz sem
    abaixar o baixo para compensar.
    """
    mix = None
    sr = None
    for f in stem_files:
        data, this_sr = sf.read(f, always_2d=True)
        data = data.astype(np.float64)
        if mix is None:
            mix, sr = data, this_sr
        else:
            if this_sr != sr:
                die(f"sample rate diferente em {f.name}: {this_sr} != {sr}")
            if data.shape[1] != mix.shape[1]:
                die(f"número de canais diferente em {f.name}")
            n = min(len(mix), len(data))
            mix = mix[:n] + data[:n]
    if mix is None or sr is None:
        die("nenhum stem para somar.")
    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    sf.write(out_path, mix.astype(np.float32), sr, subtype="FLOAT")
    hot = f", pico {peak:.2f}" if peak > 1.0 else ""
    print(f"  ✓ {out_path.name} (mix de {len(stem_files)} stems{hot})")


def is_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def sanitize_title(name: str) -> str:
    name = re.sub(r'[\\/:*?"<>|]', "", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    name = name[:120]
    return name or "audio"


def _saved_video_id(folder: Path) -> str | None:
    note = folder / "source.txt"
    if not note.is_file():
        return None
    lines = note.read_text(encoding="utf-8").splitlines()
    return lines[0].strip() or None


def song_dir_for_video(base: Path, title: str, video_id: str) -> Path:
    """Pasta da música. Outro vídeo com o mesmo título ganha o id no nome."""
    primary = base / sanitize_title(title)
    saved = _saved_video_id(primary)
    if saved and saved != video_id:
        return base / f"{sanitize_title(title)} [{video_id}]"
    return primary


def write_source_note(folder: Path, video_id: str, url: str, title: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "source.txt").write_text(f"{video_id}\n{url}\n{title}\n", encoding="utf-8")


def probe_youtube(url: str) -> tuple[str, str, str]:
    """Devolve (título, id, extensão) sem baixar o áudio."""
    proc = subprocess.run(
        ["yt-dlp", "--quiet", "--no-warnings", "--no-playlist", "--skip-download",
         "-f", "bestaudio/best",
         "--print", "TITLE:%(title)s",
         "--print", "ID:%(id)s",
         "--print", "EXT:%(ext)s",
         url],
        text=True, capture_output=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        die(detail or "yt-dlp não conseguiu ler a URL.")
    info: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        for key in ("TITLE", "ID", "EXT"):
            prefix = key + ":"
            if line.startswith(prefix):
                info[key] = line[len(prefix):]
    title = info.get("TITLE", "").strip()
    video_id = info.get("ID", "").strip()
    ext = info.get("EXT", "").strip() or "m4a"
    if not video_id:
        die("yt-dlp não devolveu o id do vídeo.")
    if not title or title == "NA":
        title = video_id
    return title, video_id, ext


def _downloaded_audio(folder: Path) -> list[Path]:
    return sorted(
        (p for p in folder.glob("original.*")
         if p.is_file() and not p.name.endswith(".part")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def download_audio(url: str, folder: Path, force: bool) -> Path:
    """Baixa o melhor áudio do YouTube, sem reencodar para MP3."""
    existing = _downloaded_audio(folder)
    if existing and not force:
        print(f"  áudio já baixado → {existing[0].name}")
        return existing[0]
    for stale in existing:
        stale.unlink()
    run(["yt-dlp", "--no-playlist", "--no-mtime",
         "-f", "bestaudio/best",
         "-o", str(folder / "original.%(ext)s"),
         url])
    got = _downloaded_audio(folder)
    if not got:
        die("yt-dlp não gravou o áudio.")
    print(f"  ✓ {got[0].name}")
    return got[0]


# ---------------------------------------------------------------------------
# Reaper
# ---------------------------------------------------------------------------
def _guid() -> str:
    return "{" + str(uuid.uuid4()).upper() + "}"


def _source_tag(path: Path) -> str:
    return {
        ".wav": "WAVE",
        ".mp3": "MP3",
        ".flac": "FLAC",
        ".ogg": "VORBIS",
        ".aif": "WAVE",
        ".aiff": "WAVE",
    }.get(path.suffix.lower(), "VIDEO")


def _posix_rel(path: Path, start: Path) -> str:
    rel = Path(os.path.relpath(path.resolve(), start.resolve())).as_posix()
    return rel.replace('"', "'")


def _track_block(name: str, media: str, source: str, length: float,
                 muted: bool, iid: int) -> str:
    mute = 1 if muted else 0
    selected = 0 if muted else 1
    return (
        f"  <TRACK {_guid()}\n"
        f"    NAME {name}\n"
        f"    PEAKCOL 16576\n"
        f"    BEAT -1\n"
        f"    AUTOMODE 0\n"
        f"    VOLPAN 1 0 -1 -1 1\n"
        f"    MUTESOLO {mute} 0 0\n"
        f"    IPHASE 0\n"
        f"    PLAYOFFS 0 1\n"
        f"    ISBUS 0 0\n"
        f"    BUSCOMP 0 0 0 0 0\n"
        f"    SHOWINMIX 1 0.6667 0.5 1 0.5 0 0 0\n"
        f"    SEL {selected}\n"
        f"    REC 0 0 0 0 0 0 0 0\n"
        f"    VU 2\n"
        f"    TRACKHEIGHT 0 0 0 0 0 0\n"
        f"    INQ 0 0 0 0.5 100 0 0 100\n"
        f"    NCHAN 2\n"
        f"    FX 1\n"
        f"    TRACKID {_guid()}\n"
        f"    PERF 0\n"
        f"    MIDIOUT -1\n"
        f"    MAINSEND 1 0\n"
        f"    <ITEM\n"
        f"      POSITION 0\n"
        f"      SNAPOFFS 0\n"
        f"      LENGTH {length:.6f}\n"
        f"      LOOP 0\n"
        f"      ALLTAKES 0\n"
        f"      FADEIN 1 0 0 1 0 0 0\n"
        f"      FADEOUT 1 0 0 1 0 0 0\n"
        f"      MUTE 0 0\n"
        f"      SEL 0\n"
        f"      IGUID {_guid()}\n"
        f"      IID {iid}\n"
        f"      NAME {name}\n"
        f"      VOLPAN 1 0 1 -1\n"
        f"      SOFFS 0\n"
        f"      PLAYRATE 1 1 0 -1 0 0.0025\n"
        f"      CHANMODE 0\n"
        f"      GUID {_guid()}\n"
        f"      <SOURCE {source}\n"
        f'        FILE "{media}"\n'
        f"      >\n"
        f"    >\n"
        f"  >\n"
    )


def rehearsal_stem_dir(song_dir: Path, engine: str) -> Path | None:
    """Pasta de stems que o projeto do Reaper deve usar. RoFormer ganha de Demucs."""
    order: list[Path] = []
    if engine in ("roformer", "both"):
        order.append(song_dir / ROFORMER_DIR)
    if engine in ("demucs", "both"):
        order.append(song_dir / DEMUCS_DIR)
    for folder in order:
        if (folder / "no_bass.wav").is_file() or (folder / "bass.wav").is_file():
            return folder
    return None


def write_reaper_project(song_dir: Path, stem_dir: Path, original: Path | None) -> Path | None:
    """Grava ``rehearsal.rpp``. Devolve o caminho, ou None se não houver stems."""
    present = [(filename, label, muted)
               for filename, label, muted in REAPER_TRACKS
               if (stem_dir / filename).is_file()]
    known = {filename for filename, _, _ in REAPER_TRACKS}
    for extra in sorted(stem_dir.glob("*.wav")):
        if extra.name not in known:
            present.append((extra.name, extra.stem.replace("_", " "), True))
    if not present:
        return None

    length_source = stem_dir / present[0][0]
    info = sf.info(str(length_source))
    length = float(info.duration)
    sample_rate = int(info.samplerate)

    blocks: list[str] = []
    iid = 1
    for filename, label, muted in present:
        media = _posix_rel(stem_dir / filename, song_dir)
        blocks.append(_track_block(label, media, "WAVE", length, muted, iid))
        iid += 1
    if original is not None and original.is_file():
        blocks.append(_track_block(
            "Original", _posix_rel(original, song_dir), _source_tag(original),
            length, True, iid,
        ))

    body = (
        f'<REAPER_PROJECT 0.1 "6.42" {int(time.time())}\n'
        f"  SAMPLERATE {sample_rate} 0 0\n"
        "  TEMPO 120 4 4\n"
        "  PLAYRATE 1 0 0.25 4\n"
        "  SELECTION 0 0\n"
        "  SELECTION2 0 0\n"
        "  MASTERAUTOMODE 0\n"
        "  MASTERTRACKHEIGHT 0 0\n"
        "  MASTERPEAKCOL 16576\n"
        "  MASTERMUTESOLO 0\n"
        "  MASTERTRACKVIEW 0 0.6667 0.5 0.5 0 0 0 0 0 0 0 0 0 0\n"
        "  MASTERHWOUT 0 0 1 0 0 0 0 -1\n"
        "  MASTER_NCH 2 2\n"
        "  MASTER_VOLUME 1 0 -1 -1 1\n"
        "  MASTER_PANMODE 3\n"
        "  MASTER_FX 1\n"
        "  MASTER_SEL 0\n"
        + "".join(blocks)
        + ">\n"
    )
    rpp = song_dir / "rehearsal.rpp"
    rpp.write_text(body, encoding="utf-8")
    return rpp


def open_in_reaper(path: Path) -> None:
    print(f"  abrindo {path.name} no Reaper")
    if sys.platform == "win32":
        os.startfile(path)  # type: ignore[attr-defined]
        return
    commands = [["xdg-open", str(path)]]
    if sys.platform == "darwin":
        commands = [["open", "-a", "REAPER", str(path)], ["open", str(path)]]
    for cmd in commands:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if proc.returncode == 0:
            return
    print(f"  não consegui abrir o Reaper; o projeto está em {path}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Demucs
# ---------------------------------------------------------------------------
def run_demucs(input_path: Path, out_dir: Path, device: str, mode: str,
               force: bool, token: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and separation_done(out_dir, token):
        print(f"  já separado → {out_dir}  (use --force para refazer)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp)
        cmd = [sys.executable, "-m", "demucs", "-n", DEMUCS_MODEL,
               "-d", device, "-o", str(tmp_out)]
        if mode == "bass":
            cmd += ["--two-stems", "bass"]   # gera bass.wav + no_bass.wav direto
        cmd.append(str(input_path))
        run(cmd)

        produced = tmp_out / DEMUCS_MODEL / input_path.stem
        if mode == "bass":
            place(produced / "bass.wav", out_dir / "bass.wav")
            place(produced / "no_bass.wav", out_dir / "no_bass.wav")
            print("  ✓ bass.wav, no_bass.wav")
        else:
            for stem in DEMUCS_STEMS:
                place(produced / f"{stem}.wav", out_dir / f"{stem}.wav")
            sum_stems([out_dir / f"{s}.wav" for s in DEMUCS_STEMS if s != "bass"],
                      out_dir / "no_bass.wav")
    mark_done(out_dir, token)
    print(f"  ✓ Demucs → {out_dir}")


# ---------------------------------------------------------------------------
# Motor BS-RoFormer-SW (via audio-separator)
# ---------------------------------------------------------------------------
def _label(path: Path) -> str:
    """Extrai o rótulo do stem do nome de arquivo do audio-separator,
    ex.: 'track_(Bass)_model.wav' -> 'bass'.

    Usa o ÚLTIMO grupo entre parênteses: o nome da faixa pode conter os seus
    próprios parênteses (ex.: '(Official Music Video)'), e a tag do stem é
    sempre a última que o audio-separator acrescenta."""
    groups = re.findall(r"\(([^)]+)\)", path.name)
    return (groups[-1] if groups else path.stem).strip().lower()


def arrange_roformer_outputs(labeled: list[tuple[str, Path]], out_dir: Path, mode: str) -> None:
    """Grava bass, no_bass e, no modo full, os outros stems. ``no_bass`` sai
    no mesmo ganho dos arquivos somados."""
    bass = next((p for lbl, p in labeled if lbl == "bass"), None)
    if bass is None:
        die(f"sem stem de baixo. Saídas: {[lbl for lbl, _ in labeled]}")
    place(bass, out_dir / "bass.wav")

    no_bass_src = next((p for lbl, p in labeled
                        if lbl in ("no bass", "no_bass", "instrumental")), None)
    rest = [(lbl, p) for lbl, p in labeled
            if p != bass and p != no_bass_src
            and "no bass" not in lbl and lbl != "instrumental"]

    if mode == "full":
        moved: list[Path] = []
        for lbl, p in rest:
            dest = out_dir / f"{lbl.replace(' ', '_')}.wav"
            place(p, dest)
            moved.append(dest)
        if no_bass_src is not None:
            place(no_bass_src, out_dir / "no_bass.wav")
        elif moved:
            sum_stems(moved, out_dir / "no_bass.wav")
    elif no_bass_src is not None:
        place(no_bass_src, out_dir / "no_bass.wav")
    elif rest:
        sum_stems([p for _, p in rest], out_dir / "no_bass.wav")


def run_roformer(input_path: Path, out_dir: Path, mode: str, model_cache: Path,
                 force: bool, token: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and separation_done(out_dir, token):
        print(f"  já separado → {out_dir}  (use --force para refazer)")
        return
    if mode == "bass":
        print("  o RoFormer já separa os 6 stems; --mode bass grava só baixo e no_bass")
    prepare_model_cache(model_cache)
    print(f"  pesos → {model_cache}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_out = Path(tmp)
        run(["audio-separator", str(input_path),
             "--model_filename", ROFORMER_MODEL,
             "--model_file_dir", str(model_cache),
             "--output_dir", str(tmp_out),
             "--output_format", "WAV"])
        labeled = [(_label(p), p) for p in sorted(tmp_out.glob("*.wav"))]
        if not labeled:
            die("audio-separator não gerou nenhum arquivo.")
        arrange_roformer_outputs(labeled, out_dir, mode)
    mark_done(out_dir, token)
    print(f"  ✓ {ROFORMER_MODEL} → {out_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Separa stems com BS-RoFormer-SW (padrão) e abre um projeto do Reaper.")
    ap.add_argument("input", nargs="?",
                    help="arquivo de áudio (wav/mp3/flac/...) ou URL do YouTube")
    ap.add_argument("--mode", choices=["bass", "full"], default="full",
                    help="full = todos os stems (padrão). bass = grava só baixo e no_bass. "
                         "No RoFormer o modelo já separa os 6; bass só grava menos arquivos. "
                         "No Demucs, bass usa --two-stems e separa menos.")
    ap.add_argument("--device", default="mps",
                    help="device do Demucs: mps (padrão) | cpu | cuda")
    ap.add_argument("--duration", type=float, default=None,
                    help="processa só os primeiros N segundos (teste rápido)")
    ap.add_argument("--engine", choices=["roformer", "demucs", "both"], default="roformer",
                    help="motor: roformer = BS-RoFormer-SW (padrão) | demucs | both")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"pasta de saída base (padrão: {OUTPUT_ROOT})")
    ap.add_argument("--model-cache", type=Path, default=None,
                    help="pasta persistente dos pesos do RoFormer "
                         "(padrão: ~/Library/Caches/audio-separator-models no macOS)")
    ap.add_argument("--force", action="store_true",
                    help="baixa e separa de novo mesmo se a saída já existir")
    ap.add_argument("--no-open", action="store_true",
                    help="não abre o rehearsal.rpp no Reaper")
    ap.add_argument("--list-models", action="store_true",
                    help="lista os modelos do audio-separator e sai")
    args = ap.parse_args()

    if args.list_models:
        subprocess.run(["audio-separator", "--list_models"])
        return

    if args.input is None:
        ap.error("informe o arquivo de áudio ou uma URL (ou use --list-models).")

    token = done_token(args.mode, args.duration)
    base = args.out or OUTPUT_ROOT
    raw = args.input.strip()

    if is_url(raw):
        require_ytdlp()
        title, video_id, _ext = probe_youtube(raw)
        song_dir = song_dir_for_video(base, title, video_id)
        write_source_note(song_dir, video_id, raw, title)
        original = download_audio(raw, song_dir, args.force)
        label = title
    else:
        original = Path(raw).expanduser()
        if not original.exists():
            die(f"arquivo não encontrado: {original}")
        song_dir = base / original.stem
        label = original.name

    song_dir.mkdir(parents=True, exist_ok=True)
    cache = (args.model_cache or default_model_cache()).expanduser()
    print(f"== {label}  |  motor: {args.engine}  |  modo: {args.mode}  |  saída: {song_dir}")

    engine_dirs: list[Path] = []
    if args.engine in ("roformer", "both"):
        engine_dirs.append(song_dir / ROFORMER_DIR)
    if args.engine in ("demucs", "both"):
        engine_dirs.append(song_dir / DEMUCS_DIR)
    # Reabrir um projeto pronto não precisa de ffmpeg. Cortar ou separar precisa.
    need_work = args.force or any(not separation_done(path, token) for path in engine_dirs)
    if need_work:
        require_ffmpeg()

    with tempfile.TemporaryDirectory() as tmp:
        audio = prepare_input(original, args.duration, Path(tmp)) if need_work else original

        if args.engine in ("roformer", "both"):
            print(f"\n[{ROFORMER_DIR}]")
            run_roformer(audio, song_dir / ROFORMER_DIR, args.mode, cache, args.force, token)
        if args.engine in ("demucs", "both"):
            print(f"\n[{DEMUCS_DIR}]")
            run_demucs(audio, song_dir / DEMUCS_DIR, args.device, args.mode, args.force, token)

    stems = rehearsal_stem_dir(song_dir, args.engine)
    rpp = write_reaper_project(song_dir, stems, original) if stems is not None else None
    print(f"\n✓ pronto → {song_dir}")
    if rpp is None:
        print("  sem stems para montar o projeto do Reaper")
        return
    print(f"  projeto → {rpp}")
    print("  Sem baixo entra soando; Baixo e as outras faixas entram mudas.")
    if not args.no_open:
        open_in_reaper(rpp)


if __name__ == "__main__":
    main()
