# stem-extractor

Separa **stems** de uma música e monta um projeto do Reaper para ensaiar.
Motor padrão: **BS-RoFormer-SW**. O Demucs fica opcional
(`--engine demucs|both`) para comparação.

| Motor | Como roda | Stems |
|---|---|---|
| **BS-RoFormer-SW** (padrão) | via [`audio-separator`](https://github.com/nomadkaraoke/python-audio-separator) | 6 stems: bass/drums/vocals/guitar/piano/other |
| **Demucs** (`htdemucs_ft`) | opcional; PyTorch, acelerado por **MPS** no Apple Silicon | 4 stems (bass SDR ~12.0) |

Também gera `no_bass.wav` — a música **sem o contrabaixo**, no mesmo ganho dos
outros stems. A soma pode passar de 0 dBFS; o arquivo guarda esse pico e o
Reaper reproduz sem abaixar o baixo para compensar.

O modo padrão é `full`. O RoFormer já separa os 6 stems numa passada, e o
script grava todos. `--mode bass` grava só `bass.wav` e `no_bass.wav`. No
Demucs, `--mode bass` usa `--two-stems` e separa menos.

> **Limite conhecido (baixo × bumbo):** quando o contrabaixo e o kick ocupam
> as mesmas frequências graves, nenhum modelo separa 100%. Medido aqui, tanto
> o Demucs quanto o BS-RoFormer-SW atribuem ~45% da energia de 60–250 Hz ao
> baixo e ~43% à bateria — então o `no_bass` ainda pode ter grave audível.

## Requisitos

- [`uv`](https://docs.astral.sh/uv/) e `ffmpeg` no PATH.
- [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) no PATH para colar uma URL
  (`brew install yt-dlp`). O download é o melhor áudio do YouTube, sem
  reencodar para MP3.
- O PyTorch ainda não publica wheels para Python 3.14, então o projeto fixa
  **Python 3.12** (`.python-version`); o `uv` baixa essa versão automaticamente.

## Setup

```bash
uv sync          # cria o venv (Python 3.12) e instala as dependências
```

## Uso

```bash
# Arquivo local: separa, grava o projeto e abre o Reaper
uv run stem_extractor.py "examples/minha musica.mp3"

# YouTube: baixa o melhor áudio (sem MP3) e abre o Reaper
uv run stem_extractor.py "https://www.youtube.com/watch?v=..."

# Não abrir o Reaper
uv run stem_extractor.py "examples/minha musica.mp3" --no-open

# Teste rápido: só os primeiros 30s
uv run stem_extractor.py "examples/minha musica.mp3" --duration 30

# Gravar só baixo e no_bass (no Demucs isso também separa menos)
uv run stem_extractor.py "examples/minha musica.mp3" --mode bass

# Refazer uma música que já foi separada
uv run stem_extractor.py "examples/minha musica.mp3" --force

# Comparar com o Demucs
uv run stem_extractor.py "examples/minha musica.mp3" --engine both
uv run stem_extractor.py "examples/minha musica.mp3" --engine demucs --device cpu

# Listar modelos disponíveis
uv run stem_extractor.py --list-models
```

A segunda execução da mesma música reabre o projeto em vez de separar de
novo. `--force` refaz o download e a separação.

> O **primeiro run baixa os pesos** dos modelos (algumas centenas de MB) para
> `~/Library/Caches/audio-separator-models` no macOS. Os seguintes usam esse
> cache, inclusive depois de reiniciar. `--model-cache` troca a pasta.

## Saída

```
output/<musica>/
  rehearsal.rpp
  source.txt                  # só quando a entrada é uma URL (id, url, título)
  original.<ext>              # só quando a entrada é uma URL
  bs_roformer/  bass.wav, no_bass.wav, drums.wav, vocals.wav, guitar.wav, piano.wav, other.wav
  demucs/       bass.wav, no_bass.wav (+ drums/vocals/other no modo full; só com --engine demucs|both)
```

O `rehearsal.rpp` abre com **Sem baixo** soando (o play-along) e **Baixo**
mudo, pronto para o solo. Bateria, guitarra, piano, voz, outros e a mix
original entram mudas. Com `--duration`, o projeto toca só esse trecho
inicial, alinhado com os stems.

## Notas

- O modelo do motor RoFormer fica na constante `ROFORMER_MODEL` em
  `stem_extractor.py`. Use `--list-models` para ver alternativas e troque ali.
- Áudio (`*.mp3`, `*.wav`, ...) e a pasta `output/` são **gitignored** —
  exemplos comerciais e stems gerados ficam só no disco local.
