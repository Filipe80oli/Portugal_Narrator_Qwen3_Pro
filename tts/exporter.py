# tts/exporter.py
# ─── Exportação do audiobook final para M4B via FFmpeg ────────────────────────

import subprocess
import logging
import math
import re
import shutil
import uuid
from pathlib import Path

from core.subprocess_utils import no_window_kwargs
from config.settings import (
    OUTPUT_DIR, TEMP_DIR,
    CINEMA_MUSIC_FADE_S,
    CINEMA_MUSIC_LOOP_XFADE_S,
    CINEMA_MUSIC_DUCK_THRESHOLD, CINEMA_MUSIC_DUCK_RATIO,
    CINEMA_MUSIC_DUCK_ATTACK_MS, CINEMA_MUSIC_DUCK_RELEASE_MS,
    CINEMA_MUSIC_DUCK_PAD_S,
    CINEMA_SFX_FADE_IN_S, CINEMA_SFX_FADE_OUT_S,
)

logger = logging.getLogger(__name__)

# A mixagem Cinema é renderizada em janelas deste tamanho. Um livro de 9 h tem
# ~5600 cues: com uma só passagem a linha de comando do ffmpeg passa dos 32
# mil caracteres que o Windows aceita (WinError 206) e o `amix` somaria
# milhares de entradas em cada amostra. 5 minutos mantém cada passagem rápida
# e as fatias alinham em fronteiras exatas de amostra.
_WINDOW_S = 300.0

_INVALID_WINDOWS_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_filename(name: str, fallback: str = "Audiobook") -> str:
    """Remove caracteres inválidos no Windows e espaços a mais."""
    name = _INVALID_WINDOWS_CHARS.sub("_", (name or "")).strip().strip(".")
    name = re.sub(r'\s+', ' ', name)
    return name[:120] or fallback


def _as_seconds(value, fallback: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(value) or value < 0:
        return fallback
    return value


def _as_db(value, fallback: float) -> float:
    """Aceita dB negativos (ao contrário de _as_seconds)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return fallback
    return value if math.isfinite(value) else fallback


_FFMPEG_FILTER_FILE_OPTION: str | None = None


def _filter_file_option_from_banner(banner: str) -> str:
    """Opção do ffmpeg para ler um filtergraph de um ficheiro.

    O FFmpeg 7.0 trocou `-filter_complex_script` por `-/filter_complex` e o
    FFmpeg 9 removeu a opção antiga ("Unrecognized option"). Versões antigas
    ainda não conhecem a opção nova.
    """
    match = re.search(r"ffmpeg version\s+([^\s]+)", banner or "", re.IGNORECASE)
    token = match.group(1) if match else ""
    # Builds com data (ex.: 2023-06-19-git-...): antes de 2024 eram 6.x.
    dated = re.match(r"(\d{4})-\d{2}-\d{2}", token)
    if dated and int(dated.group(1)) < 2024:
        return "-filter_complex_script"
    # Lançamentos normais e snapshots com prefixo n/N (ex.: n6.1.1).
    release = re.match(r"[nN]?(\d+)(?:\.\d+)?", token)
    if release:
        return "-filter_complex_script" if int(release.group(1)) < 7 else "-/filter_complex"
    return "-/filter_complex"


def _filter_file_option() -> str:
    """Descobre uma vez qual é a opção de ficheiro de filtros do ffmpeg."""
    global _FFMPEG_FILTER_FILE_OPTION
    if _FFMPEG_FILTER_FILE_OPTION:
        return _FFMPEG_FILTER_FILE_OPTION
    banner = ""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True,
            timeout=15, **no_window_kwargs(),
        )
        banner = (result.stdout or "") + "\n" + (result.stderr or "")
    except Exception:
        pass
    _FFMPEG_FILTER_FILE_OPTION = _filter_file_option_from_banner(banner)
    return _FFMPEG_FILTER_FILE_OPTION


def _filter_file_args(script: Path) -> list[str]:
    return [_filter_file_option(), str(script)]


def _run_filter_file_command(make_cmd, script: Path):
    """Corre o ffmpeg com o graph em ficheiro; se a opção for recusada,
    tenta uma vez a outra grafia (versão do ffmpeg mal detetada)."""
    global _FFMPEG_FILTER_FILE_OPTION
    option = _filter_file_option()
    result = subprocess.run(make_cmd(option, script), capture_output=True,
                            **no_window_kwargs())
    err = (getattr(result, "stderr", b"") or b"")
    if isinstance(err, bytes):
        err_text = err.decode("utf-8", errors="replace")
    else:
        err_text = str(err)
    if result.returncode != 0 and "Unrecognized option" in err_text:
        other = ("-filter_complex_script" if option == "-/filter_complex"
                 else "-/filter_complex")
        if other.lstrip("-/") in err_text:
            _FFMPEG_FILTER_FILE_OPTION = other
            result = subprocess.run(make_cmd(other, script), capture_output=True,
                                    **no_window_kwargs())
    return result


def _source_duration(path: str) -> float:
    """Duração do ficheiro de áudio (0.0 se não for medível)."""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.samplerate and info.frames:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    return 0.0


def _fade_bounds(audio, sr: int) -> tuple[int, int]:
    """Onde acabam a fade-in e a fade-out gravadas no próprio ficheiro.

    Olha para o envelope RMS em janelas de 50 ms: o "nível cheio" é o
    percentil 85 e considera-se que a fade acaba na primeira janela que
    chega a metade desse nível. Nunca corta mais de 25% de cada lado — num
    ficheiro sem fades não corta nada.
    """
    import numpy as np

    window = max(1, int(sr * 0.05))
    frames = len(audio) // window
    if frames < 8:
        return 0, len(audio)
    blocks = audio[: frames * window].reshape(frames, window)
    rms = np.sqrt((blocks ** 2).mean(axis=1))
    full = float(np.percentile(rms, 85))
    if full <= 1e-6:
        return 0, len(audio)
    threshold = full * 0.5
    limit = max(1, frames // 4)

    head = 0
    for index in range(min(limit, frames)):
        if rms[index] >= threshold:
            head = index * window
            break

    tail = len(audio)
    for index in range(1, min(limit, frames) + 1):
        if rms[-index] >= threshold:
            tail = len(audio) - (index - 1) * window
            break
    return head, tail


def _music_loop_unit(path: str) -> str:
    """WAV derivado do ficheiro de música, pronto para repetir sem emenda.

    Os ficheiros de música deste projeto trazem as fades gravadas: no
    `peaceful.wav` os extremos estão a ~0,0005 RMS contra 0,17 no meio.
    Repetir o ficheiro tal e qual com `-stream_loop` abria um "suspiro" de
    silêncio em cada volta — e o leito contínuo repete a faixa durante
    minutos. Este derivado corta as duas fades e cose a emenda com um
    crossfade de potência constante (`CINEMA_MUSIC_LOOP_XFADE_S`), pelo que a
    repetição mantém o nível e não estala.

    Fica em cache em `TEMP_DIR/music_loops` e o nome inclui mtime+tamanho
    (substituir o ficheiro gera um derivado novo). Em qualquer falha devolve
    o caminho original: o export segue com o ficheiro cru.
    """
    source = Path(str(path))
    if not source.is_file():
        return str(path)
    try:
        import numpy as np
        import soundfile as sf

        info = sf.info(str(source))
        sr = int(info.samplerate or 0)
        duration = float(info.frames) / sr if sr else 0.0
        if sr <= 0 or duration < 3.0:
            return str(path)
        xfade = min(float(CINEMA_MUSIC_LOOP_XFADE_S), duration / 4.0)
        if xfade < 0.25:
            return str(path)

        try:
            stat = source.stat()
            stamp = f"{stat.st_mtime_ns}_{stat.st_size}"
        except OSError:
            stamp = "0"
        cache_dir = Path(TEMP_DIR) / "music_loops"
        target = cache_dir / (
            f"{safe_filename(source.stem, 'loop')}_{stamp}_"
            f"{int(round(xfade * 1000))}.wav"
        )
        if target.is_file() and target.stat().st_size > 4096:
            return str(target)

        audio, sr = sf.read(str(source), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if len(audio) < sr * 3:
            return str(path)
        head, tail = _fade_bounds(audio, sr)
        core = audio[head:tail]
        frames = int(min(xfade * sr, len(core) / 4.0))
        if frames < sr // 4 or len(core) < sr * 3:
            return str(path)

        ramp = np.linspace(0.0, np.pi / 2.0, frames, dtype=np.float32)
        fade_in = np.sin(ramp) ** 2
        fade_out = np.cos(ramp) ** 2
        # O início do trecho é descartado e a cauda cruza com ele: a repetição
        # do derivado continua a frase em vez de voltar ao silêncio.
        unit = np.concatenate([
            core[frames:len(core) - frames],
            core[len(core) - frames:] * fade_out + core[:frames] * fade_in,
        ])
        if len(unit) < sr:
            return str(path)

        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp.wav")
        sf.write(str(tmp), unit.astype(np.float32), sr, subtype="PCM_16")
        tmp.replace(target)
        logger.debug("Loop de música sem fades: %s", target.name)
        return str(target)
    except Exception as exc:
        logger.debug("Loop de música indisponível para %s: %s", path, exc)
        return str(path)


def _timeline_media(timeline: dict) -> tuple[list[dict], float]:
    """Valida os spans da timeline e devolve os que têm ficheiro local."""
    media = []
    end = 0.0
    for kind in ("music", "sfx"):
        for item in (timeline or {}).get(kind, []) or []:
            if not isinstance(item, dict):
                continue
            path = Path(str(item.get("path") or ""))
            if not path.is_file():
                continue
            start = _as_seconds(item.get("start"))
            duration = _as_seconds(
                item.get("duration"),
                max(0.0, _as_seconds(item.get("end")) - start),
            )
            if duration <= 0.01:
                continue
            # Timelines antigas não traziam fades. Aplicar um fade por
            # omissão evita o clique do corte seco e mantém compatibilidade.
            if kind == "music":
                default_in = default_out = CINEMA_MUSIC_FADE_S
            else:
                default_in, default_out = (CINEMA_SFX_FADE_IN_S,
                                           CINEMA_SFX_FADE_OUT_S)
            media.append({
                "kind": kind,
                "path": str(path),
                "start": start,
                "duration": duration,
                "volume_db": _as_db(item.get("volume_db"), -18.0),
                "fade_in": _as_seconds(item.get("fade_in_s"), default_in),
                "fade_out": _as_seconds(item.get("fade_out_s"), default_out),
                # Ambiências com janela maior do que o próprio ficheiro são
                # repetidas até ao fim (ver cinema.timeline); os impactos nunca
                # pedem mais do que o áudio que existe.
                "loop": bool(item.get("loop")),
            })
            end = max(end, start + duration)
    return media, end


def _fade_chain(fade_in: float, fade_out: float, duration: float,
                curve: str = "hsin") -> str:
    """Filtros afade para uma stream de duração conhecida.

    `hsin` (meia-seno) é uma curva em S: entra e sai sem o "degrau" audível
    da rampa linear. Fades muito curtos (anti-clique) ficam em `tri`, onde a
    forma da curva é irrelevante.
    """
    fade_in = min(max(0.0, fade_in), duration * 0.45)
    fade_out = min(max(0.0, fade_out), duration * 0.45)
    chain = ""
    if fade_in > 0.01:
        chain += f",afade=t=in:st=0:d={fade_in:.3f}:curve={curve}"
    if fade_out > 0.01:
        chain += (
            f",afade=t=out:st={max(0.0, duration - fade_out):.3f}:"
            f"d={fade_out:.3f}:curve={curve}"
        )
    return chain


def _music_groups(music: list[dict]) -> list[list[dict]]:
    """Agrupa spans de música que se sobrepõem.

    Cada grupo é renderizado em série com `acrossfade`, garantindo no máximo
    duas faixas em simultâneo e uma curva de potência constante (sem o vale
    de -3 dB das fades lineares). Grupos diferentes têm silêncio entre si.
    """
    groups: list[list[dict]] = []
    for item in sorted(music, key=lambda m: (m["start"], m["duration"])):
        if groups:
            last = groups[-1][-1]
            if item["start"] < last["start"] + last["duration"] - 0.001:
                groups[-1].append(item)
                continue
        groups.append([item])
    return groups


def _source_chain(item: dict, label: str, with_fades: bool = True) -> str:
    """Cadeia de filtros de uma faixa: recorte, nivelamento e fades."""
    duration = item["duration"]
    chain = (
        f"[{item['_input']}:a]aformat=sample_rates=24000:"
        f"channel_layouts=mono,atrim=start=0:duration={duration:.3f},"
        f"asetpts=PTS-STARTPTS,apad=whole_dur={duration:.3f},"
        f"volume={item['volume_db']:.2f}dB"
    )
    if with_fades:
        longest = max(item["fade_in"], item["fade_out"])
        chain += _fade_chain(
            item["fade_in"], item["fade_out"], duration,
            curve="hsin" if longest >= 0.4 else "tri",
        )
    return chain + f"[{label}]"


def _bed_filter(kind: str, items: list[dict], duration: float,
                window_start: float) -> tuple[list[str], str]:
    """Filtros de uma cama (música ou SFX) para uma janela de tempo.

    As posições dos cues são relativas ao início da janela. Um cue que já
    vinha a tocar antes dela é recortado **depois** de levadas as fades: o
    áudio mantém-se igual ao da janela anterior na zona de sobreposição, pelo
    que a emenda entre janelas não estala nem corta um fade.

    Devolve (`partes de filtro`, etiqueta de saída), sempre com exatamente
    `duration` segundos (com `apad` no fim, para as fatias alinharem).
    """
    parts: list[str] = []
    labels: list[str] = []

    if kind == "music":
        # Música: cada grupo de spans sobrepostos é uma cadeia de acrossfades.
        # As fades do grupo são aplicadas à cadeia inteira (antes do recorte),
        # para nunca nascer uma fade nova no meio da janela.
        for group_index, group in enumerate(_music_groups(items)):
            current = None
            acc_duration = 0.0
            for index, item in enumerate(group):
                label = f"m{group_index}_{index}"
                parts.append(_source_chain(item, label, with_fades=False))
                if current is None:
                    current = label
                    acc_duration = item["duration"]
                    continue
                previous = group[index - 1]
                overlap = (previous["start"] + previous["duration"]
                           - item["start"])
                cross = min(
                    overlap,
                    previous["duration"] * 0.9,
                    item["duration"] * 0.9,
                )
                cross = max(0.02, cross)
                mixed = f"mx{group_index}_{index}"
                parts.append(
                    f"[{current}][{label}]acrossfade=d={cross:.3f}:"
                    f"curve1=qsin:curve2=qsin[{mixed}]"
                )
                current = mixed
                acc_duration += item["duration"] - cross

            first, last = group[0], group[-1]
            label = f"mg{group_index}"
            fades = _fade_chain(first["fade_in"], last["fade_out"], acc_duration)
            if fades:
                parts.append(f"[{current}]{fades.lstrip(',')}[{label}]")
            else:
                parts.append(f"[{current}]anull[{label}]")

            head = max(0.0, window_start - first["start"])
            if head > 0.001:
                trimmed = f"mt{group_index}"
                parts.append(
                    f"[{label}]atrim=start={head:.3f}:"
                    f"duration={max(0.0, acc_duration - head):.3f},"
                    f"asetpts=PTS-STARTPTS[{trimmed}]"
                )
                label = trimmed

            delay_ms = int(round(max(0.0, first["start"] - window_start) * 1000))
            if delay_ms:
                delayed = f"md{group_index}"
                parts.append(f"[{label}]adelay={delay_ms}:all=1[{delayed}]")
                label = delayed
            labels.append(f"[{label}]")
    else:
        for index, item in enumerate(items):
            label = f"s{index}"
            parts.append(_source_chain(item, label))

            head = max(0.0, window_start - item["start"])
            if head > 0.001:
                trimmed = f"st{index}"
                parts.append(
                    f"[{label}]atrim=start={head:.3f}:"
                    f"duration={max(0.0, item['duration'] - head):.3f},"
                    f"asetpts=PTS-STARTPTS[{trimmed}]"
                )
                label = trimmed

            delay_ms = int(round(max(0.0, item["start"] - window_start) * 1000))
            if delay_ms:
                delayed = f"sd{index}"
                parts.append(f"[{label}]adelay={delay_ms}:all=1[{delayed}]")
                label = delayed
            labels.append(f"[{label}]")

    if not labels:
        # Janela sem cues: silêncio do tamanho certo, para a concatenação das
        # fatias não desalinhar a linha temporal.
        parts.append(
            f"anullsrc=r=24000:cl=mono:d={duration:.3f},"
            f"asetpts=PTS-STARTPTS[out]"
        )
        return parts, "out"

    if len(labels) == 1:
        parts.append(f"{labels[0]}anull[bed]")
    else:
        parts.append(
            f"{''.join(labels)}amix=inputs={len(labels)}:"
            f"duration=longest:normalize=0[bed]"
        )
    parts.append(
        f"[bed]atrim=start=0:duration={duration:.3f},"
        f"apad=whole_dur={duration:.3f},asetpts=PTS-STARTPTS[out]"
    )
    return parts, "out"


def _bed_inputs(items: list[dict], cache: dict[str, float] | None = None) -> list[str]:
    """Argumentos `-i` de uma cama; define `_input` em cada item."""
    cmd: list[str] = []
    cache = cache if cache is not None else {}
    for index, item in enumerate(items):
        item["_input"] = index
        loops = item["kind"] == "music" or item.get("loop")
        source = item["path"]
        if item["kind"] == "music":
            # Só quando a janela é maior do que a faixa é que há emenda de
            # loop para coser; abaixo disso toca-se o ficheiro original.
            if source not in cache:
                cache[source] = _source_duration(source)
            file_seconds = cache[source]
            if file_seconds > 0 and item["duration"] > file_seconds + 0.05:
                source = _music_loop_unit(source)
        if loops:
            cmd.extend(['-stream_loop', '-1', '-t',
                        f'{item["duration"] + 0.05:.3f}', '-i', source])
        else:
            cmd.extend(['-t', f'{item["duration"] + 0.05:.3f}', '-i', source])
    return cmd


def _render_bed(kind: str, items: list[dict], duration: float,
                window_start: float, out_path: Path, log,
                cache: dict[str, float] | None = None) -> bool:
    """Renderiza uma cama (música ou SFX) de uma janela para WAV PCM."""
    cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error']
    cmd.extend(_bed_inputs(items, cache))
    parts, label = _bed_filter(kind, items, duration, window_start)

    script = Path(out_path).with_suffix(".filter.txt")
    try:
        script.write_text(";".join(parts), encoding="utf-8")

        def make_cmd(option, script_path):
            return cmd + [
                option, str(script_path),
                '-map', f'[{label}]',
                '-c:a', 'pcm_s16le', '-ar', '24000', '-ac', '1',
                str(out_path),
            ]

        result = _run_filter_file_command(make_cmd, script)
        if result.returncode != 0:
            err = result.stderr.decode(errors='replace')
            log(f"❌ ffmpeg ({kind}, janela em {window_start:.0f}s): "
                f"{err[-300:]}")
            return False
        return True
    finally:
        try:
            script.unlink(missing_ok=True)
        except OSError:
            pass


def _window_plan(media: list[dict], total_seconds: float) -> list[tuple]:
    """Divide a linha temporal em janelas e escolhe os cues de cada uma.

    As fronteiras são índices exatos de amostra (24 kHz), para as fatias
    concatenadas não acumularem desvio em relação à voz. Um cue entra na
    janela se tiver áudio dentro dela; quem atravessa a fronteira é recortado
    em `_bed_filter`, com as fades já aplicadas.
    """
    sr = 24000
    total_samples = max(1, int(round(float(total_seconds) * sr)))
    step = max(sr, int(round(_WINDOW_S * sr)))
    bounds = list(range(0, total_samples, step)) + [total_samples]
    plan = []
    for index in range(len(bounds) - 1):
        t0 = bounds[index] / sr
        t1 = bounds[index + 1] / sr
        selected = {
            kind: [
                item for item in media
                if item["kind"] == kind
                and item["start"] < t1
                and item["start"] + item["duration"] > t0
            ]
            for kind in ("music", "sfx")
        }
        plan.append((t0, t1, selected))
    return plan


def _render_timeline_beds(media: list[dict], total_seconds: float, log) -> dict | None:
    """Renderiza música e SFX em janelas e devolve as fatias a concatenar.

    O Windows recusa linhas de comando acima de ~32 mil caracteres
    (WinError 206) e um `amix` com milhares de entradas soma cada amostra
    milhares de vezes: um livro de 9 h chega a ~5600 cues. Por isso a matriz
    temporal é renderizada em janelas de ``_WINDOW_S`` segundos — cada
    passagem só leva os cues que tocam nessa janela.
    """
    plan = _window_plan(media, total_seconds)
    kinds = [kind for kind in ("music", "sfx")
             if any(item["kind"] == kind for item in media)]
    if not kinds:
        return None
    sr = 24000
    step = max(sr, int(round(_WINDOW_S * sr)))

    root = Path(TEMP_DIR) / f"cinema_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    slices: dict[str, list[Path]] = {kind: [] for kind in kinds}
    cache: dict[str, float] = {}
    report = max(1, len(plan) // 10)

    log(f"🎚️ Mixagem em {len(plan)} janela(s) de {step / sr / 60:.0f} min "
        f"({total_seconds / 3600:.1f} h).")
    try:
        for index, (t0, t1, selected_by_kind) in enumerate(plan, start=1):
            span = t1 - t0
            for kind in kinds:
                selected = selected_by_kind[kind]
                out = root / f"{kind}_{index:04d}.wav"
                if not _render_bed(kind, selected, span, t0, out, log, cache):
                    shutil.rmtree(root, ignore_errors=True)
                    return None
                slices[kind].append(out)
            if index == 1 or index == len(plan) or index % report == 0:
                log(f"   🎚️ {index}/{len(plan)} janelas")
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    return {"dir": root, "slices": slices}


def _master_filter(total_seconds: float, has_music: bool,
                   has_sfx: bool) -> tuple[list[str], str]:
    """Graph final: voz, música abaixada (sidechain) e SFX, num só ficheiro.

    A compressão lateral e o limitador correm aqui, uma única vez sobre o
    áudio completo. Nas janelas seriam reiniciados a cada emenda — e um ganho
    que salta a meio de uma frase ouve-se como um estalo.
    """
    parts: list[str] = []
    if has_music:
        parts.append(
            "[0:a]aformat=sample_rates=24000:channel_layouts=mono,"
            "asplit=2[voice][sc]"
        )
    else:
        parts.append(
            "[0:a]aformat=sample_rates=24000:channel_layouts=mono[voice]"
        )

    index = 1
    music_index = None
    sfx_index = None
    if has_music:
        music_index = index
        pad = total_seconds + CINEMA_MUSIC_DUCK_PAD_S
        # A música é prolongada com silêncio até ao mesmo `pad` do sidechain
        # (ver `CINEMA_MUSIC_DUCK_PAD_S`): com a música no comprimento exato
        # da voz e o sidechain 0,5 s mais longo, o `sidechaincompress` cortava
        # o fim (silêncio nos últimos ~1 s) de forma intermitente. O `atrim`
        # do `[ducked]` repõe a duração exata da voz sem tocar na voz/SFX.
        parts.append(
            f"[{index}:a]aformat=sample_rates=24000:channel_layouts=mono,"
            f"apad=whole_dur={pad:.3f}[music]"
        )
        index += 1
    if has_sfx:
        sfx_index = index
        parts.append(
            f"[{index}:a]aformat=sample_rates=24000:channel_layouts=mono[sfx]"
        )

    labels = ["[voice]"]
    if music_index is not None:
        parts.append(f"[sc]apad=whole_dur={pad:.3f}[scp]")
        parts.append(
            f"[music][scp]sidechaincompress="
            f"threshold={CINEMA_MUSIC_DUCK_THRESHOLD}:"
            f"ratio={CINEMA_MUSIC_DUCK_RATIO}:"
            f"attack={CINEMA_MUSIC_DUCK_ATTACK_MS}:"
            f"release={CINEMA_MUSIC_DUCK_RELEASE_MS}:makeup=1,"
            f"atrim=duration={total_seconds:.6f}[ducked]"
        )
        labels.append("[ducked]")
    if sfx_index is not None:
        labels.append("[sfx]")

    parts.append(
        f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:"
        f"dropout_transition=2:normalize=0,"
        f"alimiter=limit=0.95:level=false[out]"
    )
    return parts, "out"


def _write_chapters(path: Path, chapters: list[dict]) -> bool:
    """Escreve um ficheiro FFmetadata com a lista de capítulos."""
    lines = [";FFMETADATA1"]
    for chapter in chapters or []:
        start = int(round(float(chapter.get("start") or 0.0) * 1000))
        end = int(round(float(chapter.get("end") or 0.0) * 1000))
        if end <= start:
            continue
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start}",
            f"END={end}",
            f"title={_ffmeta_escape(chapter.get('title'))}",
        ])
    if len(lines) == 1:
        return False
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _ffmeta_escape(value) -> str:
    """Escapa um título para o formato FFmetadata (uma linha só)."""
    text = " ".join(str(value or "").split())
    for char in ("\\", "=", ";", "#"):
        text = text.replace(char, "\\" + char)
    return text


def _create_m4b_with_timeline(files: list, timeline: dict, list_file: Path,
                              output: str, title: str, author: str,
                              cover_path: str, log,
                              chapter_file: Path | None = None) -> bool:
    """Renderiza voz + música + SFX em janelas e junta tudo num M4B."""
    media, media_end = _timeline_media(timeline)
    if not media:
        log("⚠️ Timeline sem ficheiros de áudio resolvidos — a exportar só voz.")
        return False

    voice_seconds = _as_seconds((timeline or {}).get("total_seconds"))
    if voice_seconds <= 0:
        voice_seconds = max(0.0, media_end)
    if voice_seconds <= 0:
        return False

    beds = _render_timeline_beds(media, voice_seconds, log)
    if not beds:
        return False

    root: Path = beds["dir"]
    try:
        lengths = {kind: len(paths) for kind, paths in beds["slices"].items()}
        lists: dict[str, Path] = {}
        for kind, paths in beds["slices"].items():
            path = root / f"{kind}_concat.txt"
            with open(path, "w", encoding="utf-8") as fh:
                for slice_path in paths:
                    fh.write(f"file '{Path(slice_path).resolve().as_posix()}'\n")
            lists[kind] = path

        cmd = ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
               '-f', 'concat', '-safe', '0', '-i', str(list_file)]
        for kind in ("music", "sfx"):
            if kind in lists:
                cmd.extend(['-f', 'concat', '-safe', '0', '-i', str(lists[kind])])

        cover_index = None
        if cover_path:
            cover_index = 1 + len(lists)
            cmd.extend(['-i', cover_path])
        chapter_index = None
        if chapter_file:
            chapter_index = 1 + len(lists) + (1 if cover_path else 0)
            cmd.extend(['-i', str(chapter_file)])

        parts, out_label = _master_filter(
            voice_seconds, "music" in lists, "sfx" in lists
        )
        filter_file = root / "master.txt"
        filter_file.write_text(";".join(parts), encoding="utf-8")
        tail = ['-map', f'[{out_label}]']
        if chapter_index is not None:
            tail.extend(['-map_metadata', str(chapter_index)])
        if cover_index is not None:
            tail.extend([
                '-map', f'{cover_index}:v',
                '-c:v', 'mjpeg',
                '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                '-disposition:v:0', 'attached_pic',
            ])
        tail.extend([
            '-c:a', 'aac', '-b:a', '96k', '-ar', '24000',
            '-metadata', f'title={title}',
            '-metadata', f'artist={author}',
            '-movflags', '+faststart',
            output,
        ])

        def make_cmd(option, script_path):
            return cmd + [option, str(script_path)] + tail

        result = _run_filter_file_command(make_cmd, filter_file)
        if result.returncode != 0:
            err = result.stderr.decode(errors='replace')
            log(f"❌ ffmpeg (mixagem): {err[-400:]}")
            return False

        log(f"✨ CONCLUÍDO (cinema): {output} "
            f"[{sum(lengths.values())} fatias]")
        return True
    finally:
        shutil.rmtree(root, ignore_errors=True)


def create_m4b(files: list, title: str, author: str,
               cover_path: str = "", log_fn=None,
               timeline: dict | None = None,
               segments: list | None = None,
               book_file: str = "",
               chapter_titles: list | None = None) -> bool:
    """
    Concatena os ficheiros WAV e exporta como .m4b com metadados.

    Se `timeline` for indicada, a voz é acompanhada por música contínua e SFX
    (misturados em janelas, `_render_timeline_beds`); caso contrário mantém o
    caminho rápido só-voz. `chapter_titles` são os títulos corrigidos pelo
    utilizador (aplicados por posição aos capítulos calculados).
    Retorna True em sucesso, False em falha.
    """
    log = log_fn or logger.info
    log("📦 A criar M4B final...")

    list_file = OUTPUT_DIR / f"concat_list_{uuid.uuid4().hex[:8]}.txt"
    output = str(OUTPUT_DIR / f"{safe_filename(title)}.m4b")
    chapter_file = None

    try:
        with open(list_file, "w", encoding="utf-8") as f:
            for fp in files:
                # O formato do concat demuxer usa aspas simples como delimitador;
                # um apóstrofo no caminho (ex: "Uma tragédia d'America") fechava
                # a string e o ffmpeg falhava. A convenção oficial é escapar
                # com '\'' (fecha, escapa, reabre).
                posix = Path(fp).resolve().as_posix().replace("'", "'\\''")
                f.write(f"file '{posix}'\n")

        # Capítulos: limites do índice do livro, instantes da timeline; sem
        # índice, os cabeçalhos narrados servem de limite. Se faltar qualquer
        # peça (livro movido, análise antiga) o M4B sai na mesma — só sem
        # capítulos.
        if timeline and segments:
            try:
                from core.book_chapters import apply_titles, chapter_marks
                chapters = chapter_marks(timeline, segments, book_file)
                if chapter_titles and len(chapters) != len(chapter_titles):
                    # A lista guardada foi feita sobre outra divisão (livro
                    # editado, índice mudado): aplicar por posição trocava os
                    # nomes de sítio, por isso é ignorada — e dito no registo.
                    log(
                        f"⚠️ Títulos corrigidos ignorados: o livro tem "
                        f"{len(chapters)} capítulos e a lista guardada "
                        f"{len(chapter_titles)}."
                    )
                chapters = apply_titles(chapters, chapter_titles)
            except Exception as exc:                             # noqa: BLE001
                logger.warning("Capítulos ignorados: %s", exc)
                chapters = []
            if chapters:
                candidate = OUTPUT_DIR / f"chapters_{uuid.uuid4().hex[:8]}.txt"
                if _write_chapters(candidate, chapters):
                    chapter_file = candidate
                    log(f"🔖 {len(chapters)} capítulos no M4B.")

        if timeline and (timeline.get("music") or timeline.get("sfx")):
            mixed = False
            try:
                mixed = _create_m4b_with_timeline(
                    files, timeline, list_file, output, title, author,
                    cover_path, log, chapter_file=chapter_file,
                )
            except Exception as exc:                                 # noqa: BLE001
                # Sem este `except` uma falha de sistema (ex.: WinError 206
                # por linha de comando longa) abortava a exportação toda — o
                # livro ficava sem M4B em vez de cair para só-voz.
                logger.warning("Mixagem Cinema falhou: %s", exc)
                log(f"❌ Erro na mixagem Cinema: {exc}")
            if mixed:
                return True
            log("⚠️ Mixagem Cinema falhou; a exportar apenas a voz.")

        cmd = ['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', str(list_file)]

        # Todos os `-i` antes das opções de saída: um `-map` a anteceder o
        # input seguinte fazia o ffmpeg ler as opções dele como input options
        # e recusar o ficheiro de capítulos ("Error parsing options for input
        # file").
        cover_index = None
        chapter_index = None
        next_input = 1
        if cover_path:
            cover_index = next_input
            next_input += 1
            cmd.extend(['-i', cover_path])
        if chapter_file:
            chapter_index = next_input
            cmd.extend(['-i', str(chapter_file)])

        if cover_index is not None:
            cmd.extend([
                '-map', '0:a', '-map', f'{cover_index}:v',
                '-c:v', 'mjpeg',
                '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                '-disposition:v:0', 'attached_pic'
            ])
        else:
            cmd.extend(['-map', '0:a'])

        if chapter_index is not None:
            cmd.extend(['-map_metadata', str(chapter_index)])

        cmd.extend([
            '-c:a', 'aac', '-b:a', '96k', '-ar', '24000',
            '-metadata', f'title={title}',
            '-metadata', f'artist={author}',
            '-movflags', '+faststart',
            output
        ])

        result = subprocess.run(cmd, capture_output=True, **no_window_kwargs())
        if result.returncode != 0:
            err = result.stderr.decode(errors='replace')
            log(f"❌ ffmpeg: {err[-200:]}")
            return False

        log(f"✨ CONCLUÍDO: {output}")
        return True

    except Exception as e:
        log(f"❌ Erro M4B: {e}")
        return False
    finally:
        if list_file.exists():
            list_file.unlink()
        if chapter_file is not None:
            try:
                chapter_file.unlink(missing_ok=True)
            except OSError:
                pass
