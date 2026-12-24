#!/usr/bin/env python3
# tools/pt_pt_referencia.py
# ─── Instala a referência de sotaque PT-PT usada na clonagem ──────────────────
#
# O Qwen3-TTS e o XTTS herdam o sotaque da referência de áudio (o Qwen ignora o
# `instruct` em modo de clonagem). Sem uma referência portuguesa, as vozes saem
# do Brasil — foi o que se ouviu. Esta ferramenta põe uma referência em
# `voices/_ptpt/referencia.wav`, que é onde `config/settings.py` a procura.
#
#   python tools/pt_pt_referencia.py --listar
#   python tools/pt_pt_referencia.py --voz-windows "Microsoft Raquel Native"
#   python tools/pt_pt_referencia.py --wav minha_gravacao.wav
#
# A gravação própria é sempre melhor: dá o timbre e o sotaque de quem falou. As
# vozes do Windows servem para desbloquear (o timbre é sintético, o sotaque é
# europeu).

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import settings  # noqa: E402

# ~12 s de fala, com sons que só existem no português de Portugal (vogais
# fechadas, "estou a" em vez do gerúndio) — quanto mais perto do texto real do
# audiobook, melhor a clonagem.
TEXTO_REFERENCIA = (
    "Bom dia. Esta é a voz que vai narrar a história, em português de Portugal. "
    "Falo devagar e com clareza, sem pressa, para que cada palavra fique bem "
    "marcada: o sotaque é de Lisboa, no continente. "
    "Um, dois, três, quatro, cinco, seis, sete, oito, nove, dez."
)

# Tamanho mínimo para servir de âncora: o validador da app exige ~6 s de fala
# para o texto da âncora, e menos do que isso faz a âncora ser rejeitada.
MIN_DURACAO_S = 7.0
MAX_DURACAO_S = 40.0

# Vozes pt-PT que aparecem nas instalações do Windows. O género importa: a
# clonagem ignora a descrição, por isso uma referência feminina dá narradora
# feminina mesmo que o elenco diga "Voz masculina".
_VOZES_POR_GENERO = {
    "masculino": ("duarte", "joaquim", "henrique", "miguel"),
    "feminino": ("raquel", "helia", "héllia", "salome", "salomé", "fernanda"),
}


def _escolher_vozes(vozes: list[str], genero: str) -> list[str]:
    """Vozes do género pedido, primeiro as que funcionam offline.

    As vozes "... Online" são do Azure: sem rede a síntese devolve um ficheiro
    vazio (foi o que aconteceu com a «Microsoft Duarte Online»). Ficam por
    isso no fim da lista.
    """
    pistas = _VOZES_POR_GENERO.get((genero or "").strip().lower(), ())
    candidatas = [v for v in vozes
                  if any(pista in v.lower() for pista in pistas)]
    candidatas.sort(key=lambda v: ("online" in v.lower(), v))
    return candidatas


def _destino() -> Path:
    return Path(settings.PT_PT_REFERENCE_WAV)


def listar_vozes() -> list[str]:
    """Vozes pt-PT instaladas no Windows (System.Speech)."""
    script = (
        "Add-Type -AssemblyName System.Speech; "
        "(New-Object System.Speech.Synthesis.SpeechSynthesizer)"
        ".GetInstalledVoices() | Where-Object { "
        "$_.VoiceInfo.Culture.Name -eq 'pt-PT' } | ForEach-Object { "
        "$_.VoiceInfo.Name }"
    )
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=60,
        )
    except Exception as exc:
        print(f"⚠️ Não foi possível consultar as vozes do Windows: {exc}")
        return []
    return [line.strip() for line in (out.stdout or "").splitlines() if line.strip()]


def sintetizar_windows(voz: str, destino: Path, texto: str = TEXTO_REFERENCIA) -> bool:
    """Gera o WAV com uma voz pt-PT do Windows."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    script = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {{ $s.SelectVoice('{voz}') }} catch {{ Write-Error "voz não encontrada"; exit 2 }}
$s.Rate = -1
$s.SetOutputToWaveFile('{destino}')
$s.Speak(@"
{texto}
"@)
$s.Dispose()
Write-Output "ok"
"""
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False,
                                     encoding="utf-8") as fh:
        fh.write(script)
        caminho = fh.name
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-File", caminho],
            capture_output=True, text=True, timeout=300,
        )
    finally:
        Path(caminho).unlink(missing_ok=True)
    if "ok" not in (out.stdout or "").lower():
        print("❌ A síntese falhou:")
        print((out.stderr or out.stdout or "").strip()[-400:])
        return False
    return True


def normalizar(origem: Path, destino: Path) -> bool:
    """Converte para WAV mono 24 kHz a um nível previsível."""
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(origem),
        "-ac", "1", "-ar", "24000",
        "-af", "highpass=f=70,loudnorm=I=-19:TP=-2:LRA=11",
        "-c:a", "pcm_s16le", str(destino),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True, timeout=300)
    except subprocess.CalledProcessError as exc:
        print("❌ ffmpeg falhou:",
              (exc.stderr or b"").decode(errors="replace")[-300:])
        return False
    return destino.is_file() and destino.stat().st_size > 4096


def medir(caminho: Path) -> tuple[float, float]:
    """(duração, rms) do WAV."""
    import soundfile as sf
    audio, sr = sf.read(str(caminho), dtype="float32", always_2d=False)
    if getattr(audio, "ndim", 1) > 1:
        audio = audio.mean(axis=1)
    n = len(audio)
    if not n:
        return 0.0, 0.0
    rms = float((audio.astype("float64") ** 2).mean() ** 0.5)
    return n / float(sr), rms


def instalar(origem: Path | None, voz_windows: str | None,
             genero: str = "masculino") -> int:
    destino = _destino()
    tmp = destino.with_suffix(".tmp.wav")
    destino.parent.mkdir(parents=True, exist_ok=True)

    if origem is not None:
        if not origem.is_file():
            print(f"❌ Ficheiro não encontrado: {origem}")
            return 2
        print(f"🎙️  A instalar {origem} como referência PT-PT…")
        if not normalizar(origem, tmp):
            return 1
    else:
        if voz_windows:
            candidatas = [voz_windows]
        else:
            vozes = listar_vozes()
            if not vozes:
                print("❌ Não há vozes pt-PT instaladas no Windows. "
                      "Usa --wav com uma gravação tua.")
                return 2
            genero_pistas = _escolher_vozes(vozes, genero)
            candidatas = genero_pistas + [v for v in vozes
                                          if v not in genero_pistas]
        # Tenta por ordem: uma voz só de rede falha, a seguinte pode servir.
        for voz in candidatas:
            print(f"🔊 A sintetizar a referência com «{voz}»…")
            if sintetizar_windows(voz, tmp):
                break
        else:
            print("❌ Nenhuma voz pt-PT conseguiu sintetizar. "
                  "Usa --wav com uma gravação tua.")
            return 1
        normalizado = tmp.with_suffix(".norm.wav")
        if not normalizar(tmp, normalizado):
            return 1
        # O normalizado passa a ser o candidato a instalar.
        normalizado.replace(tmp)
        origem = tmp

    try:
        duracao, rms = medir(tmp)
    except Exception as exc:
        print(f"❌ Não foi possível ler o áudio gerado: {exc}")
        tmp.unlink(missing_ok=True)
        return 1
    if duracao < MIN_DURACAO_S:
        print(f"❌ Só {duracao:.1f}s de áudio; a referência precisa de "
              f"{MIN_DURACAO_S:.0f}s ou mais.")
        tmp.unlink(missing_ok=True)
        return 1
    if duracao > MAX_DURACAO_S:
        print(f"⚠️  {duracao:.0f}s é longo para referência (bom: 8-20s); "
              "a clonagem usa a totalidade.")
    if rms < 0.005:
        print(f"❌ Áudio quase em silêncio (rms={rms:.4f}).")
        tmp.unlink(missing_ok=True)
        return 1

    destino.unlink(missing_ok=True)
    tmp.replace(destino)
    print(f"✅ Referência PT-PT instalada: {destino} "
          f"({duracao:.1f}s, rms={rms:.4f})")
    print("   As vozes passam a ser clonadas dela (narrador tal e qual, "
          "personagens com deslocamento de pitch).")
    print("   Para ouvir a diferença, regera um capítulo — o cache dos "
          "segmentos antigos é invalidado automaticamente.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Instala a referência de sotaque PT-PT usada na clonagem."
    )
    parser.add_argument("--wav", type=Path,
                        help="gravação própria (recomendado)")
    parser.add_argument("--voz-windows", nargs="?", const="", default=None,
                        help="usa uma voz pt-PT instalada no Windows "
                             "(sem nome: a primeira do género pedido)")
    parser.add_argument("--genero", choices=("masculino", "feminino"),
                        default="masculino",
                        help="género da voz a escolher quando não se indica o "
                             "nome (omissão: masculino, o narrador padrão)")
    parser.add_argument("--listar", action="store_true",
                        help="lista as vozes pt-PT do Windows e sai")
    args = parser.parse_args(argv)

    if args.listar:
        vozes = listar_vozes()
        if not vozes:
            print("Nenhuma voz pt-PT instalada no Windows.")
            return 1
        print("Vozes pt-PT instaladas:")
        for nome in vozes:
            print("  •", nome)
        return 0

    if args.wav and args.voz_windows is not None:
        parser.error("escolhe --wav ou --voz-windows, não os dois")
    if not args.wav and args.voz_windows is None:
        parser.error("indica --wav (gravação) ou --voz-windows (voz do Windows)")

    return instalar(args.wav, args.voz_windows or None, args.genero)


if __name__ == "__main__":
    raise SystemExit(main())
