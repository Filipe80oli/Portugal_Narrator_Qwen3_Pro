#!/usr/bin/env python3
# installer/build_installer.py
# ─── Constrói o instalador Windows (Inno Setup) do Portugal Narrator Pro ─────
#
# O instalador é autónomo: leva um Python 3.12 embutido com todas as
# dependências já instaladas, os sons e o código da app. Os pesos do Qwen3-TTS
# e do XTTS-v2 são descarregados pela própria app quando faltarem.
#
# Uso:
#     python installer/build_installer.py            # build completo
#     python installer/build_installer.py --só-iss   # só recompilar o .exe
#     python installer/build_installer.py --limpar   # apagar artefactos
#
# Requisitos de build: Windows x64, Inno Setup 6/7, internet (~4 GB de wheelhouse).
# O resultado fica em installer/dist/PortugalNarratorPro_Setup_<versão>.exe
#
# Cada fase é retomável: se o runtime já tem as dependências, é reutilizado.

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# A consola do Windows usa cp1252 por omissão e o log tem caracteres como "→",
# "❌" e "…": sem isto o build rebenta no fim com UnicodeEncodeError.
for _fluxo in (sys.stdout, sys.stderr):
    if hasattr(_fluxo, "reconfigure"):
        try:
            _fluxo.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
BUILD = HERE / "build"
DOWNLOADS = BUILD / "downloads"
RUNTIME = BUILD / "runtime"
STAGE = BUILD / "stage"
DIST = HERE / "dist"
LOG_DIR = BUILD / "logs"

APP_NAME = "Portugal Narrator Pro"
APP_VERSION = "1.2.7"
APP_ID = "{{8F2C1B54-6E1D-4E2A-9C3B-7D5A1B0C9E44}"

PY_VERSION = "3.12.10"
PY_URL = (
    f"https://www.python.org/ftp/python/{PY_VERSION}/"
    f"python-{PY_VERSION}-embed-amd64.zip"
)
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"
# Versões testadas no ambiente de desenvolvimento (RTX 3090, CUDA 12.1).
TORCH_PKGS = [
    "torch==2.5.1+cu121",
    "torchaudio==2.5.1+cu121",
    "torchvision==0.20.1+cu121",
]
FFMPEG_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"

# O que vai para dentro do instalador.
INCLUDE_DIRS = [
    "cinema",
    "config",
    "core",
    "docs",
    "tools",
    "tts",
    "ui",
    "sounds",
]
INCLUDE_FILES = [
    "LICENSE",
    "main.py",
    "main_tk.py",
    "README_AUDITORIA_GEMINI.md",
    "README_MOTORES_TTS.md",
    "README_PAUSAS.md",
    "README_SONS.md",
    "README_VOLUMES.md",
    "README_VOZES_BANCO.md",
    "REGRESSAO_REPO.md",
    "RELATORIO_BATCH_SONS.md",
    "RELATORIO_CINEMA_TESTE.md",
    "REVISAO_TECNICA.md",
    "requirements.txt",
]
EXCLUDE_DIRS = ["__pycache__", ".pytest_cache", ".git", ".vscode"]
EXCLUDE_FILES = [
    "*.pyc",
    "*.pyo",
    "*.bak",
    "*.bak.*",
    "*.tmp",
    "*.log",
    "*.m4b",
    "*.m4a",
    "*.cinema.json",
    "*.analysis.json",
    "user_settings.json",
    "recent_dirs.json",
    "desktop.ini",
    "Thumbs.db",
]

LAUNCHER = "Portugal Narrator Pro.exe"
LAUNCHER_CONSOLA = "Portugal Narrator Pro (consola).exe"


# ─── Utilidades ──────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fail(msg: str) -> None:
    print(f"\n❌ {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def run(cmd, *, cwd=None, check=True, log_name=None, env=None):
    """Executa um comando mostrando o fim da saída; guarda o log completo."""
    log("$ " + " ".join(str(c) for c in cmd))
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    full_log = None
    if log_name:
        full_log = LOG_DIR / f"{log_name}.log"
        full_log.unlink(missing_ok=True)
    fmt = subprocess.list2cmdline([str(c) for c in cmd])
    if full_log:
        with full_log.open("w", encoding="utf-8", errors="replace") as fh:
            fh.write(fmt + "\n\n")
            fh.flush()
            proc = subprocess.Popen(
                [str(c) for c in cmd], cwd=cwd, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            )
            assert proc.stdout is not None
            tail: list[str] = []
            for line in proc.stdout:
                fh.write(line)
                tail.append(line.rstrip())
                del tail[:-40]
                print("   " + line.rstrip(), flush=True)
            code = proc.wait()
    else:
        code = subprocess.call([str(c) for c in cmd], cwd=cwd, env=env)
    if check and code != 0:
        fail(f"comando falhou (código {code}): {fmt}"
             + (f"\n   ver {full_log}" if full_log else ""))
    return code


def download(url: str, dest: Path) -> Path:
    """Descarrega para dest, retomando transferências interrompidas."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log(f"já existe: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 6):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("ab") as out:
                if have and resp.status != 206:
                    # O servidor ignorou o Range: recomeçar do zero.
                    out.close()
                    tmp.write_bytes(b"")
                    out = tmp.open("ab")
                    have = 0
                total = int(resp.headers.get("Content-Length") or 0) + have
                done = have
                last = 0.0
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if now - last > 1.0:
                        if total:
                            print(f"   {dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB "
                                  f"({100 * done / total:.0f}%)", flush=True)
                        else:
                            print(f"   {dest.name}: {done / 1e6:.0f} MB", flush=True)
                        last = now
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            log(f"tentativa {attempt} falhou: {exc}")
            time.sleep(2 * attempt)
            continue
        tmp.replace(dest)
        log(f"descarregado: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    fail(f"não foi possível descarregar {url}")


def robocopy(src: Path, dst: Path, extra: list[str]) -> None:
    """Copia com robocopy (rápido em árvores grandes); 0-7 são sucesso."""
    dst.mkdir(parents=True, exist_ok=True)
    cmd = ["robocopy", str(src), str(dst), "/E", "/NFL", "/NDL", "/NJH",
           "/NJS", "/NP", "/R:2", "/W:2", *extra]
    code = subprocess.call(cmd, stdout=subprocess.DEVNULL)
    if code > 7:
        fail(f"robocopy falhou ({code}): {src} -> {dst}")


def find_iscc() -> Path:
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 7" / "ISCC.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe",
        Path(r"C:\Program Files (x86)\Inno Setup 7\ISCC.exe"),
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which("iscc")
    if found:
        return Path(found)
    fail("Inno Setup não encontrado (instala o Inno Setup 6 ou 7).")


# ─── Fases ───────────────────────────────────────────────────────────────────

def _prefixo_python312() -> Path | None:
    """Prefixo do CPython 3.12 completo instalado na máquina (py -3.12)."""
    try:
        saida = subprocess.run(
            ["py", "-3.12", "-c", "import sys; print(sys.prefix)"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    prefixo = Path(saida.stdout.strip())
    return prefixo if (prefixo / "DLLs" / "_tkinter.pyd").exists() else None


def copiar_msvc() -> None:
    """Leva as DLLs do runtime MSVC para o Python embutido.

    O embeddable só traz vcruntime140(.1).dll; o torch (c10, torch_cpu,
    torch_cuda, fbgemm, cupti64) importa MSVCP140.dll do sistema. Num Windows
    sem o VC++ 2015-2022 Redistributable instalado, o `import torch` falha com
    "DLL load failed" e a app não arranca. Estas DLLs são redistribuíveis.
    """
    sistema = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
    nomes = (
        "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
        "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll",
        "concrt140.dll", "vcomp140.dll",
    )
    copiadas = 0
    for nome in nomes:
        origem = sistema / nome
        if origem.is_file():
            shutil.copy2(origem, RUNTIME / nome)
            copiadas += 1
    if not (RUNTIME / "msvcp140.dll").exists():
        fail("msvcp140.dll não encontrada em System32 — instala o VC++ "
             "2015-2022 Redistributable (x64) nesta máquina de build.")
    log(f"runtime MSVC: {copiadas} DLLs do sistema")


def copiar_tkinter() -> None:
    """Acrescenta Tcl/Tk ao Python embutido (o embeddable não traz tkinter).

    O ui/app.py importa tkinter no topo e é de lá que sai o AudiobookController
    usado pela GUI Qt: sem tkinter a app instalada morria no arranque sem
    mostrar nada. A origem é o Python 3.12 completo da máquina de build.
    """
    if (RUNTIME / "_tkinter.pyd").exists():
        log("Tcl/Tk já presente no runtime")
        return

    prefixo = _prefixo_python312()
    if prefixo is None:
        fail("tkinter em falta: instala o Python 3.12 completo (py -3.12) com "
             "Tcl/Tk — sem ele a GUI instalada não arranca.")

    # O _tkinter.pyd depende do tcl86t/tk86t, e o tcl86t do zlib1.
    for nome in ("_tkinter.pyd", "tcl86t.dll", "tk86t.dll", "zlib1.dll"):
        origem = prefixo / "DLLs" / nome
        if origem.exists():
            shutil.copy2(origem, RUNTIME / nome)

    shutil.copytree(prefixo / "Lib" / "tkinter",
                    RUNTIME / "Lib" / "site-packages" / "tkinter",
                    dirs_exist_ok=True)
    shutil.copytree(prefixo / "tcl", RUNTIME / "tcl", dirs_exist_ok=True)
    log("Tcl/Tk acrescentado ao runtime")


def fase_runtime() -> None:
    """Python embutido + pip + dependências."""
    exe = RUNTIME / "python.exe"
    if not exe.exists():
        if RUNTIME.exists():
            shutil.rmtree(RUNTIME)
        zip_path = download(PY_URL, DOWNLOADS / Path(PY_URL).name)
        log("a extrair o Python embutido…")
        RUNTIME.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(RUNTIME)

    # O embeddable desativa o `site` por omissão: sem isto, o pip instala mas
    # os pacotes não ficam visíveis.
    pth = next(RUNTIME.glob("python3*._pth"), None)
    if pth is None:
        fail("python3*._pth não encontrado no Python embutido")
    linhas = [ln.strip() for ln in pth.read_text(encoding="utf-8").splitlines()]
    if "Lib\\site-packages" not in linhas:
        novo = ["python312.zip", ".", "Lib\\site-packages", "import site"]
        pth.write_text("\n".join(novo) + "\n", encoding="utf-8")
        log(f"{pth.name} corrigido para carregar site-packages")

    # pip
    if run([exe, "-m", "pip", "--version"], check=False) != 0:
        get_pip = download(GET_PIP_URL, DOWNLOADS / "get-pip.py")
        run([exe, str(get_pip), "--no-warn-script-location"], log_name="get-pip")

    # Marcador com as versões pedidas: se mudar, reinstala.
    req = (PROJECT_ROOT / "requirements.txt").read_bytes()
    assinatura = hashlib.sha256(
        req + b"|" + "|".join(TORCH_PKGS).encode() + b"|" + PY_VERSION.encode()
    ).hexdigest()
    marker = RUNTIME / ".deps_ok"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == assinatura:
        log("dependências já instaladas — a saltar pip install")
    else:
        env = dict(os.environ, PIP_DISABLE_PIP_VERSION_CHECK="1",
                   PIP_CACHE_DIR=str(BUILD / "pip-cache"))
        run([exe, "-m", "pip", "install", "--no-warn-script-location",
             "--upgrade", "pip", "setuptools", "wheel"],
            env=env, log_name="pip-base")
        run([exe, "-m", "pip", "install", "--no-warn-script-location",
             "--index-url", TORCH_INDEX, *TORCH_PKGS],
            env=env, log_name="pip-torch")
        run([exe, "-m", "pip", "install", "--no-warn-script-location",
             "-r", str(PROJECT_ROOT / "requirements.txt")],
            env=env, log_name="pip-requisitos")
        marker.write_text(assinatura, encoding="utf-8")

    copiar_tkinter()
    copiar_msvc()

    # Prova de que o runtime empacotado consegue importar o essencial.
    run([exe, "-c",
         "import torch, torchaudio, transformers, librosa, soundfile, fitz, "
         "ebooklib, PIL, scipy, numpy, requests, PyQt6.QtWidgets, qwen_tts, "
         "tkinter, customtkinter; "
         "print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), "
         "'| Tk', tkinter.TkVersion)"],
        log_name="verificar-runtime")
    log("runtime Python pronto")


def fase_ffmpeg() -> None:
    """ffmpeg/ffprobe portáteis (a app chama `ffmpeg` do PATH)."""
    destino = STAGE / "bin"
    if (destino / "ffmpeg.exe").exists() and (destino / "ffprobe.exe").exists():
        log("ffmpeg já preparado")
        return
    zip_path = download(FFMPEG_URL, DOWNLOADS / "ffmpeg-essentials.zip")
    destino.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for membro in zf.namelist():
            nome = Path(membro).name
            if nome in {"ffmpeg.exe", "ffprobe.exe", "ffplay.exe"} and "/bin/" in membro.replace("\\", "/"):
                with zf.open(membro) as src, (destino / nome).open("wb") as out:
                    shutil.copyfileobj(src, out)
    for nome in ("ffmpeg.exe", "ffprobe.exe"):
        if not (destino / nome).exists():
            fail(f"{nome} não veio no pacote do ffmpeg")
    log("ffmpeg/ffprobe preparados")


def fase_payload() -> None:
    """Copia o código da app e os sons para a pasta de staging."""
    if not (RUNTIME / "python.exe").exists():
        fail("runtime inexistente — corre primeiro a fase do runtime")
    log("a preparar o payload…")
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)

    # Runtime sem caches de bytecode e sem ficheiros de desenvolvimento. Os
    # testes, headers C++ e bibliotecas de importação (.lib) não são usados em
    # execução; além de ocuparem espaço, empurram o setup para cima do limite
    # de 4,2 GB de um único Setup.exe do Inno Setup.
    runtime_exclude = [
        "/XD", "__pycache__", "tests", "include",
        "/XF", "*.pyc", "*.pyo", "*.lib", "*.pdb", "*.whl",
    ]
    robocopy(RUNTIME, STAGE / "runtime", runtime_exclude)

    xd: list[str] = []
    for nome in EXCLUDE_DIRS:
        xd += ["/XD", nome]
    xf: list[str] = []
    for padrao in EXCLUDE_FILES:
        xf += ["/XF", padrao]

    for pasta in INCLUDE_DIRS:
        origem = PROJECT_ROOT / pasta
        if not origem.is_dir():
            fail(f"pasta em falta no projeto: {pasta}")
        log(f"  {pasta}")
        robocopy(origem, STAGE / pasta, [*xd, *xf])

    for ficheiro in INCLUDE_FILES:
        origem = PROJECT_ROOT / ficheiro
        if not origem.is_file():
            fail(f"ficheiro em falta no projeto: {ficheiro}")
        shutil.copy2(origem, STAGE / ficheiro)

    # O banco de vozes PT-PT é conteúdo da app, não dado do utilizador: sem ele
    # o tts.voice_bank fica vazio e todas as personagens caem nas âncoras por
    # descrição (sotaque brasileiro do modelo). `voices/banco/` é o banco
    # importado antigo e continua de fora, tal como as âncoras por livro.
    banco = PROJECT_ROOT / "voices" / "banco_de_vozes"
    if banco.is_dir():
        log("  voices/banco_de_vozes")
        robocopy(banco, STAGE / "voices" / "banco_de_vozes", [*xd, *xf])
    else:
        log("AVISO: voices/banco_de_vozes ausente — instalador fica sem vozes PT-PT")

    fase_ffmpeg()
    icone = criar_icone()
    escrever_launchers(icone)
    escrever_readme()
    (STAGE / "VERSION.txt").write_text(
        f"{APP_NAME} {APP_VERSION}\n"
        f"Python embutido {PY_VERSION}\n"
        f"torch {TORCH_PKGS[0]}\n"
        f"Construído em {time.strftime('%Y-%m-%d %H:%M')}\n",
        encoding="utf-8",
    )
    tamanho = sum(f.stat().st_size for f in STAGE.rglob("*") if f.is_file())
    log(f"payload pronto: {tamanho / 1e9:.2f} GB")


def find_csc() -> Path:
    """Compilador C# do .NET Framework 4.x (vem com o Windows 10/11)."""
    win = Path(os.environ.get("WINDIR", r"C:\Windows"))
    for sub in ("Framework64", "Framework"):
        cand = win / "Microsoft.NET" / sub / "v4.0.30319" / "csc.exe"
        if cand.is_file():
            return cand
    encontrado = shutil.which("csc")
    if encontrado:
        return Path(encontrado)
    fail("csc.exe (.NET Framework 4.x) não encontrado — é preciso para gerar "
         "os launchers .exe da app.")


def escrever_launchers(icone: Path | None = None) -> None:
    """Compila os .exe de arranque a partir de installer/launchers/*.cs.

    O .bat do repositório é só para desenvolvimento; o que vai instalado são
    estes executáveis, para o utilizador abrir a app como qualquer programa.
    """
    csc = find_csc()
    for nome, alvo, tipo in (
        ("launcher_gui", LAUNCHER, "winexe"),
        ("launcher_consola", LAUNCHER_CONSOLA, "exe"),
    ):
        fonte = HERE / "launchers" / f"{nome}.cs"
        if not fonte.is_file():
            fail(f"fonte do launcher em falta: {fonte}")
        cmd = [str(csc), "/nologo", "/codepage:65001", f"/target:{tipo}",
               "/optimize+", f"/out:{STAGE / alvo}"]
        if icone and icone.is_file():
            cmd.append(f"/win32icon:{icone}")
        if tipo == "winexe":
            winforms = csc.parent / "System.Windows.Forms.dll"
            cmd.append(f"/r:{winforms if winforms.is_file() else 'System.Windows.Forms.dll'}")
        cmd.append(str(fonte))
        run(cmd, log_name=nome)
    for alvo in (LAUNCHER, LAUNCHER_CONSOLA):
        if not (STAGE / alvo).is_file():
            fail(f"launcher não gerado: {alvo}")
    log("launchers .exe gerados")


def escrever_readme() -> None:
    (STAGE / "LEIA-ME.txt").write_text(
        f"""{APP_NAME} {APP_VERSION}
{'=' * (len(APP_NAME) + len(APP_VERSION) + 1)}

Abrir pela entrada do Menu Iniciar ou pelo atalho "Portugal Narrator Pro".

Como está instalado
-------------------
- runtime\\         Python {PY_VERSION} embutido com todas as dependências
- bin\\             ffmpeg e ffprobe portáteis (usados pela app)
- sounds\\          efeitos e ambiências
- voices\\banco_de_vozes\\  banco de vozes PT-PT incluído (vozes reais por
  género e idade; é a fonte das vozes das personagens)
- models\\XTTS-v2\\  pesos do XTTS-v2: a app descarrega-os quando faltarem
- analyses\\, temp_audio_chunks\\, models\\  restantes dados criados pela app
  (esta pasta está em %LOCALAPPDATA%, por isso não precisa de administrador)

O que é preciso na máquina
--------------------------
- GPU NVIDIA com 12 GB+ de VRAM (recomendado 24 GB, ex.: RTX 3090)
- Ollama instalado e a correr (https://ollama.com)
  depois:  ollama pull gemma4:26b
- Ligação à internet na primeira utilização: os pesos do Qwen3-TTS são
  descarregados nessa altura (~7 GB, ficam em cache do Hugging Face).

Opcional
--------
- Rubber Band no PATH para o pitch-shift de crianças; sem ele a app usa ffmpeg.
- O XTTS-v2 descarrega o modelo (~2,1 GB) em Definições > Motor TTS; o
  atalho do Menu Iniciar faz o mesmo fora da app.

Desinstalar
-----------
Definições > Aplicações > {APP_NAME} (remove só a instalação; as análises,
vozes e audiolivros que criaste ficam na pasta de dados).
""",
        encoding="utf-8",
    )


def criar_icone() -> Path | None:
    """Gera um .ico simples (onda sonora) se o Pillow estiver disponível."""
    destino = STAGE / "app.ico"
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        log("Pillow ausente — instalador fica com o ícone por omissão")
        return None
    tamanho = 256
    img = Image.new("RGBA", (tamanho, tamanho), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((8, 8, tamanho - 8, tamanho - 8), radius=52,
                           fill=(18, 26, 43, 255))
    barras = [0.28, 0.52, 0.78, 0.44, 0.92, 0.62, 0.34]
    largura = 18
    espaco = 10
    total = len(barras) * largura + (len(barras) - 1) * espaco
    x = (tamanho - total) // 2
    for fracao in barras:
        altura = int((tamanho - 96) * fracao)
        y0 = (tamanho - altura) // 2
        draw.rounded_rectangle((x, y0, x + largura, y0 + altura), radius=9,
                               fill=(52, 152, 219, 255))
        x += largura + espaco
    img.save(destino, sizes=[(256, 256), (128, 128), (64, 64), (48, 48),
                             (32, 32), (16, 16)])
    log("ícone gerado (app.ico)")
    return destino


def _stage_desatualizado() -> list[str]:
    """Ficheiros-fonte mais recentes que o stage (guarda do --só-iss).

    O `--só-iss` salta o runtime e o payload: se o código, os sons, os
    lançadores ou o banco de vozes mudaram depois de o stage ser construído,
    o instalador sairia com o payload antigo. Devolve até 5 exemplos.
    """
    versao = STAGE / "VERSION.txt"
    if not versao.is_file():
        return ["stage inexistente (VERSION.txt não encontrado)"]
    limite = versao.stat().st_mtime
    origens = [PROJECT_ROOT / nome for nome in INCLUDE_FILES]
    origens += [PROJECT_ROOT / nome for nome in INCLUDE_DIRS]
    origens += [PROJECT_ROOT / "voices" / "banco_de_vozes", HERE / "launchers"]
    recentes: list[str] = []
    for origem in origens:
        if origem.is_file():
            candidatos = [origem]
        elif origem.is_dir():
            candidatos = []
            for pasta, dirs, ficheiros in os.walk(origem):
                dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
                candidatos.extend(Path(pasta) / nome for nome in ficheiros)
        else:
            continue
        for caminho in candidatos:
            if any(fnmatch.fnmatch(caminho.name, padrao)
                   for padrao in EXCLUDE_FILES):
                continue
            if caminho.stat().st_mtime > limite:
                try:
                    recentes.append(str(caminho.relative_to(PROJECT_ROOT)))
                except ValueError:
                    recentes.append(str(caminho))
                if len(recentes) >= 5:
                    return recentes
    return recentes


def fase_instalador() -> Path:
    iscc = find_iscc()
    DIST.mkdir(parents=True, exist_ok=True)
    icone = STAGE / "app.ico"
    cmd = [
        str(iscc),
        f"/DStageDir={STAGE}",
        f"/DOutputDir={DIST}",
        f"/DAppVersion={APP_VERSION}",
        f"/DIconFile={icone if icone.exists() else ''}",
        str(HERE / "app.iss"),
    ]
    run(cmd, log_name="iscc")
    instaladores = sorted(DIST.glob("*.exe"), key=lambda p: p.stat().st_mtime)
    if not instaladores:
        fail("o Inno Setup terminou mas não gerou nenhum .exe")
    final = instaladores[-1]
    log(f"instalador gerado: {final} ({final.stat().st_size / 1e9:.2f} GB)")
    return final


def limpar() -> None:
    for pasta in (BUILD, DIST):
        if pasta.exists():
            shutil.rmtree(pasta, ignore_errors=True)
    log("artefactos removidos")


def main() -> int:
    ap = argparse.ArgumentParser(description="Constrói o instalador da app.")
    ap.add_argument("--só-iss", "--so-iss", dest="so_iss", action="store_true",
                    help="saltar runtime/payload e só recompilar com o Inno Setup")
    ap.add_argument("--limpar", action="store_true", help="apagar build/ e dist/")
    args = ap.parse_args()

    if os.name != "nt":
        fail("o instalador só pode ser construído no Windows")

    try:
        if args.limpar:
            limpar()
            return 0
        inicio = time.monotonic()
        if not args.so_iss:
            fase_runtime()
            fase_payload()
        else:
            recentes = _stage_desatualizado()
            if recentes:
                fail(
                    "o stage está desatualizado — o --só-iss reutilizaria o "
                    "payload antigo.\n   Ficheiros mais recentes que "
                    "installer/build/stage/VERSION.txt:\n     "
                    + "\n     ".join(recentes)
                    + "\n   Corre o build completo (sem --só-iss) para "
                      "atualizar o payload."
                )
        final = fase_instalador()
        log(f"concluído em {(time.monotonic() - inicio) / 60:.1f} min → {final}")
        return 0
    except KeyboardInterrupt:
        print("\ninterrompido", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
