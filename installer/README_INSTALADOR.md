# Instalador Windows

`installer/build_installer.py` gera um instalador autónomo
(`installer/dist/PortugalNarratorPro_Setup_<versão>.exe`) com:

- **Python 3.12 embutido** com todas as dependências já instaladas
  (`torch 2.5.1+cu121`, `transformers`, `qwen-tts`, `PyQt6`, …);
- **ffmpeg/ffprobe/ffplay** portáteis em `bin/` (a app chama `ffmpeg` do
  `PATH` e usa `ffplay` na pré-visualização de áudio; o atalho põe essa pasta
  à frente);
- o código da app, `sounds/` e a documentação;
- atalhos no Menu Iniciar, atalho opcional no ambiente de trabalho e
  desinstalador.

Ficam **de fora** (por serem dados do utilizador ou de avaliação):
`analyses/`, as âncoras de `voices/` (o banco `voices/banco_de_vozes/` vai
incluído), `temp_audio_chunks/`, `e2e_eval/`, `test/`, `models/voz_locutor/`
e os `.m4b` exportados. Os pesos do XTTS-v2 também não vão no instalador:
a app descarrega-os em **Definições > Motor TTS** quando faltarem.

> **Num clone do repositório:** `sounds/` (~635 MB) e
> `voices/banco_de_vozes/` são dados locais e não estão no Git (ver
> `.gitignore`). Para construir o instalador, obtém-nos primeiro: os sons em
> `README_SONS.md` (a app também descarrega os que faltam pelo Openverse) e o
> banco de vozes em `README_VOZES_BANCO.md`. Sem `sounds/`, o
> `build_installer.py` para com «pasta em falta no projeto: sounds».

## Utilização

```bash
python installer/build_installer.py          # build completo
python installer/build_installer.py --só-iss # recompilar só o .exe (staging já pronto)
python installer/build_installer.py --limpar # apagar build/ e dist/
```

O `--só-iss` recompila o `.exe` a partir de `installer/build/stage/` e recusa
avançar se algum ficheiro-fonte for mais recente que o `VERSION.txt` do stage
(nesse caso é preciso o build completo).

Fases (todas retomáveis):

1. **runtime** — descarrega o Python 3.12 *embeddable*, liga o `site-packages`
   no `python312._pth`, instala pip e as dependências (torch pelo índice
   `cu121`, o resto por `requirements.txt`). Marcador `runtime/.deps_ok`
   evita repetir o `pip install`; apaga-o para forçar.
2. **payload** — copia código, `sounds/`, `voices/banco_de_vozes/`, ffmpeg e os
   lançadores para `installer/build/stage/` e gera o ícone (`app.ico`).
3. **instalador** — chama o `ISCC.exe` do Inno Setup 6/7 com `app.iss`.

Logs completos em `installer/build/logs/`.

## Requisitos de build

- Windows x64, Inno Setup 6 ou 7 (`ISCC.exe`), ~10 GB livres e internet.
- Não é preciso ter os pesos XTTS-v2 na máquina de build; a app descarrega-os
  no primeiro uso do motor (ou pelo atalho do Menu Iniciar).
- O primeiro build descarrega ~4 GB de wheels; os seguintes reutilizam
  `installer/build/runtime` e a cache do pip.

## Decisões de instalação

- `PrivilegesRequired=lowest` e `DefaultDirName={localappdata}\Portugal Narrator Pro`:
  a app escreve `analyses/`, `voices/`, `models/` e os `.m4b` dentro da própria
  pasta (ver `config/settings.py`), o que falharia em `Program Files`.
- O instalador avisa se o Ollama não estiver presente e lembra o
  `ollama pull gemma4:26b`.
- `config/user_settings.json` fica de fora (contém chaves de API e preferências
  locais): numa instalação nova, as chaves de auditoria (Gemini, Cloudflare,
  OpenRouter) e o modelo do Ollama definem-se em Definições.
- Os pesos do Qwen3-TTS são descarregados pelo motor na primeira utilização
  (cache do Hugging Face). Os do XTTS-v2 são descarregados pela app em
  **Definições > Motor TTS**; a entrada do Menu Iniciar
  (`tts/download_xtts.py`) faz o mesmo fora da app e serve para reparar ou
  atualizar os pesos.
- O ambiente Python do XTTS/coqui-tts não vai dentro do instalador (é separado
  do runtime da app). Nesta máquina está em `L:\laboratorio\xtts-v2\venv`;
  noutra, define `XTTS_PYTHON` em `config/settings.py` ou no ambiente.
- O desinstalador remove só o runtime e o programa; as análises, vozes e
  audiolivros criados pelo utilizador permanecem na pasta.

## Limitações conhecidas

- A app arranca em PyQt6. A GUI Tk de reserva (`main_tk.py`) não tem atalho
  no Menu Iniciar, mas o Tcl/Tk e o `customtkinter` vão no runtime: pode
  abrir-se com `runtime\python.exe main_tk.py`.
- O runtime não é assinado digitalmente: no primeiro arranque o Windows
  SmartScreen pode pedir confirmação.
