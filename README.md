# Portugal Narrator Pro

Aplicação Windows para criar audiolivros em português de Portugal (PT-PT):
analisa o livro com o Ollama, atribui vozes às personagens, gera a narração
com Qwen3-TTS (clonagem e VoiceDesign) e exporta M4B com capítulos. Inclui o
modo Cinema (música e efeitos sonoros) e auditoria de vozes com IA
(Gemini/Cloudflare/OpenRouter, opcional).

## O que está no repositório

- `main.py` (interface PyQt6) e `main_tk.py` (interface Tk de reserva) — `ui/`
- `core/` — análise do livro, atribuição de vozes, auditoria, texto PT-PT
- `tts/` — motores (Qwen3, XTTS, Kokoro, VoxCPM2), banco de vozes, exportação
- `cinema/` — timeline, sons e efeitos de voz
- `tools/` — ferramentas de linha de comandos
- `test/` — testes unitários (`python -m unittest discover -s test`)
- `installer/` — script e configuração do instalador Inno Setup
- `docs/` — imagem de pré-visualização da interface

Ficam **fora do Git** (dados locais, pesados ou privados; ver `.gitignore`):
`config/user_settings.json` (preferências e chaves), `voices/`, `analyses/`,
`models/`, `temp_audio_chunks/`, `sounds/`, `_backups/`, `_comparacoes/`,
`_amostras_clonagem/`, `e2e_eval/`, `evaluation/`, `installer/build/` e
`installer/dist/`.

## Requisitos

- Windows 10/11 x64, Python 3.11 ou 3.12, FFmpeg no `PATH`
- Ollama em execução (por omissão `gemma4:26b`; configura-se nas Definições)
- GPU NVIDIA recomendada (RTX 3090 24 GB testada); PyTorch com CUDA
- Para o modo Cinema, os sons em `sounds/` (ver `README_SONS.md`)

## Instalação

```bash
pip install -r requirements.txt
python main.py
```

No primeiro uso, o Qwen3-TTS descarrega os pesos para o cache do Hugging
Face. O XTTS-v2 descarrega-se em **Definições → Motor TTS** (ou com
`python tts/download_xtts.py`). O XTTS, o VoxCPM2 e o Kokoro precisam de
ambientes próprios; ver `README_MOTORES_TTS.md`.

## Motor de análise: Ollama ou Basalt

A análise do livro, a revisão de falas, a atribuição contextual e a análise
de sons usam um modelo local. Em **Definições → Motor de análise** escolhe-se
**Ollama** (por omissão, `http://localhost:11434`) ou **Basalt**
([github.com/dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere),
servidor compatível com a API OpenAI em `http://127.0.0.1:8080`).

Para o Basalt (define a pasta onde o instalaste nas **Definições →
Motor de análise**; não há pasta por omissão):

1. Instala o Basalt-Ampere e descarrega um modelo (p. ex.
   `Muse-Glimmer-1.5-30B-NVFP4.basalt` ou `Qwen4-35B-A3B-NVFP4.basalt`; ver o
   README do Basalt).
2. Opcional: cria `basalt_config.json` nessa pasta, com o modelo e o alias
   (para vários modelos, ou para fixar o contexto e a KV):

   ```json
   {
     "version": 2,
     "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4",
                  "kv": "int8", "max-context": 16384 }],
     "server": { "port": 8080 }
   }
   ```

   Sem `basalt_config.json` (ou com `basalt_config` vazio nas definições), a
   app arranca o Basalt com o único `.basalt` da pasta `models/`
   (`bin\basalt.exe serve models\NOME.basalt`); com vários modelos é preciso o
   config.
3. A app arranca o servidor se não estiver a correr (opção **Arrancar o
   Basalt se não estiver a correr**, `basalt_auto_start`). Também o podes
   arrancar à mão com `.\bin\basalt.exe serve --config basalt_config.json`.
4. Nas Definições escolhe **Motor de análise → Basalt**, a pasta onde
   instalaste o Basalt (a que contém `bin\basalt.exe`; é obrigatória para o
   arranque automático), o endereço e o modelo (a lista vem de `/v1/models`;
   vazio = o único `.basalt` instalado). Ao guardar com o arranque
   automático ligado, a app pede a pasta se estiver vazia. O modelo Ollama e
   os seus perfis ficam guardados.

O adaptador `core/llm_backend.py` traduz os pedidos (`/api/generate`) para
`/v1/chat/completions`, `format` para `response_format`, `think: false` para
`reasoning_effort: "none"` e o descarregamento (`keep_alive: 0`) para
`/v1/unload`. O arranque automático grava o `stdout` e o `stderr` do
Basalt em `logs\basalt.log`. O contexto (`max-context`) é o do
`basalt_config.json`; o `num_ctx` das definições não é enviado ao Basalt
(o contexto é o do config ou o do próprio modelo). No arranque da análise,
a app lê `max_context` em `/health` e avisa se for pequeno para o tamanho
dos blocos (podes baixar o bloco ou aumentar o `max-context`). O cache
incremental separa os modelos pelo nome (alias do Basalt ou tag do Ollama).

Nota: alguns modelos do Basalt (p. ex. Muse Glimmer) pensam sempre um
pouco antes de responder — o template deles não desliga o raciocínio, e
`reasoning_effort: "none"` é só o mínimo. Dá margem ao número de tokens
da resposta (`num_predict`); com um limite muito baixo o JSON fica vazio.

## Chaves de API (nunca no código)

As chaves são opcionais e só servem para a auditoria de vozes com IA.
Define-as na app, em **Definições → Auditoria da análise com Gemini**; ficam
em `config/user_settings.json`, que está no `.gitignore` e **nunca deve ser
versionado**. Também podem vir de variáveis de ambiente:

| Serviço | Variáveis |
|---|---|
| Gemini | `GEMINI_API_KEY` (ou `GOOGLE_API_KEY`) |
| Cloudflare Workers AI | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |
| OpenRouter | `OPENROUTER_API_KEY` |

O código não contém chaves reais. Ver `README_AUDITORIA_GEMINI.md`.

## Dados locais

- `sounds/`: efeitos e música do modo Cinema (~635 MB; não versionado). Ver
  `README_SONS.md`; a app descarrega sons em falta (CC0/CC BY) pelo Openverse.
- `voices/banco_de_vozes/`: banco de vozes PT-PT (161 gravações; não
  versionado). Ver `README_VOZES_BANCO.md` e `tools/banco_vozes.py`.
- `models/` e `temp_audio_chunks/`: pesos e cache; recriados localmente.

O instalador (`installer/README_INSTALADOR.md`) inclui `sounds/` e
`voices/banco_de_vozes/` no payload. Num clone do repositório é preciso
obtê-los antes de executar `installer/build_installer.py`.

## Documentação

`README_MOTORES_TTS.md`, `README_VOZES_BANCO.md`, `README_SONS.md`,
`README_PAUSAS.md`, `README_VOLUMES.md`, `README_AUDITORIA_GEMINI.md`,
`installer/README_INSTALADOR.md`.

## Licença

Ver `LICENSE`.
