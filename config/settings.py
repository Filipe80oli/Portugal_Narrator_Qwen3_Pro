# config/settings.py
# ─── Configurações globais da aplicação ───────────────────────────────────────

import sys
from pathlib import Path

# Raiz do projeto: garante que a app funciona independentemente do CWD
# (duplo-clique no .bat, atalho do Windows, IDE, etc.).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Modelos Qwen3-TTS
QWEN3_MODEL_BASE        = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
QWEN3_MODEL_VOICEDESIGN = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

# Diretórios (absolutos, sempre dentro do projeto)
ANALYSIS_DIR = PROJECT_ROOT / "analyses"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

# Capas dos livros escolhidas pelo utilizador. Ficam junto das análises
# (e não em temp/) porque são parte do livro: têm de sobreviver à limpeza do
# cache de áudio e ser reencontradas ao carregar a análise.
COVERS_DIR = ANALYSIS_DIR / "covers"
COVERS_DIR.mkdir(parents=True, exist_ok=True)

TEMP_DIR = PROJECT_ROOT / "temp_audio_chunks"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# Referências de voz e âncoras são movidas para aqui depois de um M4B criado
# com sucesso, para que temp_audio_chunks/ possa ficar completamente vazio.
# Ao contrário do cache de segmentos, estes ficheiros são reutilizáveis e não
# devem ser regenerados a cada exportação.
VOICES_DIR = PROJECT_ROOT / "voices"
VOICES_DIR.mkdir(parents=True, exist_ok=True)

SOUNDS_DIR = PROJECT_ROOT / "sounds"
SOUNDS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR = PROJECT_ROOT
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Ollama
OLLAMA_BASE_URL      = "http://localhost:11434"
# Default: Gemma 4 26B, o modelo usado na avaliação actual da Fase 3
# (ver evaluation/attribution_gold/README.md). O gemma3:27b continua
# disponível nas definições para quem já tenha esse modelo instalado.
DEFAULT_OLLAMA_MODEL = "gemma4:26b"

# Narrador padrão
DEFAULT_NARRATOR = {
    "name": "Narrador",
    "type": "narrator",
    "description": (
        "Voz masculina madura, tom neutro e envolvente, "
        "ritmo pausado e claro, sotaque português de Portugal"
    )
}

# Anchor PT-PT para narrador
NARRATOR_PT_PT_INSTRUCT = (
    "Voz masculina de um homem português. Sotaque de Lisboa, Portugal. "
    "Português europeu estrito. Sem qualquer cadência brasileira. "
    "Voz profunda, madura e clara de Portugal."
)

PTPT_ACCENT_SUFFIX = (
    " Strictly European Portuguese accent (PT-PT). "
    "Vogais fechadas e curtas, ritmo de fala stress-timed, sem sotaque do Brasil. "
    "Dicção de Lisboa, Portugal continental."
)

ANCHOR_TEXT = (
    "Estou a falar com o sotaque de Lisboa, em Portugal. "
    "Esta é a minha voz europeia."
)

# ─── Modos de Produção ────────────────────────────────────────────────────────
PRODUCTION_MODES    = ["🎙️ Narrador", "🎭 Novela", "🎬 Cinema"]
PRODUCTION_MODE_IDS = ["narrator",    "novela",    "cinema"]

# ─── Cinema: volumes de mixagem ───────────────────────────────────────────────
CINEMA_VOICE_VOL              =   0
CINEMA_SFX_VOL                =  -6
CINEMA_MUSIC_VOL              = -18
CINEMA_SFX_DEFAULT_DURATION   = 2.0
CINEMA_MUSIC_DEFAULT_DURATION = 8.0

# ─── Cinema: ducking da música sob a voz ────────────────────────────────────
# Compressor com sidechain na voz: a música baixa enquanto há narração/diálogo
# e recupera nos silêncios. threshold em escala linear (~-34 dB).
CINEMA_MUSIC_DUCKING          = True
# Ducking suave: 4:1 (era 8:1), ataque 40 ms e recuperação 600 ms. O 8:1 com
# release de 300 ms fazia a música "desaparecer e voltar" a cada frase; com
# estes valores ela baixa o suficiente para a voz e respira com naturalidade.
CINEMA_MUSIC_DUCK_THRESHOLD   = 0.04
CINEMA_MUSIC_DUCK_RATIO       = 4.0
CINEMA_MUSIC_DUCK_ATTACK_MS   = 40.0
CINEMA_MUSIC_DUCK_RELEASE_MS  = 600.0
# O sidechaincompress termina antes do fim quando o sinal lateral acaba;
# este pequeno prolongamento garante música até ao último sample da voz.
CINEMA_MUSIC_DUCK_PAD_S       = 0.5

# ─── Cinema: timeline global (música contínua + SFX absolutos) ──────────────
# A música deixou de ser misturada segmento a segmento. Os cues são fundidos
# numa linha temporal: gaps até `BRIDGE` são cobertos pela faixa anterior e
# mudanças de faixa/estilo fazem crossfade em vez de corte seco.
CINEMA_MUSIC_BRIDGE_S         = 45.0

# Música de fundo SEM interrupções: o leito musical cobre o livro todo, do
# primeiro ao último instante do áudio. As lacunas entre cues passam a ser
# preenchidas pela faixa que já estava a tocar (o ficheiro repete/loop até
# encher a janela) e o estilo só muda quando a análise o indica — um cue novo.
# No export de "Contando Milagres" isto passou de 12,3 min em silêncio para 0.
# Com `False` volta o comportamento antigo (só há música onde há cues e nas
# pontes até CINEMA_MUSIC_BRIDGE_S).
CINEMA_MUSIC_CONTINUOUS       = True
# Estilo usado quando o livro inteiro não tem UM cue de música (o modelo não
# devolveu nada). Só entra nesse caso — nunca substitui uma indicação da
# análise. Se o ficheiro não existir em `sounds/music/`, não há música e o
# resumo di-lo ("som em falta").
CINEMA_MUSIC_DEFAULT_STYLE    = "peaceful"
# Cues que mandam CALAR a música (indicação explícita): o leito pára ali e só
# recomeça no cue seguinte. É a única forma de ter silêncio no modo contínuo.
CINEMA_MUSIC_SILENCE_CUES     = ("silence", "silencio", "silêncio", "none",
                                 "stop", "quiet", "no_music")
# 6 s de crossfade com curva de potência constante (acrossfade/qsin): dois
# estilos nunca se cortam nem se sobrepõem a três. 3 s de fade nas entradas e
# saídas das secções torna a música quase impercetível a aparecer/desaparecer.
CINEMA_MUSIC_CROSSFADE_S      = 6.0
CINEMA_MUSIC_FADE_S           = 3.0
CINEMA_MUSIC_MIN_SPAN_S       = 2.0
# Os ficheiros de música trazem fade-in/fade-out gravados (medido: ~0,0005
# RMS nos extremos contra 0,17 no meio). Repetir o ficheiro tal e qual com
# `-stream_loop` abria um "suspiro" de silêncio a cada volta; o exportador
# corta essas fades e cose a emenda com este crossfade antes de repetir.
CINEMA_MUSIC_LOOP_XFADE_S     = 4.0

# ─── Cinema: fades dos efeitos sonoros ──────────────────────────────────────
# Um corte seco em PCM produz um clique e soa a "liga/desliga". Efeitos de
# impacto levam apenas um anti-clique curto; ambiências contínuas (chuva,
# vento, mar, fogo) entram e saem com um fade longo.
CINEMA_SFX_FADE_IN_S           = 0.05
CINEMA_SFX_FADE_OUT_S          = 0.35
CINEMA_SFX_AMBIENCE_FADE_IN_S  = 1.2
CINEMA_SFX_AMBIENCE_FADE_OUT_S = 1.8

# ─── Categorias de sons ───────────────────────────────────────────────────────
SOUND_CATEGORIES = {
    "nature":   ["rain", "thunder", "wind", "sea", "river", "fire", "birds",
                 "forest", "storm", "snow", "leaves"],
    "city":     ["traffic", "crowd", "sirens", "construction", "market",
                 "cafe", "subway", "clock", "bell"],
    "interior": ["door_open", "door_close", "door_knock", "footsteps",
                 "phone_ring", "glass_break", "typing", "clock_ticking",
                 "fire_crackle", "chair_creak"],
    "action":   ["explosion", "gunshot", "fight", "horse", "sword",
                 "car_crash", "scream", "run"],
    # Sons feitos por uma VOZ humana: a mesma ação não soa igual vinda de um
    # homem, de uma mulher ou de uma criança. O nome genérico ("scream") fica
    # como recurso quando o texto não diz quem gritou e quando o ficheiro da
    # variante ainda não foi descarregado — `cinema/sound_triggers.py` escolhe
    # a variante pelo sujeito da frase.
    # O genérico de cada ação fica em `action`/`geral` como recurso; estas são
    # as variantes por quem faz o som. Os ficheiros vieram do Openverse com o
    # critério de `cinema/sound_downloader.py`: o título tem de dizer a ação E
    # quem a faz (foi isso que descartou o "Possessed Laugh" para um choro de
    # mulher). Acrescentar aqui um nome é o único passo necessário para a
    # variante passar a ser usada.
    "voices":   ["scream_man", "scream_woman", "scream_child",
                 "crying_man", "crying_woman", "crying_child",
                 "laughter_man", "laughter_woman", "laughter_child",
                 "shouting_man", "shouting_woman"],
    "ambience": ["silence", "night", "morning", "tension", "mystery",
                 "romantic", "sad", "happy", "dramatic"],
    "music":    ["dramatic", "romantic", "tense", "sad", "happy",
                 "mystery", "action", "peaceful", "epic"],
}

# ─── Qualidade de Áudio & Retry ───────────────────────────────────────────────
TTS_MAX_RETRIES        = 4
TTS_RETRY_TEMP_STEP    = 0.05
TTS_MIN_DURATION_RATIO = 0.40    # era 0.05 — exige duração proporcional ao texto
TTS_MAX_SILENCE_RATIO  = 0.85    # era 0.90
TTS_MIN_RMS            = 0.001   # era 0.0005 — chiado Qwen tem RMS ~0.002
TTS_MAX_RMS            = 0.95
TTS_MAX_ZCR            = 0.40    # era 0.65 — ruído branco: 0.45-0.60, fala: 0.10-0.35
TTS_CHARS_PER_SECOND   = 15.0

# ─── Nivelamento de volume das vozes (EBU R128) ──────────────────────────────
# O motor não devolve sempre o mesmo nível: no mesmo livro havia falas a
# ~-20 LUFS e outras a ~-13 LUFS, e cada voz saía com uma "altura" média
# diferente — obrigava a mexer no volume a cada troca de fala. Cada segmento
# gerado é nivelado para o mesmo alvo com UM ganho constante (não é compressor:
# a dinâmica da interpretação fica intacta) e com o pico abaixo do teto, para
# não clipar na codificação AAC. Ver tts/loudness.py e tools/nivelar_volume.py.
TTS_LOUDNESS_ENABLED     = True
# Alvo EBU R128. Audiolivros/ACX vivem entre -23 e -18 LUFS; -18 mantém a voz
# (que é o sinal principal do mix) com margem para música e efeitos por baixo.
TTS_TARGET_LUFS          = -18.0
TTS_LOUDNESS_PEAK_DB     = -1.5    # teto do pico (true peak) depois do ganho
# Piso de ruído: depois do ganho, o fundo do segmento fica pelo menos estes
# dB abaixo do alvo (com -18 LUFS, chão de -48 dBFS). Evita amplificar o
# chiado de um segmento quase mudo. Medido na cache real: as vozes do Qwen
# têm o fundo entre -64 e -85 dBFS, ou seja, este limite não lhes toca.
TTS_LOUDNESS_NOISE_FLOOR_MARGIN_DB = 30.0
TTS_LOUDNESS_MAX_CUT_DB  = 18.0    # máximo que um segmento alto pode descer
TTS_LOUDNESS_TOLERANCE_DB = 0.1    # |ganho| abaixo disto: não reescreve o WAV

# ─── Pausas explícitas entre segmentos (ms) ──────────────────────────────────
# Cada segmento leva o seu `pause_ms`; o valor depende do tipo de fronteira.
# Ajustável em ⚙️ → Definições → Pausas. Ver core/pauses.py.
PAUSE_DEFAULTS = {
    "turn":      350,   # troca de falante num diálogo
    "tag":       220,   # depois de "disse ele"
    "paragraph": 650,   # mudança de parágrafo (narração ↔ fala)
    "line":      180,   # continuação da mesma voz
    "scene":    1400,   # mudança de cena (segmento is_scene_break)
    "title":     900,   # título de capítulo
    "chapter":  3000,   # fim de capítulo (segmento is_chapter_break)
}

# ─── Velocidade (pace) ────────────────────────────────────────────────────────
# Aplicado com ffmpeg atempo (preserva o pitch). 1.0 = inalterado.
TTS_PACE_MIN = 0.5
TTS_PACE_MAX = 2.0

# ─── Timeouts ─────────────────────────────────────────────────────────────────
OLLAMA_REQUEST_TIMEOUT = 300
ANALYSIS_BATCH_SIZE    = 3

# ─── Contexto Ollama ──────────────────────────────────────────────────────────
# Limite máximo de num_ctx. Blocos de 8000 caracteres precisam de ~2000 tokens
# de input + ~4000 de output; 16k é folgado. Valores maiores só gastam VRAM
# (KV cache) e tornam o modelo mais lento.
OLLAMA_MAX_NUM_CTX = 16384

# ─── VRAM / Gestão de Modelos ─────────────────────────────────────────────────
OLLAMA_UNLOAD_AFTER_ANALYSIS = True
OLLAMA_UNLOAD_URL_TEMPLATE   = "{base}/api/generate"


# ─── Motor de análise local (LLM): Ollama ou Basalt ─────────────────────────
# O Ollama usa /api/generate; o Basalt (github.com/dunkman/Basalt-Ampere) é um
# servidor local compatível com a API OpenAI (/v1/chat/completions). A escolha
# faz-se nas Definições (chave `llm_backend` em config/user_settings.json):
# "ollama" (por omissão) ou "basalt". O adaptador (core/llm_backend.py)
# traduz os pedidos para cada API; o resto da app não muda.
LLM_BACKEND_DEFAULT = "ollama"
LLM_BACKEND_LABELS = {"ollama": "Ollama", "basalt": "Basalt"}
BASALT_BASE_URL = "http://127.0.0.1:8080"
# Pasta onde o Basalt está instalado (bin/basalt.exe) e ficheiro de config do
# servidor (relativo à pasta, ou caminho absoluto). Sem pasta por omissão:
# o utilizador escolhe-a nas Definições. Os modelos são os aliases do config,
# listados em /v1/models.
BASALT_INSTALL_DIR = ""
# O arranque automático escreve o stdout/stderr do Basalt neste ficheiro.
BASALT_LOG_FILE = PROJECT_ROOT / "logs" / "basalt.log"
BASALT_CONFIG_FILE = "basalt_config.json"
# Alias usado quando o servidor não está acessível para listar os modelos; o
# primeiro modelo do config do Basalt substitui-o quando há lista.
BASALT_MODEL_DEFAULT = "qwen4"
# Arrancar `bin\basalt.exe serve --config ...` quando o servidor não responde.
BASALT_AUTO_START = True

# ─── Âncoras ──────────────────────────────────────────────────────────────────
ANCHOR_TIMEOUT        = 60     # era 90 — âncora de 10s não precisa de mais
ANCHOR_MAX_NEW_TOKENS = 260    # era 800 — 10s × (1/0.042ms) ≈ 238 tokens
# Âncoras do banco copiadas em paralelo por «🎲 Vozes automáticas». São
# ficheiros independentes (gravação → anchor_<id>_<hash>.wav), por isso o
# trabalho é só disco; 4 workers encurtam um elenco grande sem deixar o disco
# a saltar entre centenas de ficheiros. O VoiceDesign continua a ser carregado
# uma única vez, fora dos workers, quando é preciso.
BANK_ANCHOR_WORKERS   = 4

# ─── Português de Portugal ───────────────────────────────────────────────────
# O modelo não distingue variantes: o Qwen3-TTS tem um único token de língua
# 'portuguese' (config do modelo, sem pt-BR nem pt-PT) e o Kokoro só tem vozes
# do Brasil. O sotaque sai do que o texto diz e, na clonagem, da referência de
# áudio. Estas duas chaves são as alavancas:
#
# 1. Texto: converte as marcas brasileiras mais audíveis (perífrase gerundiva,
#    tratamento atrás de preposição, léxico) antes da síntese. Ver core/pt_pt.py
#    para a lista do que não é convertido (e porquê). A análise mantém o texto
#    do livro; a conversão é só na leitura.
TTS_PT_PT_TEXT = True
#
# 2. Voz: referência de sotaque. Se este WAV existir, é a voz de referência da
#    clonagem em vez das âncoras geradas por descrição (que herdam o português
#    do modelo). Ficheiro recomendado: 8-20 s de fala PT-PT limpa, um só
#    falante. `python tools/pt_pt_referencia.py --wav caminho.wav` instala-o, e
#    `--voz-windows` cria um a partir das vozes pt-PT instaladas no Windows.
TTS_PT_REFERENCE = True
PT_PT_REFERENCE_WAV = VOICES_DIR / "_ptpt" / "referencia.wav"
#
# 3. Banco de vozes (a fonte preferida): gravações PT-PT reais catalogadas por
#    género e idade em `voices/banco_de_vozes/`. Cada personagem recebe a sua própria
#    voz — é o que dá identidade ao elenco sem trocar o sotaque. A referência
#    acima só entra quando o banco não tem voz que sirva a personagem, e a
#    âncora por descrição (VoiceDesign) fica como último recurso. Ver
#    `tts/voice_bank.py` e `tools/banco_vozes.py`.
VOICE_BANK_ENABLED = True
# O banco é o catálogo do Gemini Studio, lido NO LUGAR (sem cópias): os WAV
# continuam em `voices/banco_de_vozes/` e o `indice.json` é escrito lá por
# `python tools/banco_vozes.py --indexar`. A pasta `narrador/` desse catálogo
# entra na categoria de narração. `voices/banco/` (o banco importado antigo)
# deixa de ser usado.
VOICE_BANK_DIR = VOICES_DIR / "banco_de_vozes"
# Reindexar o catálogo no arranque quando o `indice.json` estiver atrasado
# (voz nova/alterada/apagada). A app faz o mesmo que o `--indexar`, em segundo
# plano; nas Definições (`voice_bank_auto_index`) pode desligar-se e fica
# apenas o aviso para correr o comando à mão.
VOICE_BANK_AUTO_INDEX = True

# ─── Motores TTS selecionáveis ───────────────────────────────────────────────
# A interpretação (narrador/personagens/emoção/contexto) é sempre do Ollama e
# fica no JSON de análise; o motor escolhido só executa a leitura.
TTS_ENGINE_DEFAULT = "qwen3"          # qwen3 | kokoro | xtts | voxcpm

# Kokoro: corre num processo separado, no ambiente Python que tiver o pacote.
# Vazio = detetar automaticamente (env var KOKORO_PYTHON, interpretador atual,
# depois os ambientes conda irmãos).
KOKORO_PYTHON = ""
_CONDA_ENVS = Path(sys.executable).resolve().parent.parent


def _env_pythons(*names: str) -> list[str]:
    """Aceita ambientes conda (python.exe na raiz) e venvs (Scripts/python.exe)."""
    paths = []
    for name in names:
        base = _CONDA_ENVS / name
        paths.extend([str(base / "python.exe"), str(base / "Scripts" / "python.exe")])
    return paths


KOKORO_PYTHON_CANDIDATES = _env_pythons("ultimate-tts", "kokoro", "tts_env")
# Kokoro só tem português do Brasil: não existe voz PT-PT no modelo.
KOKORO_VOICES = {"female": "pf_dora", "male": "pm_santa"}
KOKORO_NARRATOR_VOICE = "pm_alex"
KOKORO_TIMEOUT = 180

# XTTS-v2: clonagem a partir das âncoras PT-PT (anchor_<personagem>.wav).
# O ambiente do antigo Portugal Narrator XTTS Pro já tem coqui-tts e torch CUDA.
# Procura-o ao lado do projecto e no local onde foi criado nesta máquina.
_XTTS_LEGACY_PYTHONS = [
    str(PROJECT_ROOT.parent / "xtts-v2" / "venv" / "Scripts" / "python.exe"),
    r"L:\laboratorio\xtts-v2\venv\Scripts\python.exe",
]
XTTS_PYTHON = next((p for p in _XTTS_LEGACY_PYTHONS if Path(p).exists()), "")
XTTS_PYTHON_CANDIDATES = (
    _env_pythons("xtts", "ultimate-tts", "tts_env") + _XTTS_LEGACY_PYTHONS
)
# Pesos locais (tts/download_xtts.py). Se não existirem, o worker tenta o
# repositório HF tts-hub/XTTS-v2.
XTTS_MODEL_DIR = PROJECT_ROOT / "models" / "XTTS-v2"
XTTS_TIMEOUT = 300

# VoxCPM2: clonagem com instrução de estilo (emoção), num venv separado.
# O ambiente `voxcpm` (venv com --system-site-packages sobre o qwen3-tts) tem
# o pacote `voxcpm`; os pesos (openbmb/VoxCPM2, ~5 GB) ficam no cache do
# Hugging Face (HF_HOME). Corre em processo persistente (tts/voxcpm_worker.py)
# e a saída 48 kHz é convertida para 24 kHz pelo motor.
VOXCPM_MODEL_ID = "openbmb/VoxCPM2"
# Procura-o ao lado do projecto e no venv onde foi criado nesta máquina: na
# app instalada o runtime não está no miniconda, por isso `_CONDA_ENVS` não
# encontra o ambiente (o XTTS já tem o mesmo fallback literal).
_VOXCPM_LEGACY_PYTHONS = [
    str(PROJECT_ROOT.parent / "voxcpm" / "venv" / "Scripts" / "python.exe"),
    r"D:\Users\filip\miniconda3\envs\voxcpm\Scripts\python.exe",
]
VOXCPM_PYTHON = next((p for p in _VOXCPM_LEGACY_PYTHONS if Path(p).exists()), "")
VOXCPM_PYTHON_CANDIDATES = (
    _env_pythons("voxcpm", "voxcpm2", "vox-cpm2") + _VOXCPM_LEGACY_PYTHONS
)
VOXCPM_TIMEOUT = 420
VOXCPM_CFG_VALUE = 2.0
VOXCPM_INFERENCE_TIMESTEPS = 10

# ─── Síntese geral ────────────────────────────────────────────────────────────
# A 12Hz, 1 token ≈ ~83ms. 2000 tokens ≈ ~166s máx. (o modelo para no EOS).
TTS_MAX_NEW_TOKENS   = 2000
TTS_BASE_TEMPERATURE = 0.15    # era 0.27 — mais baixo = menos ruído

# ─── Auditoria da análise com a API Gemini (opcional) ────────────────────────
# O checklist de utilização está nas definições (`usar_gemini_auditoria`):
# ligado, os botões «Auditar análise» e «Corrigir falas» usam a API Gemini
# (core/gemini_audit.py) para corrigir vozes mal atribuídas; desligado, fica o
# método antigo (Ollama local, core/analysis_reviser.py).
# A chave lê-se de `gemini_api_key` (config/user_settings.json) ou da variável
# de ambiente GEMINI_API_KEY (ou GOOGLE_API_KEY).
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta"
# Modelo por omissão: o gemini-3.5-flash-lite respondeu em ~1-6 s na calibração
# de 2026-12-21; o gemini-3.5-flash estava com HTTP 503 (procura alta) e o
# gemini-2.5-flash já não estava disponível.
GEMINI_MODEL_DEFAULT = "gemini-3.5-flash-lite"
# Alternativas tentadas por ordem quando o modelo pedido devolve 503/404/5xx
# (sobrecarregado ou retirado). O utilizador pode fixar outro modelo.
GEMINI_FALLBACK_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-flash-latest",
)
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_TIMEOUT = 180
# Ritmo da auditoria: os modelos gratuitos têm limite de pedidos por minuto
# (os excessos voltam como HTTP 503/429). Os lotes são espaçados e um lote
# com erro temporário é repetido com espera crescente.
GEMINI_LOTE_PAUSA = 2.0      # segundos entre lotes
GEMINI_LOTE_TENTATIVAS = 3   # tentativas por lote (1.ª + 2 repetições)
GEMINI_LOTE_ESPERA = 4.0     # espera antes da 2.ª tentativa (dobra depois: 8 s)

# ─── Motor alternativo da auditoria (Cloudflare Workers AI / OpenRouter) ─────
# O Gemini continua a ser o motor principal. `motor_auditoria` escolhe:
#   auto       Gemini -> Cloudflare -> OpenRouter (os que tiverem chave)
#   gemini     só Gemini
#   cloudflare Cloudflare e, se falhar, OpenRouter
#   openrouter só OpenRouter
AUDITORIA_MOTOR_DEFAULT = "auto"
AUDITORIA_MOTORES = ("auto", "gemini", "cloudflare", "openrouter")
# Chaves que contam como «há um motor de IA configurado» (auto-ligação).
AI_KEY_SETTINGS = ("gemini_api_key", "cloudflare_api_token", "openrouter_api_key")
# Cloudflare Workers AI — GLM-4.7-Flash (grátis: 10.000 neurons/dia; sem cartão).
CLOUDFLARE_API_URL = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}"
)
CLOUDFLARE_MODEL_DEFAULT = "@cf/zai-org/glm-4.7-flash"
CLOUDFLARE_ACCOUNT_ID_ENV = "CLOUDFLARE_ACCOUNT_ID"
CLOUDFLARE_API_TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
CLOUDFLARE_TIMEOUT = 120
# OpenRouter — GLM-5.3 free (20 pedidos/min, 50/dia sem créditos).
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL_DEFAULT = "z-ai/glm-5.3:free"
OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
OPENROUTER_TIMEOUT = 180
