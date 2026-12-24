# Motores TTS — instalação e limitações

A interpretação (narrador, personagens, emoção, ritmo) é sempre feita pelo
Ollama e fica guardada no `.analysis.json`. O motor escolhido em
**⚙️ → Definições → Motor TTS** só executa a leitura, pelo que trocar de motor
não obriga a reanalisar o livro.

| Motor | Voz PT-PT | Como funciona | Onde corre |
|---|---|---|---|
| `qwen3` (default) | Sim | VoiceDesign (descrição) + clonagem das âncoras | ambiente da app (`qwen3-tts`) |
| `kokoro` | Não (PT do Brasil) | catálogo fixo de vozes | processo separado (`ultimate-tts`) |
| `xtts` | Sim | clonagem das âncoras `anchor_<personagem>.wav` | processo separado (venv `xtts`) |
| `voxcpm` | Sim | clonagem com instrução de emoção (vozes do banco/âncoras) | processo separado (venv `voxcpm`) |

Cada motor escreve no mesmo cache (`temp_audio_chunks/`), mas com chave
própria: o WAV de um motor nunca é reaproveitado por outro. A montagem do M4B é
igual para todos.

## Género da voz

O género é o que decide o timbre, por isso é informação explícita do elenco:
`"gender": "feminina"` (ou `"masculina"`) no `.analysis.json`. A ordem de
decisão (`core/voice_profile.py`, `character_gender`) é:

1. a **descrição**, quando diz o género ("Voz feminina");
2. o campo **`gender`** do elenco;
3. o **nome/ID** — palavras de papel ("mulher", "irmã"), uma lista de nomes
   próprios (Monica, Tanner, Audrey…) e a terminação (`-a` feminino, `-o`
   masculino só no primeiro nome).

**"Voz neutra" é o tom, não a ausência de género.** Uma personagem com
`"Voz neutra, português de Portugal, tom neutro."` caía sempre na voz
masculina de recurso — foi assim que a Monica saiu com voz de homem. Agora o
género é inferido e escrito na descrição, mantendo o tom: `"Voz feminina,
português de Portugal, tom neutro."`. Só o feminino é escrito: o masculino já é
o recurso dos motores, e reescrever todas as descrições mudava a chave do cache
e obrigava a regerar o livro sem a voz mudar.

O género chega aos três motores: `Adult Portuguese woman` no prompt do
VoiceDesign e na instrução da âncora, voz do catálogo no Kokoro e deslocamento
de pitch no XTTS.

Para corrigir uma personagem, edita a descrição no painel ("Voz feminina, …" +
tom) — a âncora e os segmentos dela são refeitos — ou define `"gender"` no
JSON. Numa análise antiga, `python tools/normalizar_vozes.py` mostra o que
mudaria (e com `--aplicar` grava, com `.json.bak`).

## XTTS-v2

### 1. Ambiente

O XTTS precisa de `torch`/`transformers` diferentes dos do Qwen, por isso corre
num ambiente à parte. Foi instalado assim (Windows, conda `qwen3-tts` como base):

```bash
# venv com acesso aos pacotes do ambiente da app (evita reinstalar torch)
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe -m venv --system-site-packages D:/Users/filip/miniconda3/envs/xtts
D:/Users/filip/miniconda3/envs/xtts/Scripts/python.exe -m pip install coqui-tts
```

Versões verificadas: `TTS 0.28.0`, `torch 2.5.1+cu121` com CUDA.

### 2. Pesos

O instalador Windows **não inclui** `models/XTTS-v2/` (~2,1 GB, 6 ficheiros)
para não crescer 2 GB. Numa instalação nova, abre **Definições > Motor TTS** e
usa **Descarregar modelo XTTS-v2**; a app mostra o estado e transfere os pesos
para `models/XTTS-v2/`. Também podes preparar uma cópia do código-fonte (ou
reparar uma instalação) pela linha de comandos:

```bash
python tts/download_xtts.py
```

Descarrega em paralelo, retoma descarregamentos e confirma o sha256 contra
`tts-hub/XTTS-v2`. A pasta `models/` está no `.gitignore`. O build do
instalador não precisa destes pesos.

### 3. Ligação à app

Nada a configurar: o motor procura, por esta ordem, `XTTS_PYTHON`, a variável de
ambiente `XTTS_PYTHON`, o interpretador da app e os ambientes irmãos (`xtts`,
`ultimate-tts`, `tts_env`), preferindo os que já têm o pacote `TTS`. Para forçar
um caminho, define `XTTS_PYTHON` em `config/settings.py` ou no ambiente.

Seleciona **XTTS-v2 (PT-PT por clonagem)** nas definições e gera. O primeiro
segmento inclui o arranque do processo e o carregamento do modelo (~40 s nesta
máquina); os seguintes ficam em ~3 s para 5 s de áudio e, a partir da segunda
execução, tudo vem do cache.

### Como as vozes são escolhidas

1. `anchor_<character_id>.wav` na pasta de trabalho — voz clonada PT-PT.
2. Sem âncora própria: voz do narrador (`anchor_narrator.wav`) com deslocamento
   de pitch determinístico (+4,5 a +6 semitons para voz feminina, −1,5 a −3
   para masculina, ±2 a ±3 quando o género é desconhecido — o género vem da
   descrição ou do campo `gender`, ver «Género da voz» acima). Mantém o sotaque
   PT-PT e evita que todas as personagens soem ao narrador; o deslocamento
   depende do nome, por isso é estável entre execuções e continua a bater no
   cache.

As âncoras são geradas pelo Qwen (VoiceDesign). Num livro novo, gera primeiro
alguns capítulos com o Qwen para criar as âncoras e só depois troca para XTTS —
os `.wav` ficam em `temp_audio_chunks/` e são reutilizados.

### Limitações

- **Licença CPML (Coqui Public Model License), não comercial.** Verifica antes
  de publicar ou vender o audiobook.
- Sem âncoras próprias, as personagens partilham a voz do narrador deslocada em
  pitch (sem correção de formantes, porque o `rubberband` não está instalado).
- O XTTS-v2 só tem 58 locutores nativos, nenhum português; por isso a clonagem
  das âncoras é o caminho suportado.
- O deslocamento de pitch é feito com ffmpeg (`asetrate` + `aresample` +
  `atempo`), que preserva a duração mas não os formantes.

## VoxCPM2

4.º motor, **opcional**. O Qwen3 continua a ser o motor padrão
(`TTS_ENGINE_DEFAULT = "qwen3"`). O VoxCPM2 é o único motor que muda a
emoção na clonagem e é ~2× mais rápido que o Qwen3 nesta máquina (RTF
~1,9–2,2 contra ~4,5–5,7; 1 h de audiolivro ≈ 2,2 h).

### 1. Ambiente

Corre num venv separado, com acesso aos pacotes do ambiente da app (reaproveita
o torch 2.5.1+cu121):

```bash
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe -m venv --system-site-packages D:/Users/filip/miniconda3/envs/voxcpm
D:/Users/filip/miniconda3/envs/voxcpm/Scripts/python.exe -m pip install voxcpm
```

Versões verificadas: `voxcpm 2.0.3`, `torch 2.5.1+cu121`. O `triton-windows`
não é preciso: o `optimize=True` (torch.compile) falha no Windows
(`FileExistsError` no inductor) e sem compile o RTF já é ~2,1–2,4.

### 2. Pesos

`openbmb/VoxCPM2` (~5 GB) fica no cache do Hugging Face (`HF_HOME`; por
omissão `~/.cache/huggingface`). A 1.ª carga a frio com download levou
254 s; a quente, 14–35 s nas medições (uma vez ~116 s com a máquina
ocupada; o timeout é 420 s). O instalador não inclui estes pesos nem o venv.

### 3. Ligação à app

A escolha de voz, o estado de voz e o worker são partilhados com o XTTS
(`tts/clone_base.py`); o que muda entre os dois fica em cada motor.

O motor procura o interpretador nesta ordem: `VOXCPM_PYTHON` (definição ou
variável de ambiente), o Python da app e os ambientes irmãos (`voxcpm`,
`voxcpm2`, `vox-cpm2`), preferindo o que tem o pacote `voxcpm`. Seleciona
**VoxCPM2 (PT-PT por clonagem, com emoção)** nas definições.

- **Saída:** o modelo gera a 48 kHz; o motor converte para 24 kHz (ffmpeg,
  mono, pcm_s16le) antes de aplicar o `pace` (atempo) e gravar o cache.
- **Cache:** próprio (`voxcpm`), com sidecar que exige o motor e a versão
  das instruções; nunca adota WAVs sem sidecar.
- **Vozes:** `cdata["ref_audio"]` já resolvido → âncora própria
  (`anchor_<cid>*.wav`) → banco de vozes (`voice_bank.escolher`) → âncora do
  narrador → referência PT-PT. Sem voz do banco, o narrador é clonado tal e
  qual (sem deslocamento de pitch).

### 4. Instruções de emoção (afinadas)

O VoxCPM2 aceita uma instrução de estilo entre parênteses no início do
texto (modo controlável). As frases foram afinadas por medição de F0 em
duas vozes do banco para não mudarem o timbre:

| Emoção | Instrução |
|---|---|
| joyful | `(gentle warmth, mild amusement, soft voice, same pitch)` |
| sad | `(soft, quiet, sad tone, same pitch and timbre)` |
| angry | `(firm, tense voice, same pitch)` |
| fearful / tense | `(slightly tense, cautious voice, same pitch)` |
| calm | `(calm, relaxed, soft voice, same pitch)` |
| whisper | `(soft whisper, breathy voice, same pitch)` |
| neutral | (sem instrução) |

Medições (homem_45, F0 de referência 93,6 Hz): fearful 389,9 → 109,1 Hz
(+24,7 → +2,7 st); joyful 112,3 → 108,8 Hz (+3,15 → +2,6 st); sad
77,4 → 102,1 Hz (−3,29 → +1,5 st); angry 130,1 → 120,7 Hz (+5,7 → +4,4 st);
calm 93,1 Hz (−0,1 st). Diálogo da mulher_46 com joyful: 311,2 → 189,4 Hz
(+10,2 → +1,6 st). O `whisper` não tem F0 fiável (voz áfona).

### 5. Limitações

- RTF ~1,9–2,2 (sem `torch.compile` no Windows): 1 h de audiolivro ≈ 2,2 h.
- As instruções são frases: o modelo não garante o mesmo pitch em todas as
  vozes/textos. Testado com 2 vozes e 2 frases; `angry` (+4,4 st) e `joyful`
  no homem (+2,6 st) ainda são audíveis.
- Só o modo controlável (clonagem com instrução); o modo Hi-Fi (áudio +
  transcrição) existe no modelo mas ignora a emoção e não é usado.
- O sotaque e a naturalidade dependem da voz de referência (banco/âncora),
  como no XTTS; avaliação final por escuta.
- Comparações completas: `_comparacoes/voxcpm2_qwen3_20261223/`
  (`index.html`, `index_afinado.html`, `resultados*.md`).

### Verificação

```bash
# testes rápidos (fábrica, cache por motor, adaptador, worker)
python -m unittest discover -s test

# smoke real do VoxCPM2 (carrega o modelo, ~15 s + geração)
VOXCPM_TEST=1 python -m unittest test.test_engines.TestVoxcpmSmoke -v
```

## Sotaque de Portugal (PT-PT)

Nenhum dos motores distingue variantes: o Qwen3-TTS tem **um** token de língua
`portuguese` (está na config do modelo: `codec_language_id` sem pt-BR nem
pt-PT), o Kokoro só tem vozes do Brasil e o XTTS tira o sotaque da referência
clonada. Como o livro analisado é uma edição brasileira, a leitura saía do
Brasil. Há duas alavancas.

### 1. Texto (`core/pt_pt.py`)

Antes da síntese, as marcas brasileiras mais audíveis passam a português de
Portugal:

| Antes | Depois |
|---|---|
| “Ele está falando com você.” | “Ele está a falar contigo.” |
| “Fiz isso para você.” | “Fiz isso para ti.” |
| “Pegou o ônibus e comeu sorvete.” | “Pegou o autocarro e comeu gelado.” |
| “o celular / o açougue / a xícara / o tênis” | “o telemóvel / o talho / a chávena / as sapatilhas” |

A análise **não** é reescrita: a conversão acontece na leitura, pelo que o
painel continua a mostrar o texto do livro. Entra no fingerprint do cache, com
`PT_PT_TEXT_VERSION` — mudar uma regra invalida o áudio antigo em vez de o
reaproveitar. Desliga-se com `TTS_PT_PT_TEXT = False` em `config/settings.py`.

Ficou de fora de propósito (exige reescrever o verbo ou o artigo):

- “você” como sujeito → “tu” (o advérbio entre pronome e verbo não se
distingue de um nome por regra cega: “você ainda não sabe”);
- “você” como objeto direto → “não te tenho visto” (colocação do pronome);
- “a gente” → “nós” (mudaria o verbo);
- léxico ambíguo (“bala”, “grama”, “legal”) e o que muda de género
  (“a geladeira” → “o frigorífico”, “o time” → “a equipa”).

Medido na análise real de *Contando Milagres* (5786 segmentos): **578 trechos
mudam (10,0%)**, com o gerúndio 406 → 0, o tratamento atrás de preposição
79 → 0 e o léxico 141 → 0. Ficam 429 ocorrências de “você” (sujeito/objeto),
de propósito.

### 2. Voz (`tts/pt_reference.py`)

Em modo de clonagem o Qwen **ignora o `instruct`** — o sotaque vem todo da
âncora, e as âncoras por descrição herdam o português do modelo. A solução é
dar-lhe uma referência PT-PT real:

```bash
# com uma gravação tua (melhor: timbre e sotaque de quem falou)
python tools/pt_pt_referencia.py --wav minha_gravacao.wav

# ou com uma voz pt-PT instalada no Windows (timbre sintético, sotaque europeu)
python tools/pt_pt_referencia.py --listar
python tools/pt_pt_referencia.py --voz-windows --genero masculino
```

O ficheiro fica em `voices/_ptpt/referencia.wav` (8-30 s, mono 24 kHz, nível
normalizado). A partir daí:

- o **narrador** clona a referência tal e qual;
- cada **personagem** recebe uma cópia da referência deslocada em pitch
  (determinística pelo nome e género, +4,5 a +6 semitons para feminino, −1,5 a
  −3 para masculino), aplicada à âncora — uma vez por personagem, não por
  segmento;
- o painel mostra **🇵🇹 sotaque PT-PT** no estado da voz;
- trocar a referência (ou o deslocamento, via edição da descrição) invalida o
  cache e regera o áudio.

A voz escolhida pelo utilizador (WAV que não é uma âncora da app) nunca é
substituída. Desliga-se com `TTS_PT_REFERENCE = False`.

Limitação: a referência do Windows (Duarte, Raquel, Joaquim) é síntese — o
sotaque é europeu, o timbre é sintético. Uma gravação de 15 s de um falante
PT-PT é sempre melhor. As vozes “... Online” precisam de rede e são saltadas
quando falham. O Kokoro continua de fora: não tem vozes PT-PT, só o texto lhe
chega.

## Verificação

```bash
# testes rápidos (fábrica, cache por motor, adaptador, worker)
python -m unittest discover -s test

# smoke real (carrega o modelo, ~40 s)
XTTS_TEST=1 python -m unittest discover -s test -p "test_engines.py" -v
KOKORO_TEST=1 python -m unittest discover -s test -p "test_engines.py" -v
```

Resultado nesta máquina (RTX 3090): 34 testes OK (2 deles smoke reais, com
`XTTS_TEST=1 KOKORO_TEST=1`); amostras PT-PT geradas a partir de
`anchor_narrator.wav` e `anchor_clyde_griffiths.wav` (em
`temp_audio_chunks/amostra_xtts_*.wav`), cache a bater na segunda execução,
M4B AAC 24 kHz mono exportado pelo `create_m4b` sem alterações.
