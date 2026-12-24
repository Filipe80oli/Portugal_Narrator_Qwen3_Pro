# 🔊 Guia da Pasta de Sons — Modo Cinema

## Estrutura recomendada

```
sounds/
├── nature/
│   ├── rain_heavy.wav
│   ├── rain_light.wav
│   ├── thunder.wav
│   ├── wind.wav
│   ├── sea_waves.wav
│   ├── fire_crackling.wav
│   ├── birds.wav
│   └── forest_ambient.wav
├── city/
│   ├── traffic.wav
│   ├── crowd_busy.wav
│   ├── crowd_murmur.wav
│   ├── sirens.wav
│   ├── cafe_ambient.wav
│   └── clock_bell.wav
├── interior/
│   ├── door_open.wav
│   ├── door_close.wav
│   ├── door_knock.wav
│   ├── footsteps_wood.wav
│   ├── footsteps_stone.wav
│   ├── glass_break.wav
│   ├── clock_ticking.wav
│   ├── fire_crackle.wav
│   └── chair_creak.wav
├── action/
│   ├── explosion.wav
│   ├── gunshot.wav
│   ├── sword_clash.wav
│   ├── horse_gallop.wav
│   └── scream.wav
└── music/
    ├── dramatic.wav       ← loops de música de fundo
    ├── tense.wav
    ├── romantic.wav
    ├── sad.wav
    ├── happy.wav
    ├── mystery.wav
    ├── peaceful.wav
    └── epic.wav
```

## Onde obter sons gratuitos

- **Freesound.org** — grande biblioteca CC (requer conta gratuita)
- **ZapSplat.com** — efeitos sonoros gratuitos
- **Pixabay Audio** — sem necessidade de atribuição
- **BBC Sound Effects** — https://sound-effects.bbcrewind.co.uk

## Requisitos técnicos

- Formato: **WAV** (recomendado), MP3, OGG ou FLAC
- Sample rate: qualquer (FFmpeg converte automaticamente para 24kHz)
- Duração: loops de música devem ter pelo menos 10 segundos

## Como o Modo Cinema funciona

1. **Análise:** O Ollama lê cada segmento de texto e identifica sons implícitos
   ("começou a chover" → `rain`, "a porta bateu" → `door_close`)

2. **Correspondência:** A aplicação procura o ficheiro mais próximo na pasta `sounds/`
   usando correspondência exacta → parcial → fuzzy

3. **Timeline:** os eventos são convertidos numa matriz temporal absoluta
   (`<título>.cinema.json`, ao lado do M4B). A música é um **leito contínuo**:
   cada cue continua até ao cue seguinte e o ficheiro é repetido (loop) até
   encher a janela, por isso há música do primeiro ao último segundo do livro.
   O estilo **só muda quando a análise o indica** (um cue novo, com crossfade
   de 6 s); `silence` é a única indicação que cala a música. Os SFX ficam com
   start/end exatos, incluindo `before` / `during` / `after`.

   No export de *Contando Milagres* (31,5 min) a música cobria 15,4 min (49%) e
   deixava 8 buracos, o maior com 2,4 min no fim do livro; com o leito contínuo
   passou a 31,5 min (100%), sem buracos e com 28 trechos em vez de 31.

   Os cues de som acompanham a **velocidade da narração**: posição e duração
   são multiplicadas por `1 / pace`, onde `pace` é o do segmento × a
   velocidade global do slider (com o mesmo limite 0.5–2.0 dos motores).
   A 0.8x tudo o que acontece dentro de um segmento cai ~25% mais tarde e
   dura ~25% mais, pelo que um trovão continua a bater na mesma palavra;
   `before` continua a acabar quando a voz começa e `after` continua a entrar
   quando a voz acaba. A duração escalada nunca pede mais áudio do que existe:
   **ambiências** (chuva, vento, mar, fogo) repetem o ficheiro até encher a
   janela e **impactos** ficam limitados ao próprio áudio — a timeline não
   acrescenta silêncio.

4. **Mixagem:** FFmpeg aplica a timeline UMA vez no ficheiro final, depois de
   todas as durações de voz serem conhecidas. A música de fundo faz **ducking
   automático** sob a narração/diálogo (baixa enquanto há voz e recupera nos
   silêncios). Deixou de ser misturada segmento a segmento, que era a causa da
   música que "ia e vinha".

   A matriz é renderizada em **janelas de 5 min** (camadas de música e de SFX
   separadas), concatenadas e misturadas com a voz numa última passagem. Um
   livro de 9 h tem ~5600 cues: numa passagem única a linha de comando do
   FFmpeg passava dos 32 mil caracteres que o Windows aceita (`WinError 206`)
   e o `amix` somava milhares de entradas em cada amostra. As janelas são
   cortadas em fronteiras exatas de amostra e o resultado é idêntico ao de uma
   passagem única — há um teste que compara as duas codificações bit a bit.
   Neste CPU são ~15 min para um livro de 9 h (o `sidechaincompress` do
   ducking é a parte mais lenta).

5. **Capítulos:** o M4B leva uma faixa de capítulos com os títulos do índice
   do livro (`toc.ncx`/`nav` do EPUB) e os instantes reais da timeline — o
   leitor de audiobooks passa de capítulo em capítulo e a barra mostra o
   título. O material antes do primeiro capítulo fica como «Abertura». Livros
   sem índice utilizável usam os títulos de secção que foram **narrados**
   (um segmento que seja só «Capítulo 12», «Prólogo», «XIV» ou «Um»), pelo
   que também funcionam em TXT/PDF e com o livro já fora do sítio; os
   instantes são os do próprio segmento. Só quando não há nem índice nem
   cabeçalhos o M4B sai sem capítulos: não se inventam divisões.

   O botão **📖 CAPÍTULOS** mostra a divisão antes de gerar: com uma timeline
   Cinema já exportada deste livro os tempos são os reais; sem ela, são
   estimados a partir do texto (≈17 caracteres por segundo a 1.0x, pausas
   incluídas — a estimativa ficou a ~3% do real no livro de referência). A
   coluna do título é editável: o que se corrigir fica em
   `analyses/<livro>.chapters.json` e é aplicado por posição na exportação
   seguinte, sem tocar nos tempos medidos. Se a divisão entretanto mudar
   (outra edição do livro), a lista é ignorada e o registo avisa — nunca se
   trocam nomes de sítio.

   Cada trecho de música entra em `-stream_loop -1` com a duração exata da sua
   janela: um loop de 2 min cobre 20 min de leito sem silêncio nem corte. Em
   teste, um ficheiro de 5 s repetido durante 3 min manteve o nível constante
   do início ao fim (RMS 0,0178 em 10 s, 60 s, 120 s e 172 s).

   Antes de repetir, o exportador cose a emenda: os ficheiros de música trazem
   fade-in/fade-out gravados (no `peaceful.wav`, ~0,0005 RMS nos extremos
   contra 0,17 no meio), e um `-stream_loop` cru abria um "suspiro" de
   silêncio a cada volta. As duas fades são cortadas e o fim cruza com o
   início (`CINEMA_MUSIC_LOOP_XFADE_S`, 4 s), num WAV derivado guardado em
   `temp_audio_chunks/music_loops/`. Resultado medido: a emenda deixou de cair
   para silêncio (0,0000–0,0002 RMS no fim do ficheiro original → 0,13 no
   derivado) e o salto entre amostras ficou < 0,003 (sem clique). O trecho da
   emenda é alguns dB mais baixo do que o meio da faixa — é o fim natural da
   música, não um buraco — e repete sem nunca calar.

5. **Edição manual:** No painel "Eventos Sonoros Detetados" podes:
   - Alterar o nome do som (ex: `rain` → `rain_heavy`)
   - Ajustar posição: `before` / `during` / `after`
   - Ajustar volume com o slider
   - Ver quais sons foram encontrados (✅) ou não (❌) na DB
   - Ver os efeitos aplicados à voz do falante
   - Clicar em **⬇️ Baixar todos em falta** para procurar no Openverse

## Sons em falta (download automático)

O botão **⬇️ Baixar todos em falta** procura todos os nomes sem ficheiro local na API
pública do [Openverse](https://api.openverse.org/) e guarda-os em `sounds/`
como WAV 24 kHz mono. Só aceita **CC0** e **CC BY**; licenças NC/SA são
rejeitadas. Cada descarregamento fica registado em
`sounds/ATTRIBUTIONS.jsonl` com título, autor, licença e URL de origem —
obrigatório para CC BY e útil para auditoria.

- Descarrega todos os nomes em falta, com pausa entre pedidos; listas grandes podem demorar vários minutos.
- Nomes que não são sons (ex: `voice_jonah`, `thought`, `silence`) são ignorados.
- Se um som for comercialmente sensível, confirma a licença no registo antes
  de publicares o audiolivro.
- A pesquisa usa a API pública; sem rede, o botão apenas reporta os erros e a
  pasta local fica inalterada.

## Biblioteca de efeitos de voz

O Ollama também pode detetar alterações à própria voz — por exemplo, alguém
ao telefone, uma voz robótica ou uma voz que ecoa numa gruta. Esses eventos
aparecem no painel como **“Telefone (na voz)”**, **“Robô (na voz)”**, etc., e
não são descarregados como efeitos sonoros. Os nomes técnicos no JSON são:

| Nome | Efeito | Uso típico |
|---|---|---|
| `echo` | Eco | caverna, vale, voz que repete |
| `reverb` | Reverb | sala grande, catedral, pensamento |
| `telephone` | Telefone | voz ao telefone / do outro lado da linha |
| `radio` | Rádio | transmissão, comunicador, broadcast |
| `megaphone` | Megafone | anúncio público, altifalante |
| `robot` | Robô | androide, voz sintética/metálica |
| `chorus` | Coro | várias vozes em uníssono |
| `flanger` | Flanger | voz psicadélica/ondulada |
| `tremolo` | Tremolo | voz a tremer, instável |
| `underwater` | Debaixo de água | voz submersa/abafada |
| `deep` | Voz grave | monstro, demónio, voz grossa |
| `chipmunk` | Voz aguda | esquilo, hélio, desenho animado |

O texto pode sugerir o efeito ("Ele falava ao telefone", "voz robótica",
"debaixo de água"), e o Ollama escolhe o nome técnico. Se o modelo não devolver
nada mas houver uma pista explícita, a app aplica o efeito correspondente por
omissão. Análises antigas com `{"sound": "telephone"}` ou `{"sound": "echo"}`
são migradas automaticamente para `voice_effects` ao carregar.

Na geração, o WAV base do segmento é mantido intacto e é criada uma cópia
temporária com filtros FFmpeg (`aecho`, `highpass`/`lowpass`, `acrusher`,
`aeval`, `chorus`, `flanger`, `tremolo`, `asetrate`/`atempo`, etc.) e um
limitador final. O efeito é aplicado ao falante daquele segmento, antes da
montagem final, e a cópia é apagada com o resto do cache temporário. Se o
FFmpeg falhar, a voz é usada sem efeito e o erro fica no log.

## O efeito entra na palavra da ação (gatilho)

O modelo identifica o som e a posição, mas **não sabe cronometrar**: pedir-lhe
segundos só produzia números inventados. O que ele sabe fazer é copiar a palavra
do texto em que a ação acontece — o **gatilho**. A análise passa a guardar essa
palavra (`trigger`) e o instante sai da posição dela na frase:

```
"Ele levou a mão ao bolso e sacou a arma e disparou."
                                                  ↑ gatilho: "disparou"
```

O tiro deixa de tocar no início do segmento e entra quando a palavra é dita. A
conversão usa o mesmo ritmo que o projeto já usa para estimar durações
(`TTS_CHARS_PER_SECOND`, 15 caracteres/s a pace 1.0) e o instante acompanha a
velocidade global, porque o offset é escalado como o resto do cue.

- Só os cues `during` usam o gatilho; `before` acaba quando a fala começa e
  `after` entra quando ela acaba.
- Ambiências sem ação (chuva, vento, café) mantêm-se no início do segmento.
- O gatilho devolvido pelo modelo é **verificado no texto**: se a palavra não lá
  estiver, procura-se a palavra da ação daquele som em `cinema/sound_triggers.py`
  ("disparou" para um tiro, "bateu" para uma porta, "trovejou" para um trovão).
- Análises antigas, feitas antes disto, não têm gatilho nenhum: ao carregar a
  análise (`backfill_sfx_offsets`) os cues são presos à palavra encontrada no
  texto, sem repetir as horas de análise. Um offset escolhido à mão no painel
  nunca é substituído.
- O alinhamento é aproximado (ritmo médio de fala, não alinhamento forçado);
  o painel mostra o número e continua a deixar afinar.

## Quem grita/ri/chora decide o ficheiro (voz do efeito)

Um grito de mulher, de homem e de criança não são o mesmo som — e o `scream`
genérico da pasta é, na origem, **uma criança de quatro anos a gritar**. Um
homem adulto a gritar saía com voz de bebé. O mesmo vale para o choro e o riso.

O sujeito da frase escolhe a variante, a partir do mesmo gatilho que dá o
instante:

| Texto | Ficheiro |
|---|---|
| "uma mulher gritou" / "ela chorou" / "ela riu" | `scream_woman` / `crying_woman` / `laughter_woman` |
| "ele gritou" / "o homem chorou" / "ele riu" | `scream_man` / `crying_man` / `laughter_man` |
| "o menino gritou" / "o bebé chorou" | `scream_child` / `crying_child` |
| "a mulher gritou" (a gritar sem ser grito) | `shouting_woman` |
| "ele gritou alto" | `shouting_man` |
| sem sujeito no texto | o nome genérico (`scream`, `crying`, `laughter`, `shouting`) |

Os ficheiros vivem em `sounds/action/` e `sounds/geral/`, todos com 24 kHz mono
e licença registada em `sounds/ATTRIBUTIONS.jsonl`.

- A variante só se aplica quando há **palavra de ação** no segmento ("gritou",
  "chorou", "riu", "berrou"): sem ela não há sujeito a quem atribuir a voz, e é
  preferível o genérico a uma escolha ao acaso.
- Se o ficheiro da variante não existir, toca o genérico
  (`SoundDB.find_effect` degrada, não corta o efeito) — e o nome aparece na
  lista de sons em falta, pronto para o download automático.
- Para acrescentar uma variante nova, basta pôr o nome em
  `SOUND_CATEGORIES["voices"]` e o ficheiro em `sounds/`: a escolha é a mesma.

### Como o download automático escolhe estas variantes

A consulta literal ("crying woman sound effect") trazia um *Possessed Laugh* e
"shouting man" uma multidão a festejar. Para as variantes de voz
(`cinema/sound_downloader.py`):

1. procura-se com as palavras por outra ordem ("woman weeping", "male
   laughter", "man yelling") — a consulta literal continua a ser a primeira;
2. só é aceite um resultado cujo **título** diga a ação (`crying`, `sobbing`,
   `weeping`, `laughing`, `shouting`, `screaming`) **e** quem a faz (`man`,
   `woman`, `child`);
3. primeiro tentam-se os títulos com a forma exata da ação ("Crying Man"), e só
   depois os sinónimos — foi isto que descartou as pronúncias do Wikidata
   ("…make the bald man cry");
4. sem candidato aceitável, o som fica em falta: a timeline toca o genérico em
   vez de gravar um áudio errado. É por isso que o download pode dizer “nenhum
   resultado CC0/CC BY” para uma variante.

## Offset manual e instante de cada efeito

No painel de sons (modo Cinema) cada efeito tem dois campos:

| Campo | O que faz |
|---|---|
| **Offset (s)** | segundos de fala até o efeito entrar. `0` = começa com a fala; `3,5` = 3,5 s depois. Só se aplica a `during` — em `before`/`after` o efeito continua ancorado à voz e o campo fica desativado. |
| **Instante** (`→ 00:12,4`) | onde o efeito vai cair na narração, já com o pace do segmento e a velocidade global aplicados. `≈` significa que o valor é aproximado (ainda há segmentos por gerar antes deste); sem `≈` é o instante real. |

- O offset é contado no **tempo natural do texto** e escalado pela velocidade
da narração: a 0.8x um offset de 3 s cai aos 3,75 s e o som dura 25% mais.
- Os dois campos ficam sincronizados no evento (`offset_s` e `offset_ms`);
  a timeline prefere os milissegundos da análise, por isso o painel grava
  sempre os dois — um valor antigo em ms nunca anula o que foi escrito à mão.
- O instante mostrado sai da **mesma função** que o exportador usa
  (`cinema.timeline.cue_timing`): o painel não cronometra nada por conta própria.
- A precisão depende do que já estiver gerado: com as vozes em cache à
  velocidade atual o instante é exato; para os segmentos por gerar usa-se a
  estimativa de leitura (15 caracteres/s a pace 1.0) e o rótulo passa a `≈`.
  A pré-visualização mede a duração de cada WAV lendo só o cabeçalho RIFF
  (`wav_header_duration`), ~0,1 ms por ficheiro; a medição é refeita depois de
  cada geração, já na thread de trabalho, para o painel não congelar.
- Re-analisar os sons **descarta os offsets manuais** (a análise nova traz cues
  novos). O `pause_ms`/pausas continuam em segundos absolutos, sem escalar.

## Ajustes da timeline

Em `config/settings.py`:

| Constante | Omissão | Efeito |
|---|---:|---|
| `CINEMA_MUSIC_CONTINUOUS` | `True` | música do primeiro ao último segundo: as lacunas entre cues são preenchidas pela faixa que está a tocar. `False` volta ao comportamento antigo |
| `CINEMA_MUSIC_DEFAULT_STYLE` | `peaceful` | estilo do leito quando o livro **não tem um único** cue de música (nunca substitui uma indicação da análise) |
| `CINEMA_MUSIC_SILENCE_CUES` | `silence`, `none`, `stop`… | cues que mandam calar a música no modo contínuo |
| `CINEMA_MUSIC_BRIDGE_S` | 45 s | **só com `CONTINUOUS=False`**: cobre gaps até este valor com a música anterior |
| `CINEMA_MUSIC_CROSSFADE_S` | 6 s | crossfade de potência constante ao mudar de faixa/estilo |
| `CINEMA_MUSIC_FADE_S` | 3 s | fade in/out quando há uma paragem real |
| `CINEMA_MUSIC_MIN_SPAN_S` | 2 s | descarta blips de música mais curtos |
| `CINEMA_MUSIC_LOOP_XFADE_S` | 4 s | crossfade da emenda quando a faixa é repetida para encher um trecho |
| `CINEMA_SFX_FADE_IN_S` / `_OUT_S` | 0,05 / 0,35 s | anti-clique dos efeitos de impacto |
| `CINEMA_SFX_AMBIENCE_FADE_IN_S` / `_OUT_S` | 1,2 / 1,8 s | entrada/saída de chuva, vento, mar, fogo… |

### Música sempre presente

Com o leito contínuo (`CINEMA_MUSIC_CONTINUOUS = True`, omissão) o
comportamento é:

- **Começa no segundo zero** — se o primeiro cue só aparece mais tarde, a
  faixa desse cue recua até ao início.
- **Não pára nas lacunas** — a faixa que está a tocar continua, repetida, até
  ao cue seguinte. Só muda quando a análise indica outro estilo.
- **Acaba no último sample** — o último cue estica-se até ao fim do áudio (o
  fade de saída de 3 s fecha o livro).
- **`"music": "silence"`** (ou `none`, `stop`, `quiet`) é a única indicação
  que interrompe o leito; o cue seguinte volta a levantá-lo. Sem isto não
  haveria forma de ter silêncio no modo contínuo.
- **Sem cues nenhuns** — usa-se `CINEMA_MUSIC_DEFAULT_STYLE` em todo o livro;
  se o ficheiro não existir em `sounds/music/`, o log e o resumo dizem que
  falta e não se inventa música.
- **Cue com ficheiro em falta** — não abre um buraco: a faixa anterior
  continua e o estilo em falta fica em `missing_music`.

O `stats` do `.cinema.json` passa a trazer `music_coverage` (fração do livro
com música), `music_silence_seconds`, `music_continuous` e
`music_default_style`, para se poder auditar a decisão.

A música da timeline é encadeada com `acrossfade` (curva `qsin`, potência
constante): cada mudança de estilo sobrepõe no máximo duas faixas e não há
o vale de ~3 dB das fades lineares antigas. Os efeitos de impacto levam um
fade curto para não estalarem no corte; as ambiências contínuas entram e
saem com fades longos. O JSON da timeline permite inspecionar ou pós-processar
os cues noutra ferramenta; o M4B é sempre gerado a partir dele. Cada span
grava a velocidade usada na exportação (`narration_speed` e, por efeito,
`time_scale` e `loop`), o que permite auditar depois porque é que um som
caiu naquele instante.

## Volumes sugeridos

| Elemento   | dB sugerido | Notas                         |
|------------|-------------|-------------------------------|
| Voz        | 0 dB        | referência                    |
| SFX leves  | -8 a -12    | porta, passos, relógio        |
| SFX fortes | -3 a -6     | trovão, explosão              |
| Música     | -18 a -25   | fundo subtil                  |
