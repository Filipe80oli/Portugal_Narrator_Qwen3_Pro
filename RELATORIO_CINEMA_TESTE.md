# 🎬 Relatório — teste do modo Cinema

Livro analisado: **Uma promessa para toda a vida — Nicholas Sparks**
Análise usada: `analyses/Uma promessa para toda a vida - Nicholas Sparks.analysis.json`
Áudio de teste: `temp_audio_chunks/seg_*.wav` (216 segmentos)

## O que estava a acontecer

- 216 segmentos, **89 com música** detetada.
- A música era misturada **dentro de cada segmento** (`mix_music_under_segment`),
  com `amix duration=first`: o ficheiro musical era cortado no fim da voz.
- No segmento seguinte, se não houvesse evento de música, havia silêncio; se
  houvesse, a faixa recomeçava do início. Daí o efeito de "música que vai e vem".
- Os gaps entre cues musicais chegavam a **40,5 s**.
- A posição `before`/`during` dos SFX era lida, mas o `during` ignorava
  `offset_ms`; os sons ficavam todos no início do segmento.
- O fuzzy da SoundDB (limiar 0,5) marcava falsos positivos: `pen_scratch`
  resolvia para `fire_crackle`, `nostalgic` para `traffic`. Os sons errados
  apareciam como ✅ e nunca entravam na lista de faltantes.

## O que mudou

### Timeline global

Novo módulo [cinema/timeline.py](cinema/timeline.py):

- converte os eventos por segmento numa matriz absoluta;
- funde a mesma faixa em segmentos consecutivos e cobre gaps até 45 s;
- faz crossfade de 4 s quando muda a faixa/estilo;
- calcula start/end absolutos para `before`, `during` (com offset) e `after`;
- ignora nomes que não são sons reproduzíveis;
- guarda tudo em `<título>.cinema.json`, ao lado do M4B.

O exportador [tts/exporter.py](tts/exporter.py) aplica a matriz **uma única vez**,
depois de todas as durações de voz serem conhecidas: música contínua, ducking
por sidechain e SFX atrasados com `adelay`. Já não há mistura por segmento.

### Resultado medido neste livro

| Métrica | Antes | Depois |
|---|---:|---:|
| Cues / trechos de música | 89 segmentos | 55 trechos contínuos |
| Cobertura musical | intermitente | **98,6 %** (1640,8 s de 1664,3 s) |
| Maior gap musical | 40,5 s | 16,4 s (só no início) |
| Render completo | por segmento | 1 passagem, 20,8 MB |
| Duração do render | — | 1664,252 s (esperado 1664,3 s) |
| Pico / RMS | — | 0,984 / 0,0898, sem clipping |

O render de validação foi feito numa pasta temporária, com o título
`Teste Cinema Timeline`; o M4B original **não foi substituído**.

### Sons em falta

- [cinema/sound_downloader.py](cinema/sound_downloader.py) procura no
  Openverse (CC0 / CC BY), descarrega, converte para WAV 24 kHz mono e regista
  a atribuição em `sounds/ATTRIBUTIONS.jsonl`.
- Há um botão **⬇️ Baixar sons em falta** (lote, máx. 20) e um **⬇️** por
  evento não encontrado, nas duas GUIs.
- Teste real: `pen_scratch` foi descarregado (CC0, 54,7 s) e convertido com
  sucesso; o registo de atribuição foi criado.
- O prompt de análise passou a listar apenas sons existentes e a rejeitar
  descrições como `voice_jonah`, `speech_*`, `thought` ou `silence`.

Neste livro havia **169 eventos SFX reproduzíveis**, dos quais 56 tinham
ficheiro local e 82 nomes únicos faltavam. O botão de download resolve esses
nomes sem bloquear a geração.

## Como ouvir a correção

1. Abre a análise do livro (ou usa a que já está carregada).
2. Opcional: clica em **🔊 Re-analisar Sons** para aplicar o prompt novo.
3. Clica em **2️⃣ GERAR AUDIOBOOK**.
4. Confirma que aparece:
   - `🎵 Timeline: N trecho(s) de música contínua (...)`
   - `🗺️ Matriz temporal guardada: <título>.cinema.json`
5. O novo M4B substitui o anterior com o mesmo título; guarda uma cópia do
   antigo se quiseres comparar.

## Limitações

- A música continua a depender dos cues que o Ollama deteta; a timeline
  melhora a continuidade, não inventa uma banda sonora para trechos sem
  qualquer evento musical.
- O download usa a API pública do Openverse; sem rede não há downloads.
- Licenças CC BY exigem atribuição. O registo é guardado, mas a decisão de
  publicação comercial continua a ser do utilizador.
- Livros com milhares de cues podem aproximar-se do limite de linha de
  comando do sistema; o render de 126 inputs deste teste passou sem problemas.
