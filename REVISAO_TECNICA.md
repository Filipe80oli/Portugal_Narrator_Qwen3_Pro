# Revisão Técnica — Portugal Narrator Qwen3 Pro

**Data:** 2026-10-25  
**Âmbito:** revisão de código, correção de bugs críticos, verificação e recomendação de modelo LLM para RTX 3090 24 GB.  
**Ambiente:** Windows 11, Python 3.11 (conda `qwen3-tts`), Ryzen 7 5700X3D, 32 GB RAM, RTX 3090 24 GB, Ollama 0.40.7.

> **Nota (2026-10-28):** as duplicações apontadas no §6 já foram resolvidas. `test/app.py`,
> `test/engine.py`, `core/name_mapper.py`, `core/text_splitter.py` e `tts/validator.py`
> foram retirados do projeto (ficaram em `L:\\laboratorio\\_Portugal_Narrator_obsoleto_2026-10-28`).
> O resto do relatório mantém-se como registo do estado em 2026-10-25.

---

## 1. Resumo executivo

O projeto funciona e já produziu um audiobook de 1,3 GB, mas o pipeline tinha **falhas silenciosas de correção** (cache de áudio global, velocidade ignorada, âncoras de voz presas à primeira descrição, pausas de capítulo perdidas ao recarregar) e alguns **riscos de perda de texto** (parágrafos de diálogo gigantes enviados inteiros ao Ollama, contexto mal dimensionado). Corrigi 27 problemas (8 críticos), adicionei 18 testes de regressão e deixei documentados os riscos que exigem decisão de produto.

Estado da verificação:

| Verificação | Resultado |
|---|---|
| `python -m compileall core ui tts cinema config main.py` | ✅ OK |
| `test/test_regressions.py` (18 testes) | ✅ 18/18 |
| Import de `ui.app` no ambiente real | ✅ OK |
| Inferência Ollama (medição de tok/s) | ⚠️ não conclusiva (ver §4) |

---

## 2. Bugs corrigidos

### 2.1 Críticos (produziam áudio errado ou perdiam conteúdo)

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 1 | `tts/engine.py` | **Cache de áudio global e cego ao texto.** `seg_00000.wav` era reutilizado em qualquer livro e em qualquer texto novo; a função `is_segment_cached(i, text)` recebia o texto mas ignorava-o. Gerar um segundo livro reutilizava as vozes do primeiro. | Cache com namespace por livro (`cache_owner.json` + `book_<hash>/`), sidecar `.meta.json` por segmento com fingerprint de texto+voz+velocidade e validação. O cache histórico é adotado apenas se os textos do antigo `segment_metadata.json` corresponderem ao livro atual; caso contrário fica isolado. |
| 2 | `tts/engine.py` | **Âncora de voz presa à primeira descrição.** `anchor_<cid>.wav` não dependia da descrição; editar a voz no painel não tinha efeito. | Nome passou a `anchor_<cid>_<hash8(descrição)>.wav`. |
| 3 | `ui/app.py` + `tts/engine.py` | **O slider “Velocidade Global” não fazia nada.** `pace` era calculado e passado a `clone_with_emotion`, mas nunca usado; além disso era multiplicado por 0,8 (comportamento nunca aplicado). | `_apply_pace()` aplica `ffmpeg atempo` (preserva pitch) após validação; o fator 0,8 foi removido para não alterar o resultado por omissão. |
| 4 | `core/ollama_analyzer.py` | **Parágrafos de diálogo nunca eram divididos.** Qualquer parágrafo com `"`, `«`, `»` ou `—` ia inteiro para o Ollama, mesmo com 20–30k caracteres → prompt acima de `num_ctx` → truncagem silenciosa e perda de texto. | Todos os parágrafos acima de `max_chars` são divididos em fronteiras de frase, com corte por palavras em frases gigantes. |
| 5 | `core/ollama_analyzer.py` | **Estimativa de contexto errada.** `estimated_response_tokens = max(4096, chars * 2)` pedia 16 000 tokens de output para um bloco de 8 000 caracteres e forçava `num_ctx=16384` em todos os blocos — 4 GB só de KV cache no `qwen3:32b`, forçando offload para CPU. | Estimativa realista (≈1,3× os tokens de input), `num_ctx` adaptativo 8192/12288/16384 e `num_predict` limitado a `num_ctx - prompt - 256` (evita JSON truncado por falta de contexto). |
| 6 | `core/text_normalizer.py` | **O travessão de diálogo era destruído** (`—` → `-`) antes de `_smart_segment_splitter`, `analysis_reviser` e `fix_known_errors`, que procuram `—`. Falas com travessão ficavam como narração e nunca eram revistas. | `—` é preservado; só o en-dash `–` vira hífen. |
| 7 | `core/text_normalizer.py` | **Números partidos:** `1.000` → `1. 000`, `3,14` → `3, 14`. | A inserção de espaço após pontuação já não se aplica a dígitos. |
| 8 | `core/ollama_analyzer.py` | **Pausas de capítulo apagadas ao carregar uma análise.** `sanitize_segments()` descartava segmentos com `text == ""`, que são exatamente os `is_chapter_break`. | Segmentos de pausa são preservados com `pause_ms` e `is_chapter_break`. |

### 2.2 Importantes

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 9 | `ui/app.py` | **Atalho “todos em cache” não criava o M4B.** Chamava `_concatenate_and_finish(..., audio_seq=[])` e terminava. | Monta a sequência a partir do cache (incluindo mixagem Cinema) antes de concatenar. |
| 10 | `ui/app.py` | **Cinema: segmentos em cache saltavam a mixagem** — o audiobook saía sem efeitos/música nos segmentos já gerados. | Mixagem aplicada também no ramo de cache. |
| 11 | `ui/app.py` | **Tkinter lido de threads de trabalho** (`speed_slider.get()`, `entry_title.get()`, `_desc_entry.get()`, `_name_var.get()`). Comportamento indefinido/bloqueios. | `_snapshot_ui_state()` copia tudo na thread principal antes de lançar a thread; o worker usa apenas dados simples. |
| 12 | `ui/app.py` | **`from pymupdf.mupdf import cdata`** — import privado, não usado, e obrigava a ter PyMuPDF só para arrancar a UI. | Removido. |
| 13 | `core/extractor.py` | **PDF anunciado na UI mas rejeitado** por `extract_text()` apesar de PyMuPDF estar nas requirements. | `_extract_pdf()` com reconstrução de parágrafos e hifenização. |
| 14 | `core/analysis_reviser.py` | **`find_missing_text` em O(parágrafos × segmentos)** — para 5k parágrafos × 10k segmentos eram ~50 M comparações de strings longas, na thread da UI. | Pesquisa em texto concatenado (substring em C) + conjunto exato. Teste com 2 000 parágrafos corre em <0,1 s. |
| 15 | `core/analysis_reviser.py` | **Revisão só dos primeiros 200 segmentos**, deixando o fim do livro sem revisão. | Amostragem uniforme em todo o livro. |
| 16 | `tts/engine.py` | **Pitch-shift ffmpeg assumia 44,1 kHz** num áudio de 24 kHz, alterando também a duração; faltava `aresample`. | Lê o sample rate real, aplica `asetrate` + `aresample` + `atempo`. |
| 17 | `tts/engine.py` | **`ref_text` inventado em clonagem de WAV do utilizador** (`ref_text=ANCHOR_TEXT`), corrompendo a clonagem. | Sem transcrição → `x_vector_only_mode=True`. |
| 18 | `tts/engine.py` | **`save_segment_metadata` era chamado com argumentos trocados** e reescrevia um JSON global por segmento (O(n²) de I/O). | Sidecar por segmento, assinatura correta. |
| 19 | `cinema/mixer.py` | **`position` (before/during/after) era ignorada**; `amix` normalizava e baixava a voz ~6 dB; loop de música de 1,84 s (44100 amostras a 24 kHz). | `adelay` para “after”, `normalize=0`, `-stream_loop -1` no input de música. |
| 20 | `tts/exporter.py` | **Título com `:`/`?` quebrava o ffmpeg**; apóstrofo no caminho fechava a lista de concat; output dependia do CWD. | `safe_filename()`, escape `'\''`, output em `OUTPUT_DIR`, `-movflags +faststart`. |
| 21 | `config/settings.py`, `ui/settings_window.py` | **Paths relativos ao CWD.** Arrancar por atalho/IDE a partir de outra pasta criava `analyses/`, `temp_audio_chunks/` e `user_settings.json` no sítio errado. | `PROJECT_ROOT` absoluto e paths derivados. |
| 22 | `core/analysis_cache.py` | **Save não atómico**: um crash a meio truncava a análise boa; sem backup. | Escrita atómica (`tmp` + `os.replace`) + `.json.bak`. |
| 23 | `core/analysis_cache.py` | **Hash só do início/fim do livro** (50k + 10k) — dois livros com o mesmo arranque colidiam. | MD5 do texto completo. |
| 24 | `core/ollama_utils.py` | **App morria no arranque** se o Ollama demorasse >2 s a responder a `/api/tags` (ex.: a carregar um modelo de 18 GB): só `ConnectionError` era apanhado, não `ReadTimeout`. | Timeout passa a significar “servidor vivo, mas ocupado” e a app continua. |
| 25 | `core/ollama_analyzer.py`, `analysis_reviser.py`, `ollama_utils.py`, `cinema/sound_analyzer.py` | **Modelos com raciocínio (Qwen3.x/gemma4) gastavam `num_predict` a “pensar”** e podiam devolver `response` vazio → JSON inválido, retries e análise lenta. | `"think": false` em todos os pedidos ao Ollama. Medido: com thinking, `Qwen3.6:27b` devolveu `response=""` com 8 tokens gastos; sem thinking, `"ok"` em 27 ms. |
| 26 | `ui/app.py` | **Chave de cache instável.** A chave era calculada antes de `ensure_anchor()` (sem `ref_audio`) mas gravada no sidecar depois (com o caminho da âncora), pelo que nunca coincidia e todo o áudio era regenerado na execução seguinte. | Chave calculada uma única vez por execução, com a âncora ignorada (o caminho deriva da descrição) e incluindo emoção/pace. |
| 27 | `ui/app.py` | **Estado do livro anterior sobrevivia à seleção de outro livro.** `raw_text`, segmentos e personagens não eram limpos; carregar a análise do livro novo validava o hash contra o livro antigo e calculava o namespace de cache a partir do texto errado. | `select_file()` limpa o estado; `_load_analysis_data()` sincroniza `file_path` a partir de `book_file`. |

### 2.3 Vozes (PT-PT e âncoras)

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 28 | `core/voice_profile.py` + `core/ollama_analyzer.py`, `core/post_processor.py`, `ui/app.py` | **Descrições de voz inúteis ou contra a regra PT-PT**: "sotaque não especificado", "sotaque neutro", "sotaque americano padrão" (a análise é toda em português de Portugal), "tom não especificado", e o nome da personagem entre parênteses — "Voz neutra, português de Portugal, tom neutro. **(Jovem Boné)**" não é característica de voz. Os placeholders ficavam sem género, o que cai sempre na voz masculina de recurso. | Módulo único (`core.voice_profile`): PT-PT por omissão (só uma personagem explicitamente brasileira mantém "português do Brasil"), frases ocas substituídas por "português de Portugal"/"tom neutro", nome entre parênteses removido e género inferido do nome/ID quando é inequívoco. Aplicado no prompt da Fase 1, no pós-processamento e ao carregar uma análise (que grava a correção com `.json.bak`). CLI: `tools/normalizar_vozes.py`. |
| 29 | `tts/engine.py`, `ui/app.py` | **Âncora presa à descrição antiga.** Com `ref_audio` preenchido, `ensure_anchor()` saía antes de gerar (`if cdata["ref_audio"] and ref_text is not None: return`) e a geração nem chamava o método para personagens com referência válida: mudar a descrição — ou normalizar as vozes para PT-PT — deixava o áudio com as características velhas para sempre. | `is_anchor_stale()` compara o hash no nome da âncora com o da descrição atual; a âncora obsoleta é largada e regerada (um WAV do utilizador nunca é tocado). A geração inclui as desatualizadas, há ação explícita "🔁 Regerar Âncoras" nas duas GUIs e CLI `--ancoras [--limpar]`. As cópias em `voices/` saem para `obsoletas/` em vez de serem apagadas. |

| 30 | `tts/engines.py`, `tts/engine.py`, `tts/xtts_engine.py`, `tts/kokoro_engine.py`, `ui/app.py`, `ui/character_panel.py`, `ui/qt_app.py` | **O painel de 56 vozes não dizia quais estão bem.** O estado da voz só se descobria a gerar.** Âncora obsoleta, em falta ou por criar, e o motor que ia sintetizar cada voz, só apareciam no registo durante a geração — já depois de o problema existir. | Cada motor passa a responder `voice_status(cid, cdata)` (`✅ âncora pronta`, `🔁 obsoleta`, `🌱 por criar`, `⚠️ ficheiro em falta`, `🎤 voz escolhida` no Qwen; âncora própria/narrador/nada no XTTS; voz do catálogo no Kokoro). O controlador junta o motor ativo (`voice_status_for`) e as duas GUIs mostram o chip `estado · motor` no painel de personagens; editar a descrição marca a voz como obsoleta de imediato (antes de gerar). O elenco passa a vir ordenado e agrupado por gravidade (`VOICE_STATE_ORDER`: obsoleta → em falta → por criar → … → pronta), com cabeçalho de contagem por grupo; dentro do grupo mantém a ordem do livro, pelo que com todas as vozes prontas o painel fica igual à análise. |

| 31 | `ui/qt_app.py`, `ui/character_panel.py` | **O painel antigo escrevia no elenco novo.** Ao carregar outro livro, as linhas do painel anterior continuavam visíveis até ao redesenho; ao sincronizar os campos com os dados (o que faz o estado da voz, e agora também qualquer redesenho), os campos dessas linhas escreviam nome e descrição no elenco novo sempre que o id coincidia entre livros (`narrator`, `casey`…). | Cada linha passa a guardar de que `cdata` foi desenhada (`"cdata": cdata`); valores de uma linha que não pertence ao elenco atual são ignorados. Na GUI Tk isto nunca acontecia: lá o widget vive dentro do próprio `cdata`, pelo que um elenco novo não tem widgets para ler. |

### 2.4 Cinema — os sons seguem a velocidade da narração

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 32 | `cinema/timeline.py`, `tts/exporter.py`, `ui/app.py` | **Os cues de som ignoravam a velocidade da narração.** A voz é esticada por segmento (`atempo` no Qwen, `speed` no Kokoro/XTTS), mas o `offset_ms` e a `duration` dos efeitos vinham da análise em tempo natural: a 0.8x um trovão marcado para os 3 s deixava de cair na palavra que o justificava, e as ambiências ficavam curtas em relação à cena (com cauda de silêncio acrescentada no fim). | `build_cinema_timeline(..., narration_speed=...)` multiplica cada cue por `segment_time_scale` = `1 / clamp(seg.pace × velocidade global, 0.5, 2.0)` — o mesmo clamp que os motores aplicam, para a timeline corresponder ao áudio gerado. `before` continua ancorado ao início da voz e `after` ao fim. A duração escalada nunca pede mais áudio do que o ficheiro tem: ambiências contínuas ganham `loop` (o exportador repete-as com `-stream_loop -1`) e impactos ficam limitados ao próprio áudio, o que elimina o silêncio que era acrescentado no fim. O JSON grava `narration_speed` e, por cue, `time_scale` e `loop`. |

### 2.5 Cinema — o offset de cada efeito à mão

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 33 | `cinema/timeline.py`, `ui/app.py`, `ui/sound_panel.py`, `ui/qt_app.py`, `ui/sound_preview.py` | **O modelo não sabe cronometrar.** A análise devolve o som, a posição e a duração, mas nenhum offset: todos os `during` caíam no início da fala (confirmado na análise real — 238 cues, offset 0 em todos), pelo que um trovão podia tocar na palavra errada e não havia forma de o corrigir sem editar o JSON à mão. E mesmo com o offset certo em mãos, o utilizador não tinha como saber em que instante do audiolivro o efeito ia cair. | Cada efeito ganha um campo **offset (s)** no painel das duas GUIs, gravado em `offset_s` **e** `offset_ms` (`set_sfx_offset`) para que um valor antigo da análise nunca anule o que foi escrito à mão; fica desativado em `before`/`after`, onde a âncora é a voz. O instante aparece ao lado (`→ 00:12,4`, `≈` quando aproximado) e sai da mesma regra do exportador (`cue_timing`, partilhada por `build_cinema_timeline` e pelo painel), não de uma conta paralela. A matriz de referência vem de `sound_cue_preview()`: durações reais dos WAV já gerados **à velocidade atual** (validadas pelo sidecar, para não medir áudio de outra velocidade) e estimativa de leitura para o resto — do primeiro segmento estimado para a frente o instante passa a `≈`. Cada cue da timeline passa a gravar também `cue` e `voice_offset`, que é o que o painel mostra. O tempo de medição caiu de ~5 ms para ~0,15 ms por ficheiro (`wav_header_duration` lê só o cabeçalho RIFF, com salto de chunks `LIST`/`fact`), e a medição depois de gerar corre na thread de trabalho para o painel não congelar. |

### 2.6 Vozes — nivelamento de volume (EBU R128)

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 34 | `tts/loudness.py` (novo), `ui/app.py`, `config/settings.py`, `ui/settings_window.py`, `ui/qt_settings.py`, `tools/nivelar_volume.py` (novo) | **Cada voz saía com uma altura diferente.** Nada nivelava o áudio: o `validate_audio()` só verifica RMS mínimo/máximo, não o nível. Medido na cache real de âncoras do Qwen: `narrator` -17,6 LUFS, `audrey` -19,3, `clyde_littleton` -22,9 e `tanner_hughes` **-31,3** — 13,8 LU de amplitude entre a voz mais alta e a mais baixa, o que obriga a mexer no volume a cada troca de fala (e o mesmo acontece entre segmentos da mesma voz). | Módulo único (`tts.loudness`): medidor EBU R128 próprio (filtro K do BS.1770, janelas de 400 ms com 75 % de sobreposição, gates de -70 LUFS e -10 LU, pico com 4x de sobreamostragem) e nivelamento por **ganho constante** aplicado a cada segmento que entra na exportação — novos e já em cache (`AudiobookController._level_voice`, nos três caminhos da geração, incluindo o atalho "tudo em cache"). Sem compressor/AGC (o `dynaudnorm` bombearia a respiração), sem mudar o número de amostras (a matriz temporal do Cinema e os sidecars ficam válidos) e com escrita atómica no próprio WAV de cache, pelo que a segunda passagem não reescreve nada. Limites derivados do áudio: teto de true peak de -1,5 dBFS e corte máximo de 18 dB por passagem; quando o pico impede chegar ao alvo, o log di-lo com o motivo (`leveling_limits`). Alvo e interruptor nas duas GUIs (`tts_loudness_target_lufs`, `tts_loudness_enabled`), e `tools/nivelar_volume.py` para corrigir o áudio já gerado sem regenerar (relatório por voz, `--aplicar`, `--alvo`, verificação depois). O fundo de ruído de cada segmento é medido e reportado (não decide o ganho): tentar travar o ganho por ele travava as falas curtas, que nem pausas têm para medir. Verificação: o medidor concorda com o `ebur128` do FFmpeg a ±0,03 LU em voz real, e a dispersão de duas vozes reais passou de 12,2 para **0,7 LU** (a segunda ficou no teto de pico) sem alterar a duração. |

### 2.7 Higiene

- `requirements.txt` reescrito: versões testadas, `librosa` e `aiohttp` que faltavam, removidos `pathlib` (stdlib) e `tkinterdnd2` (não usado), notas para Torch/CUDA, Rubber Band e `flash-attn`.
- `.gitignore` criado: `__pycache__`, `*.pyc`, `temp_audio_chunks/`, `analyses/`, `*.m4b`, `*.analysis.json.bak`, lixo do ffmpeg.
- Default de modelo atualizado para `Qwen3.6:27b` e `config/user_settings.json` ajustado.
- Strings de versão da UI unificadas em v1.3.

### 2.8 Vozes — género (a Monica saía com voz de homem)

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 35 | `core/voice_profile.py`, `core/ollama_analyzer.py`, `core/post_processor.py`, `tts/engine.py`, `tts/kokoro_engine.py`, `tts/xtts_engine.py`, `ui/app.py`, `tools/normalizar_vozes.py` | **O género nunca era decidido — era herdado do acaso.** Os motores só distinguem `female`/`male` e tudo o que não reconhecem cai no masculino; a única fonte era a descrição, e o Ollama escreve "Voz neutra, português de Portugal, tom neutro." para quem não tem característica óbvia. Resultado real: **Monica** (personagem feminina, texto: "o nome dela era Monica Hughes", "ela faleceu") saiu com voz masculina, e o mesmo aconteceu a 12 outras personagens femininas dos agradecimentos (Jill Fritzo, Theresa Park, Kara Welsh, Lexi Barta…). "Neutra" é o **tom** — entrega sem expressão —, não a ausência de género; faltava ler essa distinção. | O género passou a ser informação explícita do elenco (`"gender": "feminina"` no `.analysis.json`), com uma ordem de decisão única em `core/voice_profile.py`: **descrição → campo `gender` → nome/ID**. A inferência do nome tem três níveis: palavras de papel/parentesco ("mulher", "irmã", "o rapaz" — palavras completas, por isso "irma" não casa com "irmão"), uma lista de nomes próprios PT e de traduções (Monica, Mónica, Tanner, Audrey…; unissexo como Casey/Alex fica de fora) e a terminação (`-a` feminino, `-o` masculino só no primeiro nome, para não decidir por apelidos como "Fritzo"). A Fase 1 do Ollama passou a pedir o campo `gender` por personagem, com a regra de que uma descrição neutra não o dispensa; o valor é normalizado (`"F"`, `"feminino"`, `"female"`, `"desconhecido"` → vocabulário único) e sobrevive às fusões de duplicados. A descrição só é reescrita quando o género **muda a voz** (`"Voz neutra…"` de uma mulher → `"Voz feminina, português de Portugal, tom neutro."`, mantendo o tom): escrever o masculino, que já é o recurso dos motores, mudava a chave do cache e obrigava a regerar milhares de segmentos sem diferença audível. O género chega aos três motores — prompt do VoiceDesign (`Adult Portuguese woman`), instrução da âncora (`A adult woman.`), voz do catálogo Kokoro e deslocamento de pitch do XTTS. `tools/normalizar_vozes.py` aplica e relata isto numa análise antiga (leitura por omissão). Verificação na análise real de *Contando Milagres*: 13 descrições corrigidas (as 13 femininas que estavam neutras) + 35 entradas só com `gender`, sem tocar em cache; auditoria contra o texto do livro confirma as personagens principais (Monica/ela, Tanner/ele, Dan Hendricks "corretor de seguros", Arlo "o cachorro", Jill "minha nova relações-públicas"). Fica **1 resíduo**: Kim Hovey continua sem género inferível pelo nome ("Kim" é unissexo) — o texto diz "da editora adjunta Kim Hovey; juntas, elas", e o campo `gender` da Fase 1 resolve-o em análises novas; nas antigas, basta pôr `"gender": "feminina"` ou editar a descrição para "Voz feminina, …". |

### 2.9 Cinema — música de fundo sempre presente

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 36 | `cinema/timeline.py`, `config/settings.py`, `tts/exporter.py` (já suportava o loop) | **A música parava onde a análise não a pedia.** Os cues de música existem em ~20% dos segmentos; as lacunas entre eles só eram cobertas até `CINEMA_MUSIC_BRIDGE_S` (45 s). Medido no export real de *Contando Milagres* (31,5 min): **15,4 min de música (49%) e 8 buracos**, um deles de 2,4 min no fim do livro — o final era narrado em silêncio. O pedido é explícito: música durante toda a história, com loop se o ficheiro for curto, a mudar só quando houver indicação. | O leito musical passou a ser contínuo: cada cue continua até ao cue seguinte (o exportador já repetia o ficheiro com `-stream_loop`, agora com a janela certa) e o estilo só muda num cue novo, com o `acrossfade` de 6 s que já existia. O primeiro cue recua ao segundo zero e o último estica-se até ao fim do áudio. Como nada disto pode ser decidido por acidente, três guardas: (a) `"music": "silence"` (ou `none`/`stop`/`quiet`/`no_music`) corta o leito de propósito e o cue seguinte recomeça-o — sem isto não haveria silêncio nenhum; (b) no livro sem um único cue usa-se `CINEMA_MUSIC_DEFAULT_STYLE`, mas se o ficheiro não existir a timeline di-lo em vez de fingir música; (c) um cue cujo ficheiro falte não abre buraco — a faixa anterior continua e o estilo fica em `missing_music`. `CINEMA_MUSIC_CONTINUOUS = False` repõe o comportamento antigo. O `stats` ganhou `music_coverage`, `music_silence_seconds`, `music_continuous` e `music_default_style`. Verificação: a mesma análise e as mesmas janelas de voz passaram de 15,4 min / 48,9% para **31,5 min / 100%** (28 trechos em vez de 31), e um render sintético de 3 min com um ficheiro de música de 5 s manteve o RMS constante (0,0178 aos 10, 60, 120 e 172 s), provando o loop até ao fim. O loop exigiu ainda um segundo arranjo: os ficheiros de música têm fade-in/fade-out gravados (~0,0005 RMS nos extremos contra 0,17 no meio), pelo que repetir o ficheiro tal e qual abria um "suspiro" de silêncio em cada volta. `tts/exporter.py` passa a derivar um WAV sem essas fades e com a emenda cosida por crossfade de 4 s (`CINEMA_MUSIC_LOOP_XFADE_S`), em cache em `temp_audio_chunks/music_loops/`; no `sad.wav` a emenda deixou de ser silêncio (0,0001 → 0,004 RMS, com salto entre amostras de 0,0002, sem clique) e um render real de 5 min com a faixa de 2 min manteve som nas duas emendas (113 s e 229 s), ~8 dB abaixo do meio por ser o fim natural da faixa — mas nunca o buraco de silêncio anterior. |

### 2.10 Portugal — forçar o sotaque PT-PT

| # | Ficheiro | Problema | Correção |
|---|---|---|---|
| 37 | `core/pt_pt.py`, `tts/pt_reference.py`, `tts/engine.py`, `tts/xtts_engine.py`, `tts/kokoro_engine.py`, `config/settings.py`, `tools/pt_pt_referencia.py` | **As vozes saíam do Brasil.** Nenhum motor distingue variantes e nada no código o podia corrigir: na config do Qwen3-TTS há **um** token de língua (`codec_language_id`: `portuguese: 2071`, sem pt-BR nem pt-PT), o Kokoro só tem vozes brasileiras (`pf_dora`, `pm_alex`, `pm_santa`) e o XTTS tira o sotaque da âncora clonada. Pior: em modo de clonagem o Qwen **ignora o `instruct`**, pelo que as instruções "European Portuguese / Never use a Brazilian accent" que já existiam no prompt nunca chegavam ao áudio — o sotaque vinha todo da âncora, gerada por VoiceDesign a partir de uma descrição. E o texto lido era ele próprio brasileiro: a análise de *Contando Milagres* (edição brasileira) tem 508 "você", 406 perífrases gerundivas (“está falando”) e 141 termos de léxico brasileiro. | Duas alavancas. **Texto** (`core/pt_pt.py`): antes da síntese, a perífrase gerundiva passa a `estar a + infinitivo` (com tabela fechada de auxiliares e gerúndios irregulares — `fazendo`→`fazer`, `indo`→`ir`), o tratamento depois de preposição passa a europeu (`para você`→`para ti`, `com você`→`contigo`) e o léxico inequívoco é trocado (`celular`→`telemóvel`, `ônibus`→`autocarro`, `tênis`→`sapatilhas` arrastando o artigo, porque em Portugal é plural). Ficou de fora de propósito o que exige reescrever o verbo ou o artigo: "você" sujeito→"tu" (o advérbio entre pronome e verbo — "você ainda não sabe" — não se distingue de um nome por regra cega), "você" objeto direto→"não te tenho visto" (colocação do pronome), "a gente"→"nós", "legal"/"bala"/"grama" (ambíguos) e o que muda de género (“a geladeira”→“o frigorífico”, “o time”→“a equipa”). A análise não é reescrita — a conversão é na leitura, o painel continua a mostrar o livro. **Voz** (`tts/pt_reference.py`): uma referência de fala PT-PT real (`voices/_ptpt/referencia.wav`, 8-30 s) passa a ser a âncora de clonagem; o narrador clona-a tal e qual e cada personagem recebe uma cópia deslocada em pitch (determinística pelo nome/género, +4,5..+6 semitons feminino, −1,5..−3 masculino), aplicada à **âncora** (uma vez por personagem) e não a cada segmento. `tools/pt_pt_referencia.py --wav` instala uma gravação do utilizador; `--voz-windows [--genero]` cria uma a partir das vozes pt-PT do Windows (duas instaladas nesta máquina: `Microsoft Raquel Native`, `VE_Portuguese_Joaquim_22kHz`), saltando as vozes "... Online" do Azure, que sem rede devolvem um WAV vazio (46 bytes). Uma voz escolhida pelo utilizador nunca é substituída. Verificação: medido na análise real, **578 de 5786 segmentos mudam (10,0%)** e o gerúndio 406 → 0, o tratamento 79 → 0 e o léxico 141 → 0 (ficam 429 "você" sujeito/objeto, de propósito); a referência PT-PT foi criada com as duas vozes do Windows (23,3 s e 23,7 s, rms 0,11) e o `ensure_anchor` monta as âncoras sem carregar modelos — narrador com a referência tal e qual (0,0 semitons) e a Monica com +5,99 (feminino), estado **🇵🇹 sotaque PT-PT** no painel; 25 testes novos em `test/test_pt_pt.py` cobrem o conversor, a idempotência, o fingerprint (que inclui `PT_PT_TEXT_VERSION` e a identidade da referência, para trocar de voz obrigar a regerar) e as guardas da referência. Limitação que fica: a voz do Windows dá sotaque europeu com timbre sintético — uma gravação de 15 s de um falante PT-PT é sempre melhor — e o Kokoro continua brasileiro, porque não tem vozes PT-PT (só lhe chega o texto). |

---

## 3. Como verificar

```bash
# compilação de tudo
python -m compileall core ui tts cinema config main.py

# testes de regressão (usar o Python do ambiente qwen3-tts)
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe test/test_regressions.py

# suite completa (529 testes) e só o estado da voz no painel
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe -m unittest discover -s test
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe -m unittest discover -s test -p "test_voice_status.py" -v

# suite completa + vozes/âncoras de uma análise guardada
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe -m pytest test -q
D:/Users/filip/miniconda3/envs/qwen3-tts/python.exe tools/normalizar_vozes.py --ancoras
```

Os testes cobrem: paths absolutos, hash completo, save atómico com backup, invalidação do cache por texto/voz, isolamento por livro, âncora por descrição, estabilidade da chave de voz antes/depois da âncora, estado da voz por motor no painel, `atempo`, extração de PDF, `find_missing_text` (deteção + desempenho), nomes seguros, travessão/números, split de diálogo longo, pausas de capítulo, mixagem “after” e o escalonamento dos efeitos sonoros pela velocidade da narração (offset, duração, clamp do pace, `loop` das ambiências em FFmpeg real, offset manual por cue com o instante correspondente na narração e leitura rápida do cabeçalho RIFF — `test/test_sound_offsets.py`).

> Nota: `test/app.py` e `test/engine.py` são **cópias antigas** de `ui/app.py` e `tts/engine.py` (1 049 e 534 linhas, sem imports entre si). Não os apaguei porque são teus; recomendo removê-los para evitar que alguém os edite por engano. O `test_regressions.py` é o único ficheiro de teste novo.

---

## 4. Modelo LLM recomendado para esta máquina

### Como avaliei

Duas fontes: (a) **cálculo** a partir dos metadados GGUF reais (`/api/show`: camadas, KV heads, head_dim, sliding window) com

```
KV/token = 2 × camadas_com_KV × kv_heads × head_dim × 2 bytes (f16)
```

e ~22,2 GB de VRAM utilizável (24 GB − ~1,8 GB do desktop); (b) **medição real** com pedidos ao Ollama, confirmando o `PROCESSOR` em `ollama ps`.

Os primeiros pedidos pareceram “pendurados”: na realidade estavam **em fila atrás do carregamento a frio de 18 GB** (≈4 min) e o curl desistia aos 240 s. Depois de aquecido, a inferência respondeu normalmente. Medições obtidas (amostras de 2–8 tokens, portanto o tok/s é apenas indicativo):

| Modelo | Contexto pedido | `PROCESSOR` | VRAM usada | Carga a frio | Geração |
|---|---:|---|---:|---:|---:|
| Qwen3.6:27b | 32768 | **100% GPU** | 20,2 GB | 272 s | 2 tokens / 27 ms (`think:false`) |
| gemma4:26b | 32768 | **100% GPU** | 21,3 GB | 244 s | 2 tokens / 29 ms (`think:false`) |

Isto confirma as estimativas: ambos cabem a 32k na 3090, com ~1–2 GB de folga. As amostras de 2 tokens não servem para medir velocidade com rigor (o tempo por token inclui overhead fixo); servem para provar que o modelo está **100% em GPU** e responde. Nota prática: **trocar de modelo custa ~4 minutos** de carga a frio — manter um modelo carregado (`keep_alive`) é mais produtivo do que alternar. Os restantes valores da tabela são calculados, não medidos.

### Tabela

| Modelo (já instalado) | Tamanho | KV/token | 16k ctx | 32k ctx | 64k ctx | Veredicto |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6:27b** | 17 GB | 64 KiB | ~19,2 GB ✅ | **20,2 GB ✅ medido** | ~22,3 GB ⚠️ | **Melhor equilíbrio; usar 32k** |
| **gemma4:26b** | 18 GB | ~16 KiB efetivo (sliding 1024) | ~21,0 GB ✅ | **21,3 GB ✅ medido** | ~21,9 GB ✅ | **Melhor para contexto grande; 64k seguro, 128k no limite** |
| mistral-small3.2 24B | 15 GB | 160 KiB | ~18,9 GB ✅ | ~21,4 GB ✅ | ~26,4 GB ❌ | Boa aderência a instruções; usar 32k |
| Qwen3.8:27b | 17 GB | 260 KiB | ~22,3 GB ⚠️ | ~28,2 GB ❌ | ❌ | Só até 16k, no limite |
| qwen3:32b | 20 GB | 256 KiB | ~25,0 GB ❌ | ~29,0 GB ❌ | ❌ | 8k já excede (~23 GB); evitar |
| qwen3:14b | 9,3 GB | 160 KiB | ~12,9 GB ✅ | ~14,3 GB ✅ | ~19,3 GB ✅ | Rápido, para testes |
| OpenEuroLLM-Portuguese (gemma3 12B) | 8,1 GB | ~64 KiB global + sliding | ~9,0 GB ✅ | ~10,4 GB ✅ | ~12,2 GB ✅ | Especialista PT; 131k possível |

> Os valores incluem ~2,4 GB de overhead observados na medição (contexto, buffers, desktop). “⚠️” = cabe apenas com o desktop fechado/alguma folga; “❌” = faz offload para CPU.

### Recomendação

1. **`Qwen3.6:27b`** — é o que deixei configurado. 27B com apenas 16 das 64 camadas com KV: **32k cabe com ~2 GB de folga** (medido); 64k fica no limite (~22 GB) e não o recomendo como default. Contexto nativo de 262k, mas a 3090 não o aproveita todo.
2. **`gemma4:26b`** — se precisares de **contexto grande**: a janela deslizante de 1024 tokens em 25 das 30 camadas torna o KV quase gratuito. **32k medido com 21,3 GB**; 64k deve caber, 128k fica no limite.
3. **`mistral-small3.2:24b`** — alternativa sólida a 32k, com boa obediência a JSON (importante para a Fase 1/2).
4. **`qwen3:14b`** — para iterar rápido em modo de teste; cabe a 64k.
5. **`OpenEuroLLM-Portuguese`** — vale um teste A/B em PT-PT: 12B, 131k de contexto, 8 GB. Sendo especializado em português, pode bater os generalistas na naturalidade das descrições de voz, mas é mais fraco a seguir instruções complexas de segmentação.
6. **`qwen3:32b`** — o teu modelo anterior. Com a correção do `num_ctx` (agora 12 288 para blocos de 8 000, não 16 384) já não transborda tanto, mas continua a exceder a VRAM mesmo a 8k. Se o mantiveres, usa `max_block_size ≤ 4 000` e `keep_alive` curto.

### Ajustes recomendados no Ollama

```powershell
# Variáveis de ambiente do servidor Ollama (reiniciar o serviço depois)
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0     # KV em 8-bit: ~metade da VRAM do KV
OLLAMA_NUM_PARALLEL=1
OLLAMA_MAX_LOADED_MODELS=1
```

Com `q8_0`, o `qwen3:32b` a 12k passa de ~3 GB para ~1,5 GB de KV e fica **no limite** (~22,5 GB); para caber com folga, baixa o contexto para 8k ou mantém o `Qwen3.6:27b`. Para confirmar que não há offload:

```powershell
ollama ps
# A coluna PROCESSOR deve dizer "100% GPU".
# Se aparecer "xx%/yy% CPU/GPU", o modelo está a transbordar para RAM.
```

Sugestão de teste rápido antes de comprometer horas de análise:

```powershell
ollama run Qwen3.6:27b --keepalive 10m
```

---

## 5. Riscos e melhorias que não alterei (requerem decisão)

### Qualidade do resultado

1. **Atribuição de falas é heurística.** Regex de verbos dicendi + LLM em lotes de 8 excertos de 800 caracteres, sem contexto do capítulo. É a maior fonte de erros de voz. Uma avaliação objetiva (amostra de 200 falas com ground truth, medir accuracy por personagem) devia preceder mais afinações.
2. **`_verify_content_match` não verifica conteúdo.** Devolve praticamente sempre `True`; não há ASR a confirmar que o áudio diz o texto. Um verificador opcional (Whisper small) por amostragem detetaria alucinações do TTS.
3. **`revise_analysis` reescrevia atribuições com base em excertos isolados (resolvido em 2026-12-28).** Passou a enviar o falante atual e 2 segmentos de contexto antes/depois, e uma fala já atribuída (`dialogue`) não passa a `narrator`. No ensaio com Basalt e Ollama deixou 51/51 falas certas ao sair da revisão. O final ficava em 47/49 por duas trocas de falante em `attribute_dialogue` (parser `reconcile_segments`; `fix_known_errors` não era culpado), corrigidas na secção 8: final 51/51 nos dois motores.
4. **`_smart_segment_splitter` continua limitado.** O padrão de travessão exige início de segmento (as quebras de linha foram colapsadas antes); tags no meio continuam a depender de `fix_known_errors`.
5. **Fase 1 (`discover_characters`) faz uma chamada por bloco de 12k**, sequencialmente. Para um livro de 400k são ~34 chamadas + consolidação; é o passo mais demorado. Cache por hash de bloco ajudaria a retomar análises interrompidas.

### Robustez / arquitetura

6. **Duplicação de código:** `test/app.py` ↔ `ui/app.py`, `test/engine.py` ↔ `tts/engine.py`, `core/sound_db.py` ↔ `cinema/sound_db.py`, `tts/validator.py` ↔ `tts/audio_validator.py`, `NameMapper` em `core/name_mapper.py` e dentro de `ollama_analyzer.py`. Escolher uma implementação por conceito.
7. **UI bloqueia ao selecionar livro:** `select_file → extract_text` e `_load_analysis_data → extract_text` correm na thread principal; um EPUB/PDF grande congela a janela. Mover para thread com barra de progresso.
8. **Cache de análise sem versionamento de esquema.** `version: "1.0"` existe mas não é validada; análises antigas com campos em falta passam. Adicionar migração/validação.
9. **Colisão de nomes em `analyses/`:** dois livros com o mesmo `stem` (ex.: `livro.epub` em pastas diferentes) sobrescrevem a análise. Incluir hash curto do caminho no nome.
10. **`config/user_settings.json` versionado** com definições de máquina. Mover para `%APPDATA%` ou ignorar no git.
11. **Logs só para stdout.** Em execuções de 20 h, um `RotatingFileHandler` em `logs/` é essencial para diagnosticar.
12. **Capítulos no M4B (resolvido).** O exportador escreve uma faixa de capítulos (`-f ffmetadata` com `[CHAPTER]`) a partir do `toc.ncx`/`nav` do EPUB e dos instantes da timeline (`core/book_chapters.py`). Sem índice utilizável (TXT/PDF, EPUB sem TOC, livro movido), o limite de cada capítulo vem do cabeçalho de secção narrado como segmento próprio — o instante é o do segmento, sem alinhamento de texto. Só quando não há nem índice nem cabeçalhos o M4B sai sem capítulos: nunca se inventam divisões. A divisão pode ser revista na app (**📖 CAPÍTULOS**): tempos reais se já houver timeline deste livro, estimados caso contrário; os títulos corrigidos ficam em `analyses/<livro>.chapters.json` e são aplicados por posição no export seguinte (se a contagem mudar, a lista é ignorada com aviso).
13. **`tts_max_retries`, `tts_pace_default` e `ollama_temperature`** são guardados nas definições mas parcialmente ignorados (retries e pace default não são ligados ao motor; temperatura já foi ligada).
14. **`release_model` faz `model.to("cpu")`** num modelo de 1,7B antes de o libertar — desnecessário e pode fragmentar VRAM; `del` + `empty_cache` chega.
15. **Duas cópias dos modelos TTS em VRAM** quando há personagens com e sem `ref_audio` (Base + VoiceDesign ≈ 7 GB). Cabe, mas gerar âncoras em duas fases e libertar um modelo antes do outro reduz pico.

### Repositório

16. **34 ficheiros `.pyc` versionados** e `temp_audio_chunks/`/`analyses/` fora do `.gitignore` (agora corrigido, mas os `.pyc` continuam no índice). Para limpar:
    ```bash
    git rm -r --cached $(git ls-files | grep __pycache__)
    git commit -m "chore: remove __pycache__ do repositório"
    ```
17. **`3.9.0`** é um log acidental do pip (1,2 KB) na raiz; apagar.
18. **1,3 GB de `.m4b` untracked** na raiz; o `.gitignore` novo já o exclui.
19. **Sem CI.** Um workflow mínimo (compileall + testes de regressão) apanharia imports quebrados como o `pymupdf.mupdf` e regressões de cache.

---

## 6. Ficheiros alterados

| Ficheiro | Alteração |
|---|---|
| `config/settings.py` | `PROJECT_ROOT`, paths absolutos, teto de contexto, constantes de pace, default de modelo |
| `core/extractor.py` | extração de PDF |
| `core/ollama_analyzer.py` | split de diálogos longos, contexto/num_predict, preservação de pausas de capítulo |
| `core/text_normalizer.py` | travessão preservado, números não partidos |
| `core/analysis_reviser.py` | pesquisa de omissões O(n), amostragem uniforme, timeout |
| `core/analysis_cache.py` | hash completo, escrita atómica + backup, desacoplamento do Tk |
| `tts/engine.py` | cache por livro + sidecar, âncora por descrição, pace real, pitch-shift 24 kHz, x-vector |
| `tts/exporter.py` | nomes seguros, escape de caminho, faststart |
| `cinema/mixer.py` | posição before/after, `normalize=0`, loop de música correto |
| `ui/app.py` | snapshot de UI, cache por livro, cinema em cache, PDF, metadata, imports |
| `ui/settings_window.py` | paths absolutos, default de modelo |
| `ui/widgets.py` | default de modelo, versão |
| `requirements.txt`, `.gitignore` | dependências reais e higiene |
| `test/test_regressions.py` | 18 testes de regressão |

---

## 7. Atualização: GUI PyQt6 e modelo por omissão `gemma3:27b`

### 7.1 GUI

A interface passou a ser **PyQt6** (`ui/qt_app.py`), mantendo a GUI Tk como
alternativa (`main_tk.py`). Para não duplicar a orquestração, a lógica foi
separada dos widgets:

| Camada | Ficheiro | Responsabilidade |
|---|---|---|
| Lógica | `ui/app.py` → `AudiobookController` | análise, revisão, pausas, cache, geração, cinema |
| Contrato | hooks `ui_*` no controlador | único ponto de contacto com a interface |
| GUI Qt | `ui/qt_app.py` + `ui/qt_settings.py` | janela principal e definições |
| GUI Tk | `AudiobookApp` (fim de `ui/app.py`), `ui/widgets.py`, `ui/character_panel.py`, `ui/sound_panel.py` | alternativa |

`main.py` arranca a GUI Qt e só cai para Tk se o PyQt6 não estiver instalado.
O teste `test/test_gui_hooks.py` garante que **as duas GUIs implementam todos os
hooks** — um método em falta falha o teste em vez de rebentar com o utilizador.

### 7.2 Modelo

`DEFAULT_OLLAMA_MODEL` e `config/user_settings.json` passaram para
**`gemma3:27b`** (denso, 27,4B). Motivo: no corpus de avaliação de atribuição de
falas acertou **26/26** falas com tag nominal, contra 22/26 nos Qwen 27B.

Parâmetros usados:

| Parâmetro | Valor | Nota |
|---|---:|---|
| `num_ctx` | 16384 | medido: **17,5 GB, 100% VRAM** em `gemma3:27b` |
| `num_predict` | 8192 | JSON de segmentação longo |
| `temperature` | 0.1 | aderência ao formato |
| `max_block_size` | 8000 | cabe em 16k sem truncar o output |
| timeouts (peq/méd/grande) | 180 / 480 / 900 s | folga para um 27B |
| `ollama_batch_size` | 1 | o Ollama é single-threaded; >1 só enfileira |

Correção associada: o warmup passou a usar **o mesmo `num_ctx` da análise**
(`wait_for_model_async(..., num_ctx=...)`). Antes aquecia a 2048 e o primeiro
bloco recarregava o modelo a 16384 — num 27B são ~2 minutos perdidos por
execução. Medição após a correção: modelo pronto em 8,4 s com 17,5 GB, 100% GPU.


---

## 8. Atribuição: parser gramatical (`core/direct_speech.py`)

Correções em `attribute_dialogue` → `reconcile_segments`:

- Em `parse_paragraph`, um pedaço ímpar (posição de fala) só é `tag` se for
  uma etiqueta curta e pura (`_is_pure_tag_in_speech_slot`). Frases com
  discurso relatado (`A minha professora diz que...`) ou várias frases
  (`A Marta contou-me. Disse que...`) deixam de ser retipadas para
  `dialogue_tag`.
- Em `assign_speakers`, quem já falou no parágrafo conta como participante
  local (`single_local`/alternância).
- Em `reconcile_segments`, as inferências fracas (`single_local`,
  `alternation`, `alternation_recent`, `backward_alternation`) não substituem
  uma atribuição existente nem atribuem falas que o modelo deixou em
  `narrator` (a Fase 3 decide).
- Em `fix_known_errors`, uma etiqueta isolada (`dialogue_tag`, mesmo com
  travessão inicial como «— murmurou ele.», ou uma etiqueta como «disse
  Inês.» tipada como `dialogue`) fica `dialogue_tag` com voz narrativa, e
  `merge_split_segments` nunca funde uma fala com a etiqueta seguinte. O
  clítico «-me» («contou-me») deixa de contar como marca de 1.ª pessoa em
  `_looks_like_first_person_tag`.

Ensaio (conto de 51 falas, `auto_revise=True`): Basalt **51/51** e Ollama
**51/51** falas finais certas e exatas; `Não abria este envelope há mais de
trinta anos` (Senhor Candeias) e `murmurou ele.` (tag, narrador) ficam em
segmentos separados. Antes: 47/49 nos dois motores.
