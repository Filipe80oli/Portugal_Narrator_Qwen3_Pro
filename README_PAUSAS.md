# Pausas explícitas entre segmentos

As pausas deixaram de depender de ficheiros de silêncio "plantados" ou de
heurísticas escondidas no código. Cada segmento leva o seu `pause_ms`, calculado
a partir do **tipo de fronteira** (troca de falante, tag de diálogo, mudança de
parágrafo, mudança de cena, título, fim de capítulo) e ajustável nas definições.

## Onde se ajusta

**⚙️ → Definições → Pausas por tipo de cena (ms)** — um slider por categoria.
Guardar recalcula imediatamente as pausas da análise já carregada; gerar de novo
usa os novos valores, sem reanalisar o livro e sem tocar no cache de áudio.

| Categoria | Chave | Default | Quando é usada |
|---|---|---|---|
| Troca de falante | `turn` | 350 ms | duas falas seguidas de personagens diferentes |
| Tag de diálogo | `tag` | 220 ms | depois de "disse ele", "respondeu Maria" |
| Mudança de parágrafo | `paragraph` | 650 ms | narração ↔ fala, ou mudança de voz fora do diálogo |
| Continuação | `line` | 180 ms | mesma voz, mesmo tipo |
| Mudança de cena | `scene` | 1400 ms | segmento de quebra `is_scene_break` |
| Título | `title` | 900 ms | cabeçalho de capítulo (antes do texto) |
| Fim de capítulo | `chapter` | 3000 ms | segmento de quebra `is_chapter_break` |

`0 ms` desliga o silêncio para essa categoria.

## Como é calculado

[`core/pauses.py`](core/pauses.py):

- `classify_pause(seg, nxt)` decide a categoria da pausa que vem **depois** de
  `seg`. Quebras (`is_chapter_break`, `is_scene_break`, `break_kind`) têm
  prioridade; a pausa de uma quebra longa não é duplicada no segmento anterior.
- `apply_pauses(segments, user_settings)` escreve `pause_ms` e `pause_kind` em
  todos os segmentos, respeita `pause_manual: true` e deixa o último segmento
  sem cauda.

O texto do segmento nunca é alterado; a classificação só usa `type`,
`character_id` e o texto (para reconhecer títulos). O split de
`fix_known_errors()` marca cada pedaço — `narration` para o bloco antes do
primeiro travessão, `dialogue` para a fala e `dialogue_tag` para o que está
entre travessões — e não volta a juntar fala e tag do mesmo falante (senão a
narração em 1ª pessoa desfazia o split). Dois cuidados que evitam
pausas erradas: a fala seguida da sua tag ("— Vou — disse ele.") fica com a
pausa curta de `line`, e só é título o texto que comece por "Capítulo/Parte/
Livro", ou um cabeçalho em maiúsculas em narração, curto e sem pontuação final
(para não apanhar falas como "SIM" ou "CLARO").

## Quebras

- **Capítulo**: `_detect_and_insert_chapter_pauses()` insere um segmento vazio
  com `is_chapter_break` antes do cabeçalho e outro com `break_kind: "title"`
  depois dele, com os valores das definições.
- **Cena**: o Ollama marca a primeira fala de uma cena nova com
  `"scene_break": true` (regra no prompt); a análise converte isso num segmento
  vazio `is_scene_break`.
- As quebras são inseridas **durante a análise**, antes de guardar o JSON. Ao
  carregar uma análise antiga não se inserem quebras: os índices dos segmentos
  são também a chave do cache de áudio, e deslocá-los reutilizaria WAVs errados.

## JSON

```json
{"text": "— Vens?", "character_id": "maria", "type": "dialogue",
 "pause_ms": 350, "pause_kind": "turn"}
{"text": "", "is_chapter_break": true, "break_kind": "chapter", "pause_ms": 3000}
{"text": "", "is_scene_break": true, "pause_ms": 1400}
```

`type` (`narration`, `dialogue`, `dialogue_tag`, `thought`, `letter`) passa a ser
preservado em `sanitize_segments`, no pós-processamento e no JSON guardado.

Para fixar uma pausa à mão, acrescenta `"pause_manual": true` ao segmento: o
valor em `pause_ms` deixa de ser recalculado.

## Verificação

```bash
python -m unittest discover -s test          # inclui test/test_pauses.py
```

Na análise real de *Uma tragédia americana* (1358 segmentos, sem `type` por ser
antiga): 868 `paragraph`, 489 `line`, 1 `title`, **652,5 s de pausa** no total —
valor sobreponível ao comportamento anterior (0,3–0,5 s por segmento), mas agora
explícito e ajustável.
