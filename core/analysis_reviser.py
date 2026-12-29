# core/analysis_reviser.py
import re
import json
import logging
from core import llm_backend
from core.llm_backend import llm_post
from typing import Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)


def get_ollama_response(prompt: str, ollama_url: str, model_name: str, timeout: int = 60,
                        num_ctx: int = 8192) -> str:
    try:
        resp = llm_post(
            f"{ollama_url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": -1,   # Bug 1: sem keep_alive o modelo descarregava entre revisões
                "options": {"temperature": 0.0, "num_ctx": num_ctx, "num_predict": 50}
            },
            timeout=timeout
        )
        if resp.status_code == 200:
            return resp.json().get("response", "").strip()
        return ""
    except Exception:
        return ""


def _speaker_label(character_id: str, characters: Dict[str, dict]) -> str:
    """Nome legível do falante para o prompt: «Rui (rui)» ou «narrator»."""
    cid = str(character_id or "narrator").strip() or "narrator"
    if cid == "narrator":
        return "narrator"
    cdata = characters.get(cid) if isinstance(characters, dict) else None
    name = ""
    if isinstance(cdata, dict):
        name = str(cdata.get("name") or "").strip()
    if name and name.lower() != cid.lower():
        return f"{name} ({cid})"
    return name or cid


def build_segment_context(
    segments: Sequence[dict],
    idx: int,
    characters: Dict[str, dict],
    radius: int = 2,
    max_chars: int = 180,
) -> str:
    """Linhas dos segmentos vizinhos (antes e depois) para dar contexto ao modelo.

    Cada linha mostra o índice, o tipo, o falante atribuído e o texto do
    segmento vizinho. Segmentos sem texto (pausas/quebras) são ignorados.
    """
    if not (0 <= idx < len(segments)):
        return ""

    def _usable(j: int) -> bool:
        seg = segments[j]
        if not isinstance(seg, dict):
            return False
        if not str(seg.get("text") or "").strip():
            return False
        seg_type = str(seg.get("type") or "").strip().lower()
        return seg_type not in (
            "pause", "chapter", "chapter_break", "title", "separator"
        )

    def _line(j: int) -> str:
        seg = segments[j]
        seg_type = str(seg.get("type") or "?").strip().lower() or "?"
        speaker = _speaker_label(seg.get("character_id") or "narrator", characters)
        snippet = " ".join(str(seg.get("text") or "").split())
        if len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "…"
        return f'[{j}] ({seg_type}, {speaker}): "{snippet}"'

    before: List[str] = []
    j = idx - 1
    while j >= 0 and len(before) < radius:
        if _usable(j):
            before.append(_line(j))
        j -= 1
    before.reverse()
    after: List[str] = []
    j = idx + 1
    while j < len(segments) and len(after) < radius:
        if _usable(j):
            after.append(_line(j))
        j += 1
    return "\n".join(before + after)


def build_speaker_prompt(text: str, character_names: List[str], context: str = "",
                         current_speaker: str = "") -> str:
    names_list = ", ".join(character_names)
    if len(text) > 800:
        text = text[:800] + "..."
    extra_lines = []
    if current_speaker:
        extra_lines.append(f"Falante atual: {current_speaker}.")
    if context:
        extra_lines.append(f"Contexto (segmentos vizinhos):\n{context}")
    extra_block = ("\n" + "\n".join(extra_lines) + "\n") if extra_lines else ""
    prompt = f"""Dado o seguinte excerto de um livro, identifica qual personagem está a falar (discurso direto).
A lista de personagens é: {names_list}.
O excerto é uma fala (pode chegar sem aspas nem travessão): NÃO respondas "narrator" só porque não tem aspas ou travessão. Responde "narrator" apenas se o excerto não for fala de uma personagem (por exemplo, uma tag de narração como "disse ela").
{extra_block}Se o falante atual for plausível, ou se não houver um falante claro, mantém o falante atual (ou "narrator" se for esse o atual).
Excerto:
---
{text}
---
Responde apenas com o nome exato da personagem (como está na lista) ou "narrator"."""
    return prompt


def build_speaker_prompt_batch(items: List[Tuple[int, str]], character_names: List[str],
                               hints: Optional[Dict[int, str]] = None,
                               contexts: Optional[Dict[int, str]] = None,
                               current_speakers: Optional[Dict[int, str]] = None) -> str:
    """
    Constrói um prompt em lote. Funciona tanto para livros clássicos 
    (diálogos embutidos) como para contemporâneos (diálogos limpos).

    `hints` (opcional) é {local_idx: pista} — as propostas da auditoria da
    análise (ex.: «a indicação nomeia o Rui») entram junto ao excerto.
    `contexts` (opcional) é {local_idx: linhas dos segmentos vizinhos} e
    `current_speakers` (opcional) é {local_idx: falante atual legível}. Sem
    eles o formato mantém-se igual ao antigo.
    """
    names_list = ", ".join(character_names)
    excerpt_lines = []

    for local_idx, text in items:
        # Aumentámos o limite para 800 chars para apanhar parágrafos clássicos inteiros
        snippet = text if len(text) <= 800 else text[:800] + "..."
        hint = (hints or {}).get(local_idx)
        if hint:
            excerpt_lines.append(
                f'{local_idx}. "{snippet}" (pista da auditoria: {hint})'
            )
        else:
            excerpt_lines.append(f'{local_idx}. "{snippet}"')
        current = (current_speakers or {}).get(local_idx)
        if current:
            excerpt_lines.append(f"   falante atual: {current}")
        context = (contexts or {}).get(local_idx)
        if context:
            excerpt_lines.append(f"   contexto:\n{context}")

    excerpts_block = "\n".join(excerpt_lines)

    # PROMPT UNIVERSAL (Clássicos + Contemporâneos)
    prompt = f"""Dado o seguinte livro, identifica qual personagem está a falar em CADA excerto numerado (discurso direto).
A lista de personagens é: {names_list}.

⚠️ REGRAS DE OURO (Aplicar a todos os excertos):
1. TIPO DE EXCERTO: cada excerto numerado é sobretudo uma fala (discurso direto), mesmo quando o texto chega limpo, sem aspas nem travessão. NÃO uses "narrator" só porque faltam aspas ou travessão. Usa "narrator" apenas se o excerto não for fala de uma personagem (por exemplo, uma tag de narração como "disse ela" ou uma frase do narrador).
2. CONTEXTO E FALANTE ATUAL: cada excerto indica o "falante atual" e os segmentos vizinhos (com tipo e falante). Usa-os para confirmar ou corrigir. Só propõe outro falante quando o contexto mostrar outro falante com clareza.
3. EM DÚVIDA: se o falante atual for plausível, ou se não houver um falante claro, mantém o falante atual (responde com o nome atual, ou "narrator" se for esse o atual).
4. DIÁLOGOS EMBUTIDOS (Clássicos): Se o diálogo estiver "escondido" no meio de um parágrafo do narrador (ex: "Ele olhou para o céu, 'que belo dia', pensou ele..."), analisa as pistas contextuais (verbos dicendi como "disse ele", "perguntou ela", "exclamou a diretora") para encontrar o falante correto.
5. ASPAS FALSAS: Se as aspas envolverem apenas uma palavra para ironia ou conceito (ex: "Ele era um 'génio'"), considera como "narrator".
6. NARRADOR: Se o falante atual for "narrator" e não houver um falante claro e inequívoco, usa "narrator".

EXCERTOS:
{excerpts_block}

Responde APENAS com JSON válido no formato:
{{ "respostas": [{{ "id": <número>, "falante": "<nome_exato_ou_narrator>" }}, ...]}}
Inclui uma entrada para CADA excerto numerado acima, na mesma ordem.
"""
    return prompt


def get_ollama_response_batch(
    prompt: str, ollama_url: str, model_name: str, n_items: int, timeout: int = 300,
    num_ctx: int = 8192,
) -> Dict[int, str]:
    """
    Envia o prompt em lote e devolve um dict {id_local: falante}.
    Em caso de falha (timeout, JSON inválido), devolve dict vazio —
    o chamador trata isso como "sem correções para este lote" em vez
    de rebentar, preservando o comportamento anterior de fail-soft.
    """
    json_schema = {
        "type": "object",
        "properties": {"respostas": {"type": "array"}},
        "required": ["respostas"]
    }
    try:
        resp = llm_post(
            f"{ollama_url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "format": json_schema,
                "stream": False,
                "think": False,
                "keep_alive": -1,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": num_ctx,
                    "num_predict": max(512, n_items * 40),
                }
            },
            timeout=timeout
        )
        if resp.status_code != 200:
            return {}
        raw = resp.json().get("response", "").strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
        results = {}
        for item in data.get("respostas", []):
            if not isinstance(item, dict):
                continue
            try:
                local_id = int(item.get("id"))
            except (TypeError, ValueError):
                continue
            falante = str(item.get("falante", "")).strip()
            if falante:
                results[local_id] = falante
        return results
    except Exception as e:
        logger.debug(f"Falha na revisão em lote: {e}")
        return {}


def _normalize_for_comparison(text: str) -> str:
    """
    Normaliza texto para comparação tolerante a diferenças tipográficas.

    BUG CORRIGIDO: find_missing_text comparava o texto original do livro
    (que normalmente usa aspas curvas “ ” ‘ ’) com o texto dos segmentos
    devolvidos pelo Ollama (que frequentemente usa aspas retas " ' ou tem
    espaçamento ligeiramente diferente à volta da pontuação). Isto fazia
    com que diálogos genuinamente presentes nos segmentos fossem reportados
    como "texto em falta" — falsos positivos. Esta normalização converte
    aspas tipográficas para retas e colapsa espaços antes de comparar,
    tal como já é feito em core.text_normalizer.normalize_text.
    """
    if not text:
        return ""
    # Remover aspas e travessões: a segmentação retira-os do texto das falas,
    # por isso mantê-los aqui fazia parágrafos com diálogo parecerem "em
    # falta" mesmo estando totalmente representados.
    text = re.sub(r'["\'\u201c\u201d\u2018\u2019\u00ab\u00bb\u2014\u2013]', '', text)
    text = " ".join(text.split())
    return text


def find_missing_text(
    original_text: str,
    segments: List[dict],
    min_chars: int = 50,
    log_fn=None
) -> List[str]:
    """
    Compara o texto original com os segmentos da análise e identifica
    blocos de texto que foram omitidos.

    Bugs corrigidos:
    - Bug 2+3: o bloco de contagem de frases estava DENTRO do loop `for seg_text`,
      pelo que reiniciava matched_sentences a 0 para cada segmento e só comparava
      as frases com o seg_text da iteração corrente — nunca com todos os segmentos.
      Movido para FORA do loop seg_text, percorrendo segment_texts independentemente.
    - Bug 4: o limiar de 60% dividia por len(sentences) que inclui frases curtas
      ignoradas pelo `if len(sent) < 30`. Agora divide pelo número de frases longas.
    - Bug 5: comparação não tolerava aspas curvas vs retas — ver _normalize_for_comparison.
    """
    if log_fn is None:
        log_fn = logger.info

    # 1. Construir conjunto normalizado de todos os textos dos segmentos
    segment_texts: Set[str] = set()
    ordered_texts = []
    for seg in segments:
        text = seg.get("text", "").strip()
        if text:
            normalized = _normalize_for_comparison(text)
            segment_texts.add(normalized)
            ordered_texts.append(normalized)

    # Índice único para pesquisa de substrings em C. A versão anterior fazia
    # um duplo loop Python parágrafos × segmentos (para um livro de 400k chars
    # com ~5k parágrafos e ~10k segmentos = ~50 milhões de comparações de
    # strings longas), bloqueando a UI durante minutos/horas. Procurar no
    # texto concatenado é O(tamanho) por parágrafo e mantém o mesmo critério
    # de cobertura (parágrafo contido nos segmentos). A ordem importa: um
    # parágrafo dividido em vários segmentos tem de reconstruir-se na ordem
    # original — usar um set (sem ordem) nunca o reconstruía.
    joined_segments = " ".join(ordered_texts)

    # 2. Dividir o texto original em parágrafos
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', original_text) if p.strip()]

    missing_blocks = []
    for para in paragraphs:
        if len(para) < min_chars:
            continue

        normalized_para = _normalize_for_comparison(para)
        found = False

        # Verificação exacta: parágrafo contido nos segmentos ou vice-versa
        if normalized_para in segment_texts or normalized_para in joined_segments:
            found = True

        # Bug 2+3 fix: verificação por frases
        if not found and len(para) > 500:
            sentences = re.split(r'(?<=[.!?])\s+', para)
            long_sentences = [s for s in sentences if len(s) >= 30]

            if long_sentences:
                matched = 0
                for sent in long_sentences:
                    normalized_sent = _normalize_for_comparison(sent)
                    if (normalized_sent in segment_texts
                            or normalized_sent in joined_segments):
                        matched += 1

                # Bug 4 fix: dividir por long_sentences, não por todas as sentences
                if matched >= len(long_sentences) * 0.6:
                    found = True

        if not found:
            preview = para[:200] + "..." if len(para) > 200 else para
            missing_blocks.append(preview)

    if missing_blocks:
        log_fn(f"   ⚠️ Detetados {len(missing_blocks)} blocos de texto que podem estar em falta:")
        for i, block in enumerate(missing_blocks[:5]):
            log_fn(f"      [{i+1}] {block}")
        if len(missing_blocks) > 5:
            log_fn(f"      ... e mais {len(missing_blocks) - 5} blocos.")
    else:
        log_fn("   ✅ Todos os parágrafos principais estão representados nos segmentos.")

    return missing_blocks


def revise_analysis(
    segments: List[dict],
    characters: Dict[str, dict],
    ollama_base_url: str,
    model_name: str,
    original_text: str = "",
    max_segments: int = 200,
    only_narrator: bool = False,
    log_fn=None,
    num_ctx: int = 8192,
    priority_indices: Optional[Sequence[int]] = None,
    audit_hints: Optional[Dict[int, str]] = None,
    exclude_indices: Optional[Sequence[int]] = None,
) -> Tuple[List[dict], Dict[int, str], List[str]]:
    """
    Revisa a atribuição de falas e verifica se há texto em falta.
    Retorna: (segments, corrections, missing_blocks)

    `priority_indices` são os segmentos que a auditoria da análise aponta
    (ver `core.analysis_audit.collect_issues`): entram sempre na revisão,
    antes da amostra uniforme do resto do livro. `audit_hints` acrescenta a
    pista da auditoria ({índice: texto}) ao excerto enviado ao modelo.
    `exclude_indices` são segmentos que o modelo não deve rever (ex.: uma
    ênfase entre aspas que a auditoria propõe passar a narração).

    Bug 5 fix: trabalhar sobre uma cópia dos segmentos para não mutar a lista original.

    Cada excerto é enviado com o falante atual e até dois segmentos vizinhos
    antes/depois (tipo, falante e texto), para o modelo confirmar a atribuição
    em vez de adivinhar. Um segmento `type == "dialogue"` (ou sem tipo) já
    atribuído a uma personagem nunca passa a `narrator` nesta revisão; só as
    linhas no narrador podem ganhar falante. As tags (`dialogue_tag`) podem
    continuar a passar a `narrator`.
    """
    if log_fn is None:
        log_fn = logger.info

    # Bug 5: copiar para não mutar a lista original passada pelo chamador
    segments = [seg.copy() for seg in segments]

    excluded: Set[int] = set()
    for idx in exclude_indices or []:
        try:
            excluded.add(int(idx))
        except (TypeError, ValueError):
            continue

    # ---- Parte 1: correção de falas ----------------------------------------
    memory_errors_before = llm_backend.basalt_memory_snapshot()
    name_to_id: Dict[str, str] = {}
    for cid, cdata in characters.items():
        if not isinstance(cdata, dict):
            continue
        nome = cdata.get("name", "").strip()
        if nome:
            name_to_id[nome.lower()] = cid

    dialogue_pattern = re.compile(r'["«»]|—')
    candidates = []
    for idx, seg in enumerate(segments):
        if idx in excluded:
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        seg_type = str(seg.get("type") or "").strip().lower()
        if only_narrator:
            # Correção assistida: só interessam falas que ficaram sem voz.
            # O tipo já diz que é diálogo — depois do pós-processamento o
            # texto chega sem as aspas/travessões originais, por isso não se
            # pode exigir `dialogue_pattern` aqui. Tags e narração não entram,
            # para o modelo não trocar um "disse ele" por um falante.
            if str(seg.get("character_id") or "narrator") not in ("", "narrator"):
                continue
            if seg_type not in ("", "dialogue"):
                continue
            candidates.append((idx, seg))
            continue
        if len(text) < 10:
            continue
        # O tipo `dialogue` já diz que é fala. O texto chega aqui sem as
        # aspas/travessões originais sempre que o splitter ou o modelo o
        # limpa (com o Basalt acontecia em quase todas as falas), por isso a
        # pontuação não pode ser obrigatória: fica como sinal extra, para
        # segmentos sem tipo ou com diálogo embutido em narração (análises
        # antigas). Com o Ollama os travessões ficavam no texto; com o
        # Basalt não, e a revisão via 1 fala em vez de todas.
        if seg_type == "dialogue" or dialogue_pattern.search(text):
            candidates.append((idx, seg))

    log_fn(f"🔍 A revisar atribuição de falas em {len(candidates)} segmentos com diálogo...")

    priority_list: List[Tuple[int, dict]] = []
    if priority_indices:
        by_idx = {idx: (idx, seg) for idx, seg in candidates}
        seen: Set[int] = set()
        for idx in priority_indices:
            try:
                idx = int(idx)
            except (TypeError, ValueError):
                continue
            if idx in by_idx and idx not in seen:
                priority_list.append(by_idx[idx])
                seen.add(idx)

    if len(candidates) > max_segments:
        if priority_list:
            # A lista da auditoria entra primeiro; o espaço que sobrar é
            # preenchido com amostragem uniforme dos restantes, para o
            # princípio e o fim do livro continuarem representados.
            head = priority_list[:max_segments]
            taken = {idx for idx, _seg in head}
            rest = [c for c in candidates if c[0] not in taken]
            room = max_segments - len(head)
            sampled = 0
            if room > 0 and rest:
                step = len(rest) / room
                picked = [rest[int(i * step)] for i in range(room)]
                head += picked
                sampled = len(picked)
            candidates = sorted(head, key=lambda c: c[0])
            log_fn(
                f"   🎯 Revisão limitada a {max_segments} segmentos: "
                f"{len(head) - sampled} indicados pela auditoria primeiro"
                + (f", {sampled} amostrados pelo livro." if sampled else ".")
            )
        else:
            # Amostragem uniforme em vez de "os primeiros 200": o limite existe
            # para controlar o custo, mas cortar só o início do livro deixava os
            # capítulos finais por rever (atribuições inconsistentes entre o
            # princípio e o fim).
            step = len(candidates) / max_segments
            candidates = [candidates[int(i * step)] for i in range(max_segments)]
            log_fn(f"   ℹ️ Revisão limitada a {max_segments} segmentos, "
                   f"distribuídos uniformemente pelo livro.")

    corrections: Dict[int, str] = {}
    ollama_url = ollama_base_url.rstrip("/")
    names = [
        cdata["name"]
        for cdata in characters.values()
        if isinstance(cdata, dict) and cdata.get("name")
    ]

    # ── REVISÃO EM LOTE ──────────────────────────────────────────────────
    # Em vez de 1 pedido ao Ollama por segmento (N round-trips sequenciais,
    # cada um com overhead fixo de processamento de prompt), agrupamos
    # BATCH_SIZE segmentos por pedido. Para 19 segmentos isto passa de
    # 19 pedidos para ~3, reduzindo o tempo total de vários minutos para
    # dezenas de segundos.
    BATCH_SIZE = 8
    batches = [candidates[i:i + BATCH_SIZE] for i in range(0, len(candidates), BATCH_SIZE)]

    for batch_num, batch in enumerate(batches):
        items = [(local_i, seg.get("text", "")) for local_i, (idx, seg) in enumerate(batch)]
        local_contexts = {
            local_i: build_segment_context(segments, idx, characters)
            for local_i, (idx, _seg) in enumerate(batch)
        }
        local_current = {
            local_i: _speaker_label(seg.get("character_id") or "narrator", characters)
            for local_i, (_idx, seg) in enumerate(batch)
        }
        if audit_hints:
            local_hints = {
                local_i: audit_hints[idx]
                for local_i, (idx, _seg) in enumerate(batch)
                if audit_hints.get(idx)
            }
        else:
            local_hints = {}
        prompt = build_speaker_prompt_batch(
            items, names,
            hints=local_hints or None,
            contexts=local_contexts,
            current_speakers=local_current,
        )
        batch_results = get_ollama_response_batch(
            prompt, ollama_url, model_name, n_items=len(batch), num_ctx=num_ctx
        )

        # Fallback: se o lote falhou (dict vazio) ou veio incompleto,
        # processar individualmente apenas os que faltaram — preserva
        # a robustez do comportamento anterior sem perder a vantagem de
        # velocidade nos casos (normais) em que o lote funciona.
        missing_local_ids = [i for i in range(len(batch)) if i not in batch_results]
        for local_i in missing_local_ids:
            idx, seg = batch[local_i]
            text = seg.get("text", "")
            prompt_single = build_speaker_prompt(
                text, names,
                context=local_contexts.get(local_i, ""),
                current_speaker=local_current.get(local_i, ""),
            )
            resposta = get_ollama_response(prompt_single, ollama_url, model_name, num_ctx=num_ctx)
            if resposta:
                batch_results[local_i] = resposta

        for local_i, (idx, seg) in enumerate(batch):
            resposta = batch_results.get(local_i)
            if not resposta:
                continue
            current_id = seg.get("character_id", "narrator")
            resposta_clean = resposta.strip().lower()
            if resposta_clean in ("narrator", "narrador", "narradora"):
                suggested_id = "narrator"
            else:
                suggested_id = name_to_id.get(resposta_clean)
                if not suggested_id:
                    for nome, cid in name_to_id.items():
                        if resposta_clean in nome or nome in resposta_clean:
                            suggested_id = cid
                            break

            if suggested_id and suggested_id != current_id:
                seg_type = str(seg.get("type") or "").strip().lower()
                if (suggested_id == "narrator" and seg_type in ("", "dialogue")
                        and str(current_id or "narrator") != "narrator"):
                    log_fn(
                        f"   ↩️ Segmento {idx}: '{current_id}' → 'narrator' ignorado "
                        "(uma fala não passa a narrator)"
                    )
                    continue
                log_fn(f"   ✏️ Segmento {idx}: '{current_id}' → '{suggested_id}' (modelo sugeriu '{resposta}')")
                corrections[idx] = suggested_id

        log_fn(f"   📦 Lote {batch_num + 1}/{len(batches)} processado ({len(batch)} segmentos).")

    for idx, new_id in corrections.items():
        segments[idx]["character_id"] = new_id

    memory_failed = llm_backend.basalt_memory_failed_since(memory_errors_before)
    if memory_failed:
        log_fn(f"⚠️ Revisão de falas: {len(corrections)} correção(ões) proposta(s).")
        log_fn(llm_backend.basalt_memory_warning())
    else:
        log_fn(f"✅ Revisão de falas: {len(corrections)} correção(ões) proposta(s).")

    # ---- Parte 2: verificar texto em falta ---------------------------------
    missing_blocks: List[str] = []
    if original_text:
        log_fn("📄 A verificar possíveis omissões de texto...")
        missing_blocks = find_missing_text(original_text, segments, log_fn=log_fn)

    return segments, corrections, missing_blocks