# core/voice_profile.py
# ─── Perfil de voz das personagens: normalização PT-PT ────────────────────────
"""Normaliza as descrições de voz das personagens.

Regras do projeto (pedido do utilizador):
1. Todas as personagens falam **português de Portugal** (PT-PT). O único
   sotaque que se preserva é o **português do Brasil**, e só quando a própria
   descrição mostra que a personagem é brasileira ("brasileiro", "do Brasil").
2. Frases que não informam nada sobre a voz são substituídas por informação
   útil:
   - "sotaque não especificado" / "sotaque neutro" / "sotaque americano
     padrão" → "português de Portugal";
   - "tom não especificado" → "tom neutro";
   - "idade não especificada" → removida (a idade não é inferível daí).
3. O nome da personagem NUNCA aparece entre parênteses na descrição —
   "(Jovem Boné)" não é uma característica de voz.

O módulo é usado em três sítios: na Fase 1 da análise (descrições vindas do
modelo), no pós-processamento (`clean_character_descriptions`) e ao carregar
uma análise guardada na UI (análises antigas ficam logo corrigidas).
"""

import re
import unicodedata
from typing import Any, Dict, Mapping

PT_ACCENT = "português de Portugal"
BR_ACCENT = "português do Brasil"

# ── Género: a informação que decide o timbre ────────────────────────────────
# Os motores só distinguem ``female``/``male``; tudo o que não reconhecem cai
# no masculino. Uma descrição "Voz neutra" era por isso uma voz masculina
# garantida — mesmo para uma Monica. O género passa a ser informação explícita
# do elenco (campo ``gender``), inferida com regras em vez de deixada ao acaso.
FEMININE = "feminina"
MASCULINE = "masculina"
# Ausência de pista de género. ATENÇÃO: na descrição, "neutra" é o TOM — voz
# sem expressão — e não um género; por isso o género nunca é escrito como
# "neutra" (só "feminina"/"masculina"), e este valor nunca vai para o JSON.
NEUTRAL = "neutra"

# Toda a personagem do elenco tem de ter um género explícito. Sem pista na
# descrição, no campo, no nome ou no ID, usa-se o mesmo masculino que os
# motores usam por omissão — o campo nunca fica vazio/None.
CHARACTER_DEFAULT_GENDER = MASCULINE

# ── Marcadores de sotaque ────────────────────────────────────────────────────
_PT_MARKERS = re.compile(
    r"portug(?:u[êe]s|esa)\s+de\s+portugal|portug(?:u[êe]s|esa)\s+europe[ua]|"
    r"portugal\s+continental|de\s+lisboa|\blisboa\b|pt-?pt",
    re.IGNORECASE,
)
_BR_MARKERS = re.compile(
    r"brasileir|do\s+brasil|pt-?br", re.IGNORECASE
)

# Cláusulas que mencionam sotaque/acento
_ACCENT_WORD = re.compile(r"\b(?:sotaque|acento|accent)\b", re.IGNORECASE)

# Frases que não dizem nada
_UNCLEAR_TONE = re.compile(
    r"tom\s+(?:n[ãa]o\s+especificad[oa]|n[ãa]o\s+definid[oa]|indefinid[oa]|desconhecid[oa]|neutro)",
    re.IGNORECASE,
)
_UNCLEAR_AGE = re.compile(
    r"idade\s+(?:n[ãa]o\s+especificad[oa]|n[ãa]o\s+definid[oa]|indefinid[oa]|desconhecid[oa])",
    re.IGNORECASE,
)

# Parênteses no fim da descrição: "(Jovem Boné)"
_PARENTHETICAL = re.compile(r"\s*\(([^()]*)\)")
_CLAUSE_SPLIT = re.compile(r"(?<=[,;:.])\s+")

_VOICE_WORDS = re.compile(r"\bvoz\b|\btom\b|\bidade\b", re.IGNORECASE)
_GENERIC_FALLBACK = re.compile(
    r"^voz\s+(?:neutra|feminina|masculina),\s*portugu[êe]s\s+de\s+portugal,\s*tom\s+neutro\.?$",
    re.IGNORECASE,
)
# "Voz neutra" = entrega sem expressão. É tom, não género: quando o género é
# conhecido, acrescenta-se "tom neutro" em vez de apagar essa informação.
_NEUTRAL_VOICE = re.compile(r"\bvoz\s+neutra\b", re.IGNORECASE)
_NEUTRAL_TONE = re.compile(
    r"\btom\s+neutro\b|\bsem\s+express[ãa]o\b|\bmon[óo]ton|\bchapad[oa]\b",
    re.IGNORECASE,
)

# ── Pistas de género (nome/ID) ───────────────────────────────────────────────
# Formas explícitas com fronteira de palavra nas duas pontas: "irma" não
# pode casar com "irmão" (os acentos já foram removidos na normalização).
_FEMININE_STEMS = (
    "mulher", "mulheres", "menina", "meninas", "rapariga", "raparigas",
    "senhora", "senhoras", "feminina", "feminino", "femininas", "femininos",
    "female", "woman", "women", "girl", "girls", "lady", "mrs", "miss",
    "sra", "mae", "maes", "irma", "irmas", "tia", "tias", "filha",
    "filhas", "esposa", "esposas", "namorada", "namoradas", "madrinha",
    "madrinhas", "comadre",
)
_MASCULINE_STEMS = (
    "homem", "homens", "menino", "meninos", "rapaz", "rapazes", "senhor",
    "senhores", "masculina", "masculino", "masculinas", "masculinos",
    "male", "man", "men", "boy", "boys", "mr", "sr", "srs", "pai", "pais",
    "irmao", "irmaos", "tio", "tios", "filho", "filhos", "esposo",
    "esposos", "marido", "maridos", "namorado", "namorados", "padrinho",
    "compadre",
)


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )


def _words(text: str) -> set:
    """Palavras normalizadas (minúsculas, sem acentos, sem pontuação)."""
    flat = _strip_accents(str(text or "")).lower()
    return {w for w in re.split(r"[^a-z0-9]+", flat) if w}


# ── Nomes próprios com género inequívoco ────────────────────────────────────
# Uma lista fixa nunca cobre um livro novo, por isso ela é só a primeira
# linha: as terminações (-a feminino, -o masculino — ver ``_suffix_gender``)
# apanham os nomes que faltam. Escrevem-se com acentos por legibilidade; a
# comparação é feita sem acentos e em minúsculas.
_FEMININE_NAMES = frozenset()
_MASCULINE_NAMES = frozenset()


def _name_set(text: str) -> frozenset:
    return frozenset(
        _strip_accents(w).lower() for w in text.split() if w and not w.startswith("#")
    )


# Nomes portugueses correntes, nomes de séculos passados que ainda aparecem em
# romances e nomes estrangeiros frequentes em traduções PT-PT (o projeto já
# gerou livros com Tanner, Casey, Audrey, Clyde...). Nomes unissexo (Casey,
# Alex, Sam, Andrea) ficam de fora de propósito: sem pista, ficam neutros.
_FEMININE_NAMES = _name_set("""
    ana alice amélia amanda beatriz bárbara camila carla carolina catarina
    cecília clara cláudia cristina daniela débora diana dulce eduarda elisa
    elsa ema emília estefânia eva fátima fernanda filipa gabriela glória
    helena inês iolanda irene isabel ivone joana joaquina josefina judite
    júlia juliana laura leonor lídia liliana lúcia luísa madalena mafalda
    manuela márcia margarida maria mariana marisa marta matilde mónica mônica
    monica natália nazaré noémia núria odete olívia patrícia paula raquel
    rebeca regina renata rita rosa rosália rute salomé sandra sara sofia
    solange susana tânia teresa vera verónica vitória
    adelaide ágata alberta alexandra alzira antónia aurora benvinda
    bernardete branca brígida carlota carmo célia clementina conceição
    constança custódia dalila delmira doroteia efigénia ermelinda ernestina
    eugénia eulália eunice felícia fidélia firmina flora genoveva gertrudes
    graça guilhermina hortense ilda ilídia isaura jacinta jesuína leocádia
    leonilde leopoldina lucrécia ludovina lurdes luzia marcelina micaela
    milena miriam narcisa natividade neusa norberta orlanda otília palmira
    páscoa perpétua prudência quitéria rosário rosinda sabina serafina
    silvana teodora teodolinda teófila tomásia urbana valentina vanda
    virgínia zulmira
    audrey ava beatrice carol celeste chloe claire dorothy elizabeth ellen
    emily emma evelyn grace hannah helen jacqueline jane janet jennifer jessica
    jill julie kaitlyn kara karen kate katherine laquishe lexi
    linda lucy margaret mary megan michelle mollie molly nancy
    nicole olivia pamela rachel rose ruth sarah sharon sophie susan tiffany
    victoria wendy ashley brittany deborah diane judith
""")

_MASCULINE_NAMES = _name_set("""
    afonso alberto alexandre álvaro andré ângelo antónio armando artur augusto
    bernardo bruno carlos césar cristiano daniel david diogo duarte edgar
    eduardo emanuel fábio fernando filipe francisco gabriel gonçalo guilherme
    gustavo henrique hugo igor ivo jaime joaquim joão jorge josé júlio leandro
    leonardo lourenço luís manuel marco mário martim mateus matias miguel
    nelson nuno óscar paulo pedro rafael raúl ricardo roberto rodrigo rúben
    rui salvador samuel sandro santiago sebastião sérgio simão telmo tiago
    valter vasco vicente vítor xavier
    adão adriano agostinho albano aleixo alfredo amadeu américo aníbal anselmo
    aquilino aristides arnaldo arsenio aurélio baltasar barnabé bartolomeu
    bento bonifácio brás caetano casimiro cesário cipriano custódio damião
    dinis dionísio domingos edmundo egas elói emídio epifânio ernesto estêvão
    eusébio fausto feliciano félix fernão fradique frederico gaspar gervásio
    gil gilberto godofredo gregório heitor hélio hermenegildo higino horácio
    humberto inácio isaac jacinto januário jerónimo jesuíno jordão josué
    julião justino lázaro leocádio ludgero macário mamede manoel marcelo
    martinho máximo melchior mendo modesto narciso nataniel nazário nicolau
    norberto octávio olavo onofre orlando osório otelo patrício paulino
    plácido policarpo quintino raimundo raul reginaldo reinaldo remígio
    renato rogério romão roque rosendo rufino sabino salomão serafim severino
    silvano silvério sisenando teobaldo teodoro teotónio tibério timóteo
    tobias tomé torcato ubaldo ulisses urbano valentim valério venceslau
    veríssimo virgílio xisto zacarias zé
    adam alan albert allen andrew anthony arthur ben benjamin bill bob brian
    bruce charles charlie chris christopher clyde colin craig dan dean donald
    donley douglas edward eric ethan frank garrett gary george gordon gregory
    harry henry howard howie ian jack jacob james jason jeffrey jeremy jerry jim
    joe john johnny
    jonathan jordan joseph josh joshua justin keith kevin kurt larry lawrence
    lee leo louis luke mark martin matthew michael mike mitch nathan neil
    nicholas nick patrick peter philip ralph randall ray richard rick robert
    roger ronald
    ross roy ryan scott sean seth shane simon stephen steve steven stuart
    tanner terry tim timothy todd tom tony travis troy tyler vincent wade
    walter warren wayne william zack
""")

# Terminadas em -a mas masculinas. Raras, mas existem (e "Luca" em PT é nome
# de homem em metade dos casos, por isso fica aqui em vez de arriscar).
_MASCULINE_IN_A = _name_set("luca joshua elisha")

# Palavras que descrevem uma pessoa sem dizer o género (ou que falam de um
# papel, não de uma pessoa): a terminação não decide nada nestes casos.
_GENDER_NEUTRAL_NOUNS = _name_set("""
    crianca criancas pessoa pessoas testemunha testemunhas vitima vitimas
    guarda guardas jornalista jornalistas artista artistas motorista
    motoristas turista turistas cliente clientes estudante estudantes chefe
    chefes guia guias sombra sombras figura figuras voz vozes jovem jovens
    policia policias agente agentes companhia companhias
""")

# Palavras de ligação: não têm género nem são nomes.
_SUFFIX_STOP = _name_set("a o as os e de da do das dos la lo le y")

_RX_FEMININE_STEMS = re.compile(r"\b(?:" + "|".join(_FEMININE_STEMS) + r")\b")
_RX_MASCULINE_STEMS = re.compile(r"\b(?:" + "|".join(_MASCULINE_STEMS) + r")\b")


def infer_gender_from_name(name: str, cid: str = "") -> str:
    """Infere o género a partir do nome/ID: 'feminina', 'masculina' ou 'neutra'.

    Três pistas, por ordem de força:

    1. Palavras de papel/parentesco com género gramatical ("mulher", "irmã",
       "o rapaz") — palavras completas, por isso "irma" não casa com "irmão";
    2. Nomes próprios da lista acima ("Monica", "Tanner");
    3. Terminação do primeiro nome que sobrevive às duas pistas anteriores:
       -a é feminino ("Verónica") e -o é masculino ("Rodrigo").

    Sem pista nenhuma devolve 'neutra' — nunca se adivinha contra o texto.
    """
    flat = _strip_accents(f"{name} {cid}").lower()
    fem_prefix = re.match(r"^\s*(?:a|uma)[\s_]", flat) is not None
    masc_prefix = re.match(r"^\s*(?:o|um)[\s_]", flat) is not None
    if _RX_FEMININE_STEMS.search(flat) or fem_prefix:
        return FEMININE
    if _RX_MASCULINE_STEMS.search(flat) or masc_prefix:
        return MASCULINE

    tokens = [t for t in re.split(r"[^a-z]+", flat) if t]
    for token in tokens:
        if token in _FEMININE_NAMES:
            return FEMININE
        if token in _MASCULINE_NAMES:
            return MASCULINE
        if token in _GENDER_NEUTRAL_NOUNS:
            return NEUTRAL

    # Terminação: -a é pista feminina em qualquer posição ("Lexi Barta");
    # -o só conta no primeiro nome ("Osvaldo"), porque terminar em -o é comum
    # em apelidos ("Jill Fritzo") e não diz nada sobre quem é a personagem.
    for token in tokens:
        if _suffix_gender(token) == FEMININE:
            return FEMININE
    first = next(
        (t for t in tokens
         if len(t) >= 3 and t not in _SUFFIX_STOP
         and t not in _GENDER_NEUTRAL_NOUNS),
        "",
    )
    if first and _suffix_gender(first) == MASCULINE:
        return MASCULINE
    return NEUTRAL


def _suffix_gender(token: str) -> str:
    """Género pela terminação do nome — só quando ela é uma pista real."""
    if len(token) < 3 or token in _SUFFIX_STOP or token in _GENDER_NEUTRAL_NOUNS:
        return NEUTRAL
    if token in _MASCULINE_IN_A:
        return MASCULINE
    if token.endswith("a"):
        return FEMININE
    if token.endswith("o"):
        return MASCULINE
    return NEUTRAL


def described_gender(description: str) -> str:
    """Género que a própria descrição afirma ("Voz feminina", "homem idoso").

    Quando a descrição diz as duas coisas ("voz masculina, mas suave como a de
    uma mulher"), vale a primeira menção: é a que descreve o timbre.
    """
    flat = _strip_accents(str(description or "")).lower()
    fem = _RX_FEMININE_STEMS.search(flat)
    masc = _RX_MASCULINE_STEMS.search(flat)
    if fem and masc:
        return FEMININE if fem.start() < masc.start() else MASCULINE
    if fem:
        return FEMININE
    if masc:
        return MASCULINE
    return NEUTRAL


# Valores que o modelo (ou o utilizador) pode escrever no campo ``gender``.
_GENDER_ALIASES = {
    "f": FEMININE, "fem": FEMININE, "feminino": FEMININE,
    "feminina": FEMININE, "female": FEMININE, "woman": FEMININE,
    "girl": FEMININE, "mulher": FEMININE, "rapariga": FEMININE,
    "m": MASCULINE, "masc": MASCULINE, "masculino": MASCULINE,
    "masculina": MASCULINE, "male": MASCULINE, "man": MASCULINE,
    "boy": MASCULINE, "homem": MASCULINE, "rapaz": MASCULINE,
    "neutro": NEUTRAL, "neutra": NEUTRAL, "neutral": NEUTRAL,
    "unknown": NEUTRAL, "desconhecido": NEUTRAL, "desconhecida": NEUTRAL,
    "indefinido": NEUTRAL, "indefinida": NEUTRAL, "n/a": NEUTRAL, "": NEUTRAL,
}


def normalize_gender_field(value: Any) -> str:
    """Campo ``gender`` do elenco em 'feminina'/'masculina'/'neutra'.

    Aceita as formas que o modelo já devolveu ("feminino", "F", "female",
    "desconhecido") para a mesma informação não ficar com dois vocabulários.
    """
    key = str(value or "").strip().lower()
    if key in _GENDER_ALIASES:
        return _GENDER_ALIASES[key]
    return _GENDER_ALIASES.get(re.sub(r"[^a-z]", "", _strip_accents(key)), NEUTRAL)


# ── Narrador: quem conta a história decide a voz da narração ────────────────
# O narrador não é uma personagem: ninguém diz «disse ela» dele. A pista está
# na voz do próprio texto — a concordância da 1.ª pessoa quando é ele que conta
# («estava cansado» / «estava cansada»), a forma como se apresenta, ou como o
# livro o descreve. Quem lê o livro é o modelo (Fase 1); sem pista nenhuma, o
# projeto assume narrador HOMEM — é a omissão declarada, não um palpite.
NARRATOR_DEFAULT_GENDER = MASCULINE

# Com ponto final: é a forma normalizada que o resto do pipeline produz
# (`standardize_voice_description`). Sem ele, o narrador mudava de descrição a
# cada `normalize_character_voices` — e a descrição entra na chave do cache de
# áudio, o que deitaria fora a narração já gerada sem a voz ser outra.
NARRATOR_DESCRIPTIONS = {
    MASCULINE: f"Voz {MASCULINE} madura, {PT_ACCENT}.",
    FEMININE: f"Voz {FEMININE} madura, {PT_ACCENT}.",
}


def narrator_description(gender: Any = "") -> str:
    """Descrição de voz do narrador para o género decidido (homem por omissão)."""
    resolved = FEMININE if normalize_gender_field(gender) == FEMININE else MASCULINE
    return NARRATOR_DESCRIPTIONS[resolved]


def narrator_gender(votes: Mapping[str, Any] | None = None,
                    gender: Any = "") -> str:
    """Género do narrador: o explícito manda, senão a maioria dos votos.

    ``votes`` são os votos do modelo, um por bloco lido (ver
    ``discover_characters``): só os blocos com pista no texto é que votam, e
    ganha a maioria simples. Empate — um bloco a dizer homem e outro mulher —
    ou ausência total de votos não é pista nenhuma: fica homem, a omissão do
    projeto.
    """
    explicit = normalize_gender_field(gender)
    if explicit != NEUTRAL:
        return explicit
    contagem = {FEMININE: 0, MASCULINE: 0}
    for chave, quantos in (votes or {}).items():
        resolvido = normalize_gender_field(chave)
        if resolvido not in contagem:
            continue
        try:
            contagem[resolvido] += int(quantos)
        except (TypeError, ValueError):
            continue
    if contagem[FEMININE] > contagem[MASCULINE]:
        return FEMININE
    return NARRATOR_DEFAULT_GENDER


def narrator_entry(name: str = "Narrador", gender: Any = "",
                   description: str = "") -> Dict[str, Any]:
    """Entrada do elenco do narrador, com género e descrição coerentes.

    Uma descrição que já afirma o género (vinda do modelo ou editada no
    painel) é preservada: é ela que decide a voz, e o campo ``gender`` fica a
    concordar com ela em vez de a contradizer — a descrição manda em
    ``character_gender`` (e no banco de vozes), o campo é a rede de recurso.
    """
    existente = str(description or "").strip()
    da_descricao = described_gender(existente)
    if da_descricao != NEUTRAL:
        resolvido = da_descricao
    else:
        resolvido = narrator_gender(gender=gender)
    entrada: Dict[str, Any] = {
        "name": str(name or "Narrador"),
        "type": "narrator",
        "description": existente or narrator_description(resolvido),
    }
    if resolvido != NEUTRAL:
        entrada["gender"] = resolvido
    return entrada


# Um só sítio decide o que é o papel de narração — o banco de vozes
# (`tts/voice_bank.py`) usa esta regra em vez de manter uma segunda cópia dela.
NARRATOR_VOICE_TERMS = re.compile(
    r"\bnarrador|\bnarradora|\bnarra[cç][aã]o\b|\bnarration\b|\bnarrator\b",
    re.IGNORECASE,
)


def is_narrator_id(cid: Any) -> bool:
    """True para o ID/papel de narração ("narrator", "narrador", "narradora")."""
    return bool(NARRATOR_VOICE_TERMS.search(str(cid or "").replace("_", " ")))


# ── Modo de voz: descrição (design) ou clonagem ──────────────────────────────
# `voice_mode` é uma escolha do utilizador, não um efeito secundário da
# existência de um WAV. Antes, ter `ref_audio` (âncora, voz do banco) fazia a
# app clonar mesmo quando o painel dizia "design": a caixa era decorativa.
# Agora a chave decide, e sem chave vale o comportamento histórico (clonar se
# houver referência), para as análises antigas continuarem a soar como antes.
VOICE_MODE_DESIGN = "design"
VOICE_MODE_CLONE = "clone"
VOICE_MODES = (VOICE_MODE_DESIGN, VOICE_MODE_CLONE)


def character_voice_mode(cdata: Any) -> str:
    """Modo de voz efetivo da personagem ("design" ou "clone")."""
    data = cdata if isinstance(cdata, dict) else {}
    mode = str(data.get("voice_mode") or "").strip().lower()
    if mode in VOICE_MODES:
        return mode
    return VOICE_MODE_CLONE if data.get("ref_audio") else VOICE_MODE_DESIGN


def character_uses_clone(cdata: Any) -> bool:
    """True se a voz desta personagem deve ser clonada de uma referência."""
    return character_voice_mode(cdata) == VOICE_MODE_CLONE


def character_gender(cdata: Any, cid: str = "") -> str:
    """Género que decide a voz: descrição > campo ``gender`` > nome/ID.

    A descrição vem primeiro porque é o que o utilizador edita no painel: se
    escreveu "Voz feminina", é essa a voz que quer ouvir. O campo ``gender``
    só entra quando a descrição não diz nada (o caso da "Voz neutra").
    """
    data = cdata if isinstance(cdata, dict) else {"name": str(cdata or "")}
    explicit = described_gender(str(data.get("description") or ""))
    if explicit != NEUTRAL:
        return explicit
    stored = normalize_gender_field(data.get("gender"))
    if stored != NEUTRAL:
        return stored
    return consistent_gender(str(data.get("name") or ""), str(cid))


def consistent_gender(name: str = "", cid: str = "") -> str:
    """Género sustentado pelo ID — e pelo nome só quando este corresponde ao ID.

    O ID é a identidade estável. O modelo já devolveu o nome de outra pessoa
    para um ID ("vince_thomas" com name="Jovem Mulher Cabelos Loiros"): nesse
    caso o nome é ignorado em vez de contaminar o género da voz.
    """
    from_cid = infer_gender_from_name(str(cid or "").replace("_", " "))
    if from_cid != NEUTRAL:
        return from_cid

    name = str(name or "").strip()
    if not name:
        return NEUTRAL
    try:
        from core.speaker_attribution import make_character_id
        name_is_reliable = make_character_id(name) == str(cid or "")
    except Exception:
        name_is_reliable = True
    if not name_is_reliable:
        return NEUTRAL
    return infer_gender_from_name(name)


def fallback_voice_description(name: str = "", cid: str = "",
                               gender: str = "") -> str:
    """Descrição mínima e utilizável quando o modelo não deu nenhuma.

    Não inclui o nome (nem entre parênteses): repetir quem é a personagem não
    diz nada sobre a voz. O género vem do campo do elenco, da descrição
    anterior ou do nome/ID — o único caso em que fica "neutra" é quando não
    há mesmo pista nenhuma.
    """
    resolved = normalize_gender_field(gender)
    if resolved == NEUTRAL:
        resolved = consistent_gender(name or cid.replace("_", " "), cid)
    return f"Voz {resolved}, {PT_ACCENT}, tom neutro."


def strip_name_parenthetical(description: str, name: str = "", cid: str = "") -> str:
    """Remove parênteses que só repetem o nome da personagem.

    "(Jovem Boné)" é removido; "(17 anos)" ou "(irmã de Casey)" ficam — só
    desaparece o parêntesis cujo conteúdo é um subconjunto das palavras do
    nome/ID, isto é, que não acrescenta característica nenhuma.
    """
    name_words = _words(name) | _words(str(cid).replace("_", " "))
    if not name_words:
        return description

    def _repl(match: "re.Match") -> str:
        inner = _words(match.group(1))
        if inner and inner <= name_words:
            return ""
        return match.group(0)

    return _PARENTHETICAL.sub(_repl, description)


def is_generic_voice_fallback(description: str) -> bool:
    """True se a descrição é o preenchimento genérico (sem idade nem carácter)."""
    return bool(_GENERIC_FALLBACK.match(str(description or "").strip()))


def prefer_voice_description(current: str, candidate: str) -> str:
    """Escolhe a melhor descrição entre duas (usada ao fundir personagens).

    Descrições genéricas nunca ganham a uma descrição real — antes ganhavam
    por serem mais longas, o que deixava a personagem sem característica
    nenhuma depois da fusão.
    """
    cur = str(current or "").strip()
    cand = str(candidate or "").strip()
    if not cur:
        return cand
    if not cand:
        return cur
    cur_generic = is_generic_voice_fallback(cur)
    cand_generic = is_generic_voice_fallback(cand)
    if cur_generic != cand_generic:
        return cand if cur_generic else cur
    return cand if len(cand) > len(cur) else cur


def _clause_punctuation(clause: str) -> str:
    stripped = clause.rstrip()
    if stripped and stripped[-1] in ".,;:!?":
        return stripped[-1]
    return "."


def _render(replacement: str, clause: str, sentence_start: bool) -> str:
    """Substitui a cláusula, mantendo a pontuação e as maiúsculas devidas."""
    text = replacement
    if sentence_start and text:
        text = text[:1].upper() + text[1:]
    return text + _clause_punctuation(clause)


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;])(?:\s*\1)+", r"\1", text)
    text = re.sub(r",\s*\.", ".", text)
    text = re.sub(r"^[\s,;.]+", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if text and text[-1] not in ".!?":
        text = text.rstrip(",;: ") + "."
    return text


def standardize_voice_description(description: str, name: str = "",
                                  cid: str = "", gender: str = "") -> str:
    """Devolve a descrição de voz normalizada (PT-PT por omissão).

    ``gender`` é o campo do elenco ("feminina"/"masculina"/""); só é usado
    quando a descrição não diz nada sobre o género. Idempotente: aplicar duas
    vezes devolve o mesmo texto.
    """
    desc = re.sub(r"\s+", " ", str(description or "")).strip()
    if not desc:
        return fallback_voice_description(name, cid, gender)

    desc = strip_name_parenthetical(desc, name, cid)
    desc = _tidy(desc)

    # "Voz neutra" diz o tom, não o género — e é o género que decide o timbre
    # (sem ele, o motor gera voz masculina). Se houver género na descrição,
    # no campo do elenco, no nome ou no ID, escreve-se ao lado do tom: o motor
    # lê a descrição, não o JSON.
    #
    # Só se escreve o FEMININO: o masculino já é a voz de recurso dos motores,
    # e reescrever a descrição de todos os homens do livro mudava a chave do
    # cache de áudio e obrigava a regerar milhares de segmentos sem que a voz
    # fosse diferente. O campo `gender` é gravado à mesma (não entra na chave).
    if described_gender(desc) == NEUTRAL and _VOICE_WORDS.search(desc):
        resolved = normalize_gender_field(gender)
        if resolved == NEUTRAL:
            resolved = consistent_gender(name, cid)
        if resolved == FEMININE:
            if _NEUTRAL_VOICE.search(desc):
                replacement = f"Voz {resolved}"
                if not _NEUTRAL_TONE.search(desc):
                    replacement += ", tom neutro"   # preserva o tom original
                desc = _NEUTRAL_VOICE.sub(replacement, desc, count=1)
            else:
                desc = f"{desc.rstrip('.!?')}. Voz {resolved}."

    brazilian = bool(_BR_MARKERS.search(desc))
    target = BR_ACCENT if brazilian else PT_ACCENT
    looks_like_voice = bool(_VOICE_WORDS.search(desc))

    clauses = [c for c in _CLAUSE_SPLIT.split(desc) if c.strip()]
    out = []
    accent_inserted = False
    sentence_start = True
    for clause in clauses:
        low = clause.lower()
        if _UNCLEAR_AGE.search(low):
            # "idade não especificada" não é característica de nada
            sentence_start = False
            continue
        # Qualquer cláusula que fale de sotaque (ou que seja só "português de
        # Portugal" / "português do Brasil") é substituída por UM sotaque
        # único no local da primeira menção; menções repetidas desaparecem.
        is_accent = (
            bool(_ACCENT_WORD.search(low))
            or bool(_PT_MARKERS.search(low))
            or (brazilian and bool(_BR_MARKERS.search(low)))
        )
        if is_accent:
            if not accent_inserted:
                if _PT_MARKERS.search(low) and not brazilian:
                    # Já é português de Portugal (ex.: "sotaque de Lisboa"):
                    # preserva-se em vez de se perder o detalhe.
                    out.append(clause)
                else:
                    out.append(_render(target, clause, sentence_start))
                accent_inserted = True
        elif _UNCLEAR_TONE.search(low):
            out.append(_render("tom neutro", clause, sentence_start))
        else:
            out.append(clause)
        sentence_start = clause.rstrip().endswith((".", "!", "?"))

    if not out:
        return fallback_voice_description(name, cid)

    if not accent_inserted and looks_like_voice:
        last = out[-1].rstrip(",;: ")
        if last and last[-1] not in ".!?":
            last += "."
        out[-1] = last
        out.append(target[:1].upper() + target[1:] + ".")

    text = _tidy(" ".join(out))
    if not text:
        return fallback_voice_description(name, cid)
    return text[:1].upper() + text[1:] if text[:1].islower() else text


def normalize_character_voices(characters: Dict[str, Any]) -> int:
    """Normaliza as descrições de voz e garante o género de todo o elenco.

    Toda a personagem fica com ``gender`` explícito (``feminina`` ou
    ``masculina``). Sem pista na descrição, no campo, no nome ou no ID, usa-se
    ``CHARACTER_DEFAULT_GENDER`` — o mesmo masculino que os motores usam por
    omissão — em vez de deixar o campo vazio.

    Devolve o número de entradas alteradas (descrição e/ou género), para a UI
    poder gravar só quando algo mudou de facto.
    """
    if not isinstance(characters, dict):
        return 0
    changed = 0
    for cid, cdata in characters.items():
        if not isinstance(cdata, dict):
            continue
        old = str(cdata.get("description", ""))
        gender = character_gender(cdata, str(cid))
        if gender == NEUTRAL:
            gender = CHARACTER_DEFAULT_GENDER
        new = standardize_voice_description(
            old, name=str(cdata.get("name") or ""), cid=str(cid),
            gender=gender,
        )
        touched = False
        if new and new != old:
            cdata["description"] = new
            touched = True
        # O género fica no elenco (e não é reinventado a cada segmento): é o
        # que o motor usa e o que o utilizador vê/edita no JSON. Toda a
        # personagem o tem — inclusive as que não falam.
        if cdata.get("gender") != gender:
            cdata["gender"] = gender
            touched = True
        if touched:
            changed += 1
    return changed
