# core/speaker_attribution.py
# ─── Atribuição determinística de falas ─────────────────────────────────────
# O Ollama segmenta bem (separa fala, tag e narração), mas erra o FALANTE com
# frequência: em "Contando Milagres" ~71% das falas ficaram em "narrator",
# mesmo quando o parágrafo dizia "– disse Casey". O modelo também inventa
# personagens a partir da ficha técnica (créditos editoriais) na Fase 1.
#
# Este módulo corrige os dois problemas sem depender do modelo:
#   1. `filter_discovery_text` remove parágrafos de créditos/front matter do
#      texto enviado à descoberta de personagens.
#   2. `attribute_dialogue` relê o texto original, divide cada parágrafo de
#      diálogo pelos travessões (a convenção do livro) e atribui:
#        - a fala imediatamente antes/depois de uma tag a quem a tag nomeia;
#        - as falas sem tag por alternância entre os dois últimos falantes
#          conhecidos da cena, mas SÓ quando o modelo as pôs em "narrator"
#          (nunca sobrepõe uma atribuição já existente).
#      Personagens nomeadas nas tags que não existem no elenco são criadas
#      com um id estável (casey, mitch, ...), em vez de caírem no narrador.
#   3. `_CharacterIndex` mapeia alcunhas e descrições para o elenco já
#      descoberto — "Boné" (de "Jovem Boné"), "a garota", "a moça de
#      cabelos escuros", "o rapaz do boné" — para que um tag como "disse a
#      garota" não crie uma personagem duplicada e para que a narração
#      conte como presença na cena (só com um único candidato inequívoco).

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

# Verbos dicendi usados para reconhecer uma tag de diálogo. A lista é
# deliberadamente generosa: uma tag não reconhecida faz a fala cair na
# alternância (ou ficar como está), nunca atribuída à pessoa errada.
_DICENDI = (
    # Dizer e declarar
    "disse", "diz", "digo", "dizem", "dizia", "diziam",
    "disseram", "diria", "diriam", "declarou", "declara", "declaram",
    "declarava", "declararam", "afirmou", "afirma", "afirmam", "afirmava",
    "afirmaram", "asseverou", "assevera", "asseveram", "asseveraram", "sentenciou",
    "sentencia", "sentenciam", "sentenciaram", "proclamou", "proclama", "proclamam",
    "proclamaram", "decretou", "decreta", "decretam", "decretaram", "anunciou",
    "anuncia", "anunciam", "anunciava", "anunciaram", "comunicou", "comunica",
    "comunicam", "comunicaram", "informou", "informa", "informam", "informaram",
    "revelou", "revela", "revelam", "revelaram", "divulgou", "divulga",
    "divulgam", "divulgaram", "noticiou", "noticia", "noticiam", "noticiaram",
    "contou", "conta", "contam", "contava", "contaram", "contei",
    "narrou", "narra", "narram", "narraram", "relatou", "relata",
    "relatam", "relataram", "descreveu", "descreve", "descrevem", "descreveram",
    "referiu", "refere", "referem", "referiram", "mencionou", "menciona",
    "mencionam", "mencionaram",

    # Perguntar
    "perguntou", "pergunta", "perguntam", "perguntava", "perguntavam", "perguntaram",
    "perguntei", "pergunto", "indagou", "indaga", "indagam", "indagava",
    "indagaram", "indaguei", "questionou", "questiona", "questionam", "questionaram",
    "inquiriu", "inquire", "inquiriam", "inquiriram", "interpelou", "interpela",
    "interpelam", "interpelaram", "apostrofou", "apostrofa", "apostrofam", "apostrofaram",

    # Responder e replicar
    "respondeu", "responde", "respondem", "respondia", "respondiam", "responderam",
    "respondi", "respondo", "replicou", "replica", "replicam", "replicava",
    "replicaram", "replicei", "retrucou", "retruca", "retrucam", "retrucava",
    "retrucaram", "retruquei", "revidou", "revida", "revidam", "revidaram",
    "contrapôs", "contrapõe", "contrapõem", "contrapuseram", "redarguiu", "redargui",
    "redarguiram", "tornou",

    # Falar e pronunciar
    "falou", "fala", "falo", "falam", "falava", "falavam",
    "falaram", "falei", "pronunciou", "pronuncia", "pronunciam", "pronunciaram",
    "proferiu", "profere", "proferem", "proferiram", "articulou", "articula",
    "articulam", "articularam",

    # Vozes baixas
    "murmurou", "murmura", "murmuram", "murmurava", "murmuraram", "murmurei",
    "sussurrou", "sussurra", "sussurram", "sussurrava", "sussurraram", "sussurrei",
    "cochichou", "cochicha", "cochicham", "cochicharam", "resmungou", "resmunga",
    "resmungam", "resmungaram", "rosnou", "rosna", "rosnam", "rosnaram",
    "grunhiu", "grunhe", "grunhem", "grunhiram",

    # Gritos
    "exclamou", "exclama", "exclamam", "exclamava", "exclamaram", "exclamei",
    "gritou", "grita", "grito", "gritam", "gritava", "gritavam",
    "gritaram", "gritei", "berrou", "berra", "berram", "berrava",
    "berraram", "bradou", "brada", "bradam", "bradaram", "vociferou",
    "vocifera", "vociferam", "vociferaram", "esbravejou", "esbraveja", "esbravejam",
    "esbravejaram", "esgoelou", "esgoela", "esgoelam", "esgoelaram", "rugiu",
    "ruge", "rugem", "rugiram",

    # Gaguejar
    "gaguejou", "gagueja", "gaguejam", "gaguejaram", "balbuciou", "balbucia",
    "balbuciam", "balbuciaram", "tartamudeou", "tartamudeia", "tartamudeiam", "tartamudejaram",

    # Pedir e ordenar
    "pediu", "pede", "pedem", "pedia", "pediam", "pediram",
    "pedi", "implorou", "implora", "imploram", "imploraram", "suplicou",
    "suplica", "suplicam", "suplicaram", "rogou", "roga", "rogam",
    "rogaram", "solicitou", "solicita", "solicitam", "solicitaram", "ordenou",
    "ordena", "ordenam", "ordenaram", "mandou", "manda", "mandam",
    "mandaram", "comandou", "comanda", "comandam", "comandaram", "exigiu",
    "exige", "exigem", "exigiram", "intimou", "intima", "intimam",
    "intimaram", "determinou", "determina", "determinam", "determinaram",

    # Avisar
    "avisou", "avisa", "avisam", "avisaram", "avisei", "alertou",
    "alerta", "alertam", "alertaram", "advertiu", "adverte", "advertem",
    "advertiram", "preveniu", "previne", "previnem", "preveniram", "ameaçou",
    "ameaça", "ameaçam", "ameaçaram",

    # Explicar
    "explicou", "explica", "explico", "explicam", "explicava", "explicaram",
    "expliquei", "esclareceu", "esclarece", "esclarecem", "esclareceram", "elucidou",
    "elucida", "elucidam", "elucidaram", "detalhou", "detalha", "detalham",
    "detalharam", "explanou", "explana", "explanam", "explanaram",

    # Sugerir e propor
    "sugeriu", "sugere", "sugerem", "sugeriram", "sugeri", "propôs",
    "propõe", "propõem", "propuseram", "aconselhou", "aconselha", "aconselham",
    "aconselharam", "recomendou", "recomenda", "recomendam", "recomendaram", "convidou",
    "convida", "convidam", "convidaram", "ofereceu", "oferece", "oferecem",
    "ofereceram", "aventou", "aventa", "aventam", "aventaram", "arriscou",
    "arrisca", "arriscam", "arriscaram", "arrisquei",

    # Interromper e corrigir
    "interrompeu", "interrompe", "interrompem", "interromperam", "interrompi", "cortou",
    "atalhou", "atalha", "atalham", "atalharam", "emendou", "emenda",
    "emendam", "emendaram", "emendei", "corrigiu", "corrige", "corrigem",
    "corrigiram", "corrigi", "retificou", "retifica", "retificam", "retificaram",

    # Repetir e ler
    "repetiu", "repete", "repetem", "repetia", "repetiram", "repeti",
    "recitou", "recita", "recitam", "recitaram", "declamou", "declama",
    "declamam", "declamaram", "leu", "lê", "leem", "leram",

    # Continuar e retomar
    "continuou", "continua", "continuam", "continuava", "continuaram", "continuei",
    "prosseguiu", "prossegue", "prosseguem", "prosseguiram", "prossegui", "retomou",
    "retoma", "retomam", "retomaram", "retomei", "recomeçou", "recomeça",
    "recomeçam", "recomeçaram", "começou", "começa", "começam", "começaram",
    "comecei", "insistiu", "insiste", "insistem", "insistiram", "insisti",

    # Concluir
    "concluiu", "conclui", "concluem", "concluíram", "concluí", "finalizou",
    "finaliza", "finalizam", "finalizaram", "resumiu", "resume", "resumem",
    "resumiram", "completou", "completa", "completam", "completaram", "completei",
    "acrescentou", "acrescenta", "acrescentam", "acrescentaram", "acrescentei", "acrescento",

    # Concordar e discordar
    "concordou", "concorda", "concordam", "concordaram", "concordei", "anuiu",
    "anui", "anuem", "anuíram", "aquiesceu", "aquiesce", "aquiescem",
    "aquiesceram", "discordou", "discorda", "discordam", "discordaram", "objetou",
    "objeta", "objetam", "objetaram", "contestou", "contesta", "contestam",
    "contestaram", "refutou", "refuta", "refutam", "refutaram",

    # Negar, confessar e confirmar
    "negou", "nega", "negam", "negaram", "neguei", "confessou",
    "confessa", "confessam", "confessaram", "admitiu", "admite", "admitem",
    "admitiram", "admiti", "reconheceu", "reconhece", "reconhecem", "reconheceram",
    "concedeu", "concede", "concedem", "concederam", "confirmou", "confirma",
    "confirmam", "confirmaram", "confirmei",

    # Prometer e jurar
    "prometeu", "promete", "prometem", "prometeram", "jurou", "jura",
    "juram", "juraram", "garantiu", "garante", "garantem", "garantiram",
    "assegurou", "assegura", "asseguram", "asseguraram",

    # Comentar e reagir
    "comentou", "comenta", "comentam", "comentaram", "comentei", "observou",
    "observa", "observam", "observaram", "observei", "opinou", "opina",
    "opinam", "opinaram", "ponderou", "pondera", "ponderam", "ponderaram",
    "interveio", "intervém", "intervêm", "intervieram", "reagiu", "reage",
    "reagem", "reagiram", "protestou", "protesta", "protestam", "protestaram",
    "protestei", "reclamou", "reclama", "reclamam", "reclamaram",

    # Rir e chorar
    "riu", "ri", "riem", "riram", "gargalhou", "gargalha",
    "gargalham", "gargalharam", "chorou", "chora", "choram", "choraram",
    "soluçou", "soluça", "soluçam", "soluçaram", "lamentou", "lamenta",
    "lamentam", "lamentaram", "gemeu", "geme", "gemem", "gemeram",

    # Chamar
    "chamou", "chama", "chamam", "chamaram", "convocou", "convoca",
    "convocam", "convocaram",

    # Segredar (tags «ele segredou», «ela segredou-lhe»)
    "segreda", "segredam", "segredava", "segredavam", "segredando",
    "segredar", "segredara", "segredaram", "segredarei", "segredaria",
    "segredou",

)
_DICENDI_SET = set(_DICENDI)
_VERB_ALT = "|".join(sorted((re.escape(v) for v in _DICENDI), key=len, reverse=True))

_NAME_TOKEN = r"[A-ZÁÂÃÀÉÊÍÓÔÕÚÇ][\wÀ-ÿ'’-]*"
_NAME = rf"{_NAME_TOKEN}(?:\s+{_NAME_TOKEN}){{0,2}}"

# "disse Casey", "disse o pai", "disse-lhe Kaitlyn", "perguntou-me Kaitlyn"
_RX_AFTER = re.compile(
    rf"\b(?:{_VERB_ALT})(?:-(?:lhe|lhes|me|te|nos|vos))?\s+"
    rf"(?:o\s+|a\s+|os\s+|as\s+|seu\s+|sua\s+)?({_NAME})"
)
# "Kaitlyn perguntou", "Mitch respondeu"
_RX_BEFORE = re.compile(rf"\b({_NAME})\s+(?:{_VERB_ALT})\b")
_RX_HAS_VERB = re.compile(rf"\b(?:{_VERB_ALT})\b", re.IGNORECASE)

# Tag com descrição em vez de nome: "disse a moça de cabelos escuros",
# "perguntou o rapaz do boné". O artigo+papel é obrigatório para não apanhar
# narração solta; o complemento ("de ...") é opcional.
# Referência por descrição na narração (minúsculas): "a garota", "a moça de
# cabelos escuros", "o rapaz do boné". O artigo é obrigatório para não
# apanhar adjetivos soltos; o detalhe distintivo é opcional.
_RX_EPITHET = re.compile(
    rf"\b(?:o|a|os|as)\s+"
    rf"(?:jovem|rapaz|rapariga|mo[çc]a|mo[çc]o|menina|menino|garota|garoto|"
    rf"mulher|homem)\b"
    rf"(?:\s+(?:de|do|da|dos|das|com)\s+[\wÀ-ÿ]+(?:\s+[\wÀ-ÿ]+)?)?",
    re.IGNORECASE,
)

_RX_AFTER_DESC = re.compile(
    rf"\b(?:{_VERB_ALT})(?:-(?:lhe|lhes|me|te|nos|vos))?\s+"
    rf"(?:o|a|os|as)\s+"
    rf"(jovem|rapaz|rapariga|mo[çc]a|mo[çc]o|menina|menino|garota|garoto|"
    rf"mulher|homem)\b"
    rf"(?:\s+d[eo]s?\s+([\wÀ-ÿ]+(?:\s+[\wÀ-ÿ]+)?))?",
    re.IGNORECASE,
)

# Tratamentos que podem iniciar um nome de personagem («Doutor Robinson»,
# «Senhor Almeida»). Estão em `_NAME_STOP` como palavras soltas — um «senhor»
# genérico não é personagem — mas um tag pode usá-los com apelido ou sozinhos
# quando o elenco tem um único portador desse título.
_TITLE_WORDS: Set[str] = {
    "doutor", "doutora", "dr", "dra", "senhor", "senhora", "sr", "sra",
}

# Nomes que nunca são personagens (pronomes, tratamentos, palavras de frase).
_NAME_STOP: Set[str] = {
    "ele", "ela", "eles", "elas", "eu", "tu", "voce", "voces", "nos",
    "o", "a", "os", "as", "um", "uma", "uns", "umas",
    "mas", "e", "entao", "quando", "depois", "antes", "agora", "se",
    "como", "porque", "talvez", "ainda", "so", "tambem", "nao", "sim",
    "bem", "claro", "certo", "tudo", "nada", "alguem", "ninguem",
    "deus", "senhor", "senhora", "doutor", "doutora", "dr", "dra",
    "sr", "sra", "usaid", "isbn", "ebook",
    "enquanto", "embora", "durante", "apesar", "assim",
}

# ─── Front matter / créditos ────────────────────────────────────────────────
# A descoberta de personagens recebe o livro inteiro, incluindo a ficha
# técnica. Sem este filtro, nomes como "GERALDO JORDÃO PEREIRA (1938-2008)"
# (homenagem da editora) ou "coordenação editorial: Gabriel Machado" entram
# no elenco e recebem voz.
_CREDIT_PATTERNS = (
    re.compile(
        r"^\s*(?:coordena[çc][ãa]o|produ[çc][ãa]o|preparo de originais|"
        r"revis[ãa]o|tradu[çc][ãa]o|projeto gr[áa]fico|editora[çc][ãa]o|"
        r"capa|ilustra[çc][ãa]o|gera[çc][ãa]o de ebook|pesquisa iconogr[áa]fica)"
        r"\b[^:\n]{0,50}:",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bISBN\b|\bwww\.|https?://|todos os direitos reservados|"
        r"\bcopyright\b|\bTodos os direitos\b",
        re.IGNORECASE,
    ),
    # Homenagem póstuma: "GERALDO JORDÃO PEREIRA (1938-2008) começou..."
    re.compile(r"\(\s*(?:1[89]|20)\d{2}\s*[-\u2013\u2014]\s*(?:1[89]|20)\d{2}\s*\)"),
    re.compile(r"^\s*A Editora .{0,80}\bagradece\b", re.IGNORECASE),
    re.compile(r"^\s*(?:T[íi]tulo original|Tradu[çc][ãa]o de)\s*:", re.IGNORECASE),
)


def is_non_story_paragraph(paragraph: str) -> bool:
    """True para parágrafos que são ficha técnica e não texto do romance."""
    p = (paragraph or "").strip()
    if not p:
        return True
    return any(rx.search(p) for rx in _CREDIT_PATTERNS)


def filter_discovery_text(text: str) -> str:
    """Remove parágrafos de créditos do texto enviado à Fase 1.

    Só é usado na descoberta de personagens. A segmentação/TTS continua a ver
    o livro inteiro, para não alterar o conteúdo do audiolivro.
    """
    if not text:
        return ""
    paragraphs = re.split(r"\n\s*\n", text)
    kept = [p for p in paragraphs if not is_non_story_paragraph(p)]
    return "\n\n".join(kept)


# ─── Normalização ──────────────────────────────────────────────────────────
_COMBINING = re.compile(r"[\u0300-\u036f]")


def _fold(text: str) -> str:
    """Minúsculas sem acentos — para comparar nomes e ids."""
    text = unicodedata.normalize("NFKD", text or "")
    text = _COMBINING.sub("", text)
    return text.casefold().strip()


def _norm(text: str) -> str:
    """Normaliza texto para comparação (letras/números, sem pontuação)."""
    text = _fold(text)
    text = re.sub(r"[^0-9a-z\u00c0-\u00ff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


# Artigos e possessivos que aparecem nas descrições do livro ("a garota",
# "o rapaz do boné", "o meu pai") mas nunca fazem parte do termo de procura.
# Sem os retirar, um alias "a garota" nunca casava com o tag "disse a garota",
# que produz o termo "garota", nem com a menção em minúsculas na narração.
_LEADING_ARTICLES: Set[str] = {
    "o", "a", "os", "as", "um", "uma", "uns", "umas",
    "seu", "sua", "seus", "suas", "meu", "minha", "meus", "minhas",
    "este", "esta", "estes", "estas", "esse", "essa", "esses", "essas",
    "aquele", "aquela", "aqueles", "aquelas",
    # Preposições/locações iniciais não distinguem ninguém: "de cabelos
    # escuros" e "cabelos escuros" têm de produzir a mesma chave.
    "de", "com", "em", "por",
}
# Contração → preposição: "rapaz do boné" e "rapaz de boné" são o mesmo.
_CONTRACTIONS = {
    "do": "de", "da": "de", "dos": "de", "das": "de",
    "no": "em", "na": "em", "nos": "em", "nas": "em",
    "num": "em", "numa": "em", "pelo": "por", "pela": "por",
}


def _ref_key(text: str) -> str:
    """Chave de referência de uma alcunha/descrição.

    Compara "a garota", "garota" e "Garota" como o mesmo termo, e aproxima
    "o rapaz do boné" de "rapaz de boné". É usada tanto nos aliases do
    elenco como na narração, para que a mesma pessoa seja reconhecida em
    todas as formas que o livro usa.
    """
    tokens = _norm(text).split()
    while tokens and tokens[0] in _LEADING_ARTICLES:
        tokens.pop(0)
    return " ".join(_CONTRACTIONS.get(t, t) for t in tokens)


def _slug(name: str) -> str:
    slug = re.sub(r"[^0-9a-z]+", "_", _fold(name))
    return slug.strip("_")


def _set_attribution(
    segment: Dict[str, Any], method: str, confidence: float
) -> None:
    """Regista a proveniência da atribuição sem alterar o falante."""
    segment["attribution_method"] = str(method or "desconhecido")
    segment["attribution_confidence"] = round(float(confidence or 0.0), 3)


def make_character_id(name: str) -> str:
    """ID de personagem estável: minúsculas, sem acentos e com underscores.

    O modelo devolve por vezes IDs como "jovem_boné" (com acento) enquanto o
    resto do pipeline (`_slug`, `_CharacterIndex`, aliases) normaliza para
    ASCII. Sem esta normalização o mesmo falante podia ficar com dois IDs
    ("jovem_boné" e "jovem_bone") e o segundo nunca casava com o elenco.
    """
    return _slug(name)


# Palavras que descrevem um papel/aparência, não uma alcunha. Ao retirá-las
# do nome/ID sobra a parte distintiva: "Jovem Boné" → "boné";
# "Jovem Mulher Cabelos Escuros" → "cabelos escuros".
_GENERIC_DESCRIPTORS: Set[str] = {
    "jovem", "rapaz", "rapariga", "moca", "moco", "menina", "menino",
    "homem", "mulher", "senhor", "senhora", "garota", "garoto",
    "adulto", "adulta", "idoso", "idosa", "crianca", "pessoa", "figura",
}

_ROLE_WORD_RX = re.compile(
    r"^(?:jovem|rapaz|rapariga|mo[çc]a|mo[çc]o|menina|menino|garota|garoto|"
    r"mulher|homem|senhor|senhora)\b",
    re.IGNORECASE,
)


def _nickname_terms(name: str) -> List[str]:
    """Alcunhas derivadas de um nome/ID descritivo.

    Só devolve algo quando há um descritor genérico a prefixar a parte
    distintiva — evita inventar alcunhas a partir de nomes próprios completos
    ("Tanner Hughes" não gera nada; o nome completo já é chave).
    """
    tokens = [t for t in re.split(r"[\s_]+", (name or "").strip()) if t]
    if len(tokens) < 2:
        return []
    kept = [t for t in tokens if _norm(t) not in _GENERIC_DESCRIPTORS]
    if not kept or len(kept) == len(tokens):
        return []
    terms = [" ".join(kept)]
    if len(kept) == 1:
        terms.append(kept[0])
    return list(dict.fromkeys(terms))


# Descrição do elenco que começa pelo papel/aparência: "Jovem mulher de
# cabelos escuros", "Rapaz do boné", "Homem com barba". É esta a forma que
# o Ollama usa para as personagens que ainda não têm nome, e é também a que
# a narração usa para as referir.
_DESCRIPTION_ROLE_RX = re.compile(
    r"^\s*(?:o|a|um|uma)?\s*"
    r"(?:jovem|rapaz|rapariga|mo[çc]a|mo[çc]o|menina|menino|garota|garoto|"
    r"mulher|homem|crian[cç]a|adulto|adulta|idoso|idosa)\b",
    re.IGNORECASE,
)
_DESCRIPTION_DETAIL_RX = re.compile(
    r"\b(?:de|do|da|dos|das|com)\s+([\wÀ-ÿ]+(?:\s+[\wÀ-ÿ]+)?)",
    re.IGNORECASE,
)
# Palavras que não individualizam ninguém dentro de uma descrição de voz.
_DESCRIPTION_NOISE: Set[str] = {
    "voz", "fala", "tom", "idade", "anos", "pessoa", "tipo", "modo",
    "masculina", "masculino", "feminina", "feminino", "neutra", "neutro",
}


def _description_terms(description: str) -> List[str]:
    """Alcunhas derivadas da descrição do elenco.

    Só quando a descrição começa pelo papel ("Jovem mulher de cabelos
    escuros"): aí o detalhe ("cabelos escuros") identifica a personagem na
    narração — "a moça de cabelos escuros" — mesmo que o nome seja próprio
    ("Casey"). Descrições de voz ("Voz feminina, 16-20 anos") não geram
    alcunhas, para não haver aliases como "voz".
    """
    text = _clean_name(description or "")
    if not text or not _DESCRIPTION_ROLE_RX.match(text):
        return []
    terms: List[str] = []
    for match in _DESCRIPTION_DETAIL_RX.finditer(text):
        detail = _clean_name(match.group(1))
        key = _ref_key(detail)
        if not key or len(key) < 3:
            continue
        if any(token in _DESCRIPTION_NOISE for token in key.split()):
            continue
        terms.append(detail)
    # "Jovem mulher cabelos escuros" (sem conector) também rende o detalhe.
    terms.extend(_nickname_terms(text))
    return list(dict.fromkeys(terms))


def _clean_name(name: str) -> str:
    return name.strip(" .,;:!?\u2013\u2014-\"'\u201c\u201d")


def _is_feminine_name(name: str, characters: Dict[str, Any]) -> bool:
    """True se `name` for o nome/ID de uma personagem feminina do elenco."""
    key = _ref_key(name)
    if not key or not isinstance(characters, dict):
        return False
    first = key.split()[0]
    for cid, data in characters.items():
        if cid == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        for candidate in (_ref_key(cid), _ref_key(str(data.get("name") or ""))):
            if candidate and (candidate == key or candidate.split()[0] == first):
                if _character_gender(cid, data) == "f":
                    return True
    return False


def _is_other_character_name(term: str, cid: str,
                             characters: Dict[str, Any]) -> bool:
    """True se `term` for o ID ou o nome de outra personagem do elenco."""
    key = _ref_key(term)
    if not key or not isinstance(characters, dict):
        return False
    for other, data in characters.items():
        if other == cid or other == "narrator":
            continue
        if not isinstance(data, dict):
            data = {"name": str(data)}
        for name in (other, str(data.get("name") or "")):
            if _ref_key(name) == key:
                return True
    return False


def tag_name(chunk: str,
             characters: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Devolve o nome do falante numa tag de diálogo, se houver.

    Ex.: "exclamou Mitch." → "Mitch"; "disse o pai." → None (termo genérico,
    resolvido depois pelos aliases); "Kaitlyn perguntou." → "Kaitlyn";
    "disse a moça de cabelos escuros" → "moça de cabelos escuros" (descritor,
    resolvido pelo elenco em `_CharacterIndex`, nunca criado como personagem).

    Em «disse a Marta», o artigo «a» pode ser sujeito (em PT-PT «a Marta
    disse») e não o destinatário («disse à Marta»). Só o elenco decide: com
    `characters`, o nome de uma personagem feminina conta como falante; um
    nome masculino («disse a Vince») continua a ser destinatário (None).
    """
    if not chunk or not _RX_HAS_VERB.search(chunk):
        return None
    descriptor = _RX_AFTER_DESC.search(chunk)
    if descriptor:
        role = descriptor.group(1).lower()
        detail = (descriptor.group(2) or "").strip().lower()
        return f"{role} de {detail}" if detail else role
    # Em «Dave disse a Vince» há duas leituras: sujeito antes do verbo e
    # objecto depois. O parser antigo preferia sempre `_RX_AFTER` e devolvia
    # «Vince» — a fala do Dave ia para o Vince. Fica a ocorrência mais à
    # esquerda, que é o sujeito.
    after = _RX_AFTER.search(chunk)
    before = _RX_BEFORE.search(chunk)
    if after and before:
        match = before if before.start() <= after.start() else after
    else:
        match = after or before
    if not match:
        return None
    # «Jasper começou a fazer ligações» não é uma tag: o nome é sujeito da
    # narração. A ordem verbo+nome («disse Casey») é a construção clássica e
    # fica sempre; a ordem nome+verbo exige uma frase curta de tag.
    if match is before:
        # A tag nome+verbo abre a frase («Casey respondeu.») ou fecha-a.
        # Um nome a meio de uma narração longa («... e Tanner riu.») não é tag.
        if len(chunk[:match.start(1)].split()) > 6:
            return None
        resto = chunk[match.end():]
        if len(resto.strip()) > 45:
            return None
        # «Jasper disse o próprio nome», «Casey riu pelo nariz»: o verbo rege
        # um complemento, não introduz fala.
        if re.match(
            r"\s+(?:o|a|os|as|um|uma|por|pelo|pela|para|que|de|do|da|"
            r"dos|das|em|no|na|ao)\s+\w",
            resto,
        ):
            return None
    # «disse a John» é «disse a alguém»: o nome é o destinatário, não o
    # falante. Só a construção com artigo masculino («disse o John») fica.
    if match is after:
        antes_do_nome = chunk[max(0, match.start(1) - 2):match.start(1)]
        if antes_do_nome.strip() == "a":
            # «disse a Marta»: em PT-PT o «a» é sujeito se a Marta for uma
            # personagem feminina do elenco; sem elenco, mantém a leitura
            # antiga (destinatário) para não quebrar «disse a Vince».
            if not (characters and _is_feminine_name(match.group(1), characters)):
                return None
    name = _clean_name(match.group(1))
    if not name:
        return None
    # «O Doutor diz»: `_NAME` apanha o artigo («O Doutor»). A chave tem de
    # ser a mesma que o índice usa — sem artigo — senão a validação via
    # «o» em `_NAME_STOP` e deitava fora uma tag legítima.
    key = _ref_key(name) or _norm(name)
    first = key.split()[0] if key else ""
    # Tratamentos («Doutor», «Senhor») só passam como nome quando identificam
    # alguém: sozinhos, a resolução no elenco decide (único portador) ou
    # devolve None. Um «senhor» solto continua a não ser personagem.
    if not key or (key in _NAME_STOP and key not in _TITLE_WORDS):
        return None
    if first in _NAME_STOP and first not in _TITLE_WORDS:
        return None
    if key.split()[0] in _DICENDI_SET:
        return None
    if name.isupper() and len(name) > 3:
        return None
    return name


# ─── Concordância gramatical das tags ───────────────────────────────────────
# "disse ela" / "respondeu ele" não têm nome, mas têm GÉNERO — informação
# gramatical que o português carrega e que permite escolher o falante quando
# só há uma personagem desse género em cena. Antes esta pista era descartada
# (`_NAME_STOP` descarta ele/ela), pelo que uma fala da única mulher da cena
# ficava com a voz do protagonista.
_PRONOUN_GENDER = {"ele": "m", "ela": "f"}

_RX_PRONOUN_AFTER = re.compile(
    rf"\b(?:{_VERB_ALT})(?:-(?:lhe|lhes|me|te|nos|vos))?\s+(ele|ela)\b",
    re.IGNORECASE,
)
_RX_PRONOUN_BEFORE = re.compile(
    rf"\b(ele|ela)\s+(?:{_VERB_ALT})\b", re.IGNORECASE
)


def tag_gender(chunk: str) -> Optional[str]:
    """Género gramatical indicado por uma tag com pronome ("disse ela").

    Só aceita tags curtas e com o pronome+verbo perto do início: evita frases
    narrativas longas como "Quando se recuperou, ela pediu que...", onde o
    "ela" é sujeito da narração, não uma tag de diálogo. Uma frase terminada
    em dois pontos é um lead-in de fala («... ela segredou-lhe:»), por isso
    aceita o pronome mais longe sem abrir a porta à narração.
    """
    if not chunk or not _RX_HAS_VERB.search(chunk):
        return None
    lead_in = chunk.rstrip().endswith(":")
    if len(chunk) > 70 and not lead_in:
        return None
    match = _RX_PRONOUN_AFTER.search(chunk) or _RX_PRONOUN_BEFORE.search(chunk)
    if not match:
        return None
    if match.start() > 20 and not lead_in:
        return None
    return _PRONOUN_GENDER.get(match.group(1).lower())


_FEMININE_TERMS = re.compile(
    r"\b(mulher|mãe|mae|menina|moça|moca|rapariga|senhora|irmã|irma|tia|"
    r"avó|filha|esposa|namorada|garota|feminina)\b",
    re.IGNORECASE,
)
_MASCULINE_TERMS = re.compile(
    r"\b(homem|pai|menino|moço|moco|rapaz|senhor|irmão|irmao|tio|avô|"
    r"filho|marido|namorado|garoto|masculina|masculino)\b",
    re.IGNORECASE,
)


# Papéis usados pela narração para referir alguém sem nome. O par é
# (género, faixa etária); None significa "não restringe". Um papel só resolve
# quando UM único membro do elenco o satisfaz — nunca por eliminação em cena.
_ROLE_CLASSES: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "garota": ("f", "jovem"),
    "rapariga": ("f", "jovem"),
    "moca": ("f", "jovem"),
    "menina": ("f", "jovem"),
    "garoto": ("m", "jovem"),
    "rapaz": ("m", "jovem"),
    "moco": ("m", "jovem"),
    "menino": ("m", "jovem"),
    "mulher": ("f", None),
    "homem": ("m", None),
    "jovem": (None, "jovem"),
}
_YOUNG_RX = re.compile(
    r"\b(?:jovem|adolescente|rapaz|rapariga|mo[çc]a|mo[çc]o|menina|menino|"
    r"garota|garoto|crian[cç]a)\b|\b1[0-9]\s*[-\u2013\u2014a]\s*2[0-5]\s*anos\b",
    re.IGNORECASE,
)


def _character_gender(cid: str, cdata: Any) -> Optional[str]:
    """Género inferido da descrição/nome/ID, quando explícito.

    A descrição da Fase 1 diz quase sempre "Voz feminina/masculina"; nos
    restantes casos recorre-se a substantivos de género inequívoco no nome ou
    no ID. Sem pista, devolve None (nunca adivinha por terminação).
    """
    data = cdata if isinstance(cdata, dict) else {"name": str(cdata)}
    # O JSON da Fase 1 guarda o género explícito; usa-o antes de o inferir
    # da descrição (nem todas as descrições dizem «voz masculina/feminina»).
    explicit = str(data.get("gender", "")).strip().lower()
    if explicit in {"masculina", "masculino", "m", "male", "homem"}:
        return "m"
    if explicit in {"feminina", "feminino", "f", "female", "mulher"}:
        return "f"
    desc = str(data.get("description", ""))
    if _FEMININE_TERMS.search(desc):
        return "f"
    if _MASCULINE_TERMS.search(desc):
        return "m"
    label = f"{cid} {data.get('name', '')}".replace("_", " ")
    if _FEMININE_TERMS.search(label):
        return "f"
    if _MASCULINE_TERMS.search(label):
        return "m"
    return None


class _CharacterIndex:
    """Mapeia nomes/aliases do livro para ids do elenco."""

    def __init__(self, characters: Dict[str, Any],
                 aliases: Optional[Dict[str, Sequence[str]]] = None):
        self.characters = characters
        self.keys: Dict[str, str] = {}
        self.ambiguous: Set[str] = set()
        self.roles: Dict[str, str] = {}
        for cid, data in characters.items():
            if cid == "narrator":
                continue
            if not isinstance(data, dict):
                data = {"name": str(data)}
            for term in (cid, cid.replace("_", " "), data.get("name", "")):
                self._add(term, cid)
            # Alcunhas/descrições: permite resolver "disse Boné" e
            # "disse a moça de cabelos escuros" para o ID já descoberto, em
            # vez de criar personagens duplicadas.
            for term in _nickname_terms(data.get("name") or ""):
                self._add(term, cid)
            for term in _nickname_terms(cid):
                self._add(term, cid)
            for term in _description_terms(data.get("description") or ""):
                # Um detalhe da descrição («mãe de Ana») não pode roubar o
                # nome próprio de outra personagem: IDs e nomes têm prioridade.
                if _is_other_character_name(term, cid, characters):
                    continue
                self._add(term, cid)
            for term in (aliases or {}).get(cid, []) or []:
                if isinstance(term, str):
                    self._add(term, cid)
        self._build_roles()

    def _build_roles(self) -> None:
        """Mapeia papéis ("garota", "rapariga") que identificam UMA pessoa.

        A narração raramente repete o nome; "a garota" pode ser a única
        mulher jovem do elenco. Só resolve quando um único membro do elenco
        satisfaz género e idade — com duas candidatas, fica ambíguo e não se
        adivinha.
        """
        matches: Dict[str, List[str]] = {}
        for cid, data in self.characters.items():
            if cid == "narrator":
                continue
            if not isinstance(data, dict):
                data = {"name": str(data)}
            label = f"{cid} {data.get('name', '')} {data.get('description', '')}"
            gender = _character_gender(cid, data)
            young = bool(_YOUNG_RX.search(label.replace("_", " ")))
            for role, (need_gender, need_age) in _ROLE_CLASSES.items():
                if need_gender and gender != need_gender:
                    continue
                if need_age and not young:
                    continue
                matches.setdefault(role, []).append(cid)
        self.roles = {
            role: ids[0] for role, ids in matches.items()
            if len(ids) == 1 and role not in self.ambiguous
        }

    def _add(self, term: str, cid: str) -> None:
        key = _ref_key(term)
        if not key or key in _NAME_STOP:
            return
        previous = self.keys.get(key)
        if previous and previous != cid:
            self.ambiguous.add(key)
        else:
            self.keys[key] = cid

    def resolve(self, name: str) -> Optional[str]:
        key = _ref_key(name)
        if not key:
            return None
        exact = self.keys.get(key)
        if exact and key not in self.ambiguous:
            return exact
        # "Kaitlyn" deve resolver "Kaitlyn Cooper"; "Cooper" sozinho não,
        # para não haver ambiguidade entre irmãos com o mesmo apelido.
        first = key.split()[0]
        hits = {
            cid for candidate, cid in self.keys.items()
            if candidate.split()[0] == first and candidate not in self.ambiguous
        }
        if len(hits) == 1:
            return hits.pop()
        # "moça de cabelos escuros" contém a alcunha "cabelos escuros".
        # Só resolve se exatamente uma personagem casar — nunca por palpite.
        contained = {
            cid for candidate, cid in self.keys.items()
            if candidate not in self.ambiguous
            and (candidate in key if " " in candidate
                 else re.search(rf"\b{re.escape(candidate)}\b", key))
        }
        if len(contained) == 1:
            return contained.pop()
        # Último recurso: papel que identifica uma única pessoa do elenco
        # ("a rapariga", "o menino"). Nunca com mais de um candidato.
        if key not in self.ambiguous:
            role = self.roles.get(key)
            if role:
                return role
        # «o Doutor», «o Senhor» sem apelido: só resolve quando um único
        # membro do elenco tem esse título no nome (no livro, o Doutor
        # Robinson). Com dois doutores, devolve None — nunca adivinha.
        title = key.split()[0]
        if title in _TITLE_WORDS:
            hits = {
                cid for candidate, cid in self.keys.items()
                if candidate == title or candidate.startswith(title + " ")
            }
            if len(hits) == 1:
                return hits.pop()
        return None

    def resolve_or_create(self, name: str) -> Tuple[Optional[str], bool]:
        cid = self.resolve(name)
        if cid:
            return cid, False
        display = _clean_name(name)
        key = _norm(display)
        if not key or key.split()[0] in _NAME_STOP:
            return None, False
        # "a moça de cabelos escuros" não é um nome próprio: se não casou
        # com ninguém, não se cria uma personagem a partir da descrição.
        if _ROLE_WORD_RX.match(display):
            return None, False
        # Um tratamento sozinho («Doutor», «Senhor») nunca cria personagem: ou
        # já resolveu para alguém do elenco, ou não é um nome.
        if key in _TITLE_WORDS:
            return None, False
        if display.isupper() and len(display) > 3:
            return None, False
        cid = _slug(display)
        if not cid or cid in self.characters:
            return None, False
        self.characters[cid] = {
            "name": display,
            "type": "personagem",
            "description": "Voz a definir — personagem detetada pelas tags de diálogo.",
        }
        self._add(cid, cid)
        self._add(display, cid)
        return cid, True


@dataclass
class AttributionStats:
    paragraphs: int = 0
    speech_total: int = 0
    still_narrator: int = 0
    tagged: int = 0
    gendered: int = 0
    ordered: int = 0
    alternated: int = 0
    created: List[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.tagged or self.gendered or self.ordered or self.alternated)


def _remember(recent: List[str], cid: str) -> None:
    """Guarda os dois últimos falantes distintos (o último em `recent[-1]`)."""
    recent[:] = [c for c in recent if c != cid]
    recent.append(cid)
    del recent[:-2]


def _other_speaker(recent: Sequence[str]) -> Optional[str]:
    """O interlocutor provável: o outro dos dois últimos falantes."""
    if len(recent) >= 2 and recent[0] != recent[1]:
        return recent[0]
    return None


_HEADING_RX = re.compile(
    r"^\s*(?:cap[íi]tulo|parte|livro|pr[óo]logo|ep[íi]logo)\b",
    re.IGNORECASE,
)


def _is_scene_heading(paragraph: str) -> bool:
    """Título de capítulo/parte — marca uma cena nova."""
    text = paragraph.strip()
    if not text or len(text) > 60:
        return False
    if _HEADING_RX.match(text):
        return True
    if text.isupper() and len(text) <= 40 and any(c.isalpha() for c in text):
        return True
    return bool(re.fullmatch(r"\d{1,3}", text))


# Marcas explícitas de elipse temporal no início de um parágrafo. Sem estas,
# uma cena nova sem título herdava os falantes da anterior e a alternância
# podia emprestar a voz a quem já não estava em cena. O reset é conservador:
# só limpa o contexto (nunca atribui ninguém), por isso um falso positivo
# custa, no máximo, uma alternância a menos.
_SCENE_SHIFT_RX = re.compile(
    r"^(?:no\s+dia\s+seguinte|na\s+manh[ãa]\s+seguinte|"
    r"naquela\s+(?:noite|manh[ãa]|tarde)|naquele\s+(?:dia|momento|instante)|"
    r"mais\s+tarde|horas\s+(?:mais\s+)?(?:tarde|depois)|pouco\s+depois|"
    r"algum\s+tempo\s+(?:depois|mais\s+tarde)|dias\s+depois|semanas\s+depois|"
    r"meses\s+depois|anos\s+depois|entretanto|enquanto\s+isso|"
    r"ao\s+amanhecer|ao\s+anoitecer|de\s+volta\s+a|"
    r"quando\s+(?:chegou|chegaram|voltou|voltaram|acordou|acordaram))\b",
    re.IGNORECASE,
)


def _is_scene_shift(paragraph: str) -> bool:
    """Elipse temporal explícita ("No dia seguinte...") — cena nova."""
    text = paragraph.strip()
    if not text or len(text) > 140:
        return False
    return bool(_SCENE_SHIFT_RX.match(text))



def _chunks(paragraph: str) -> List[str]:
    """Divide um parágrafo pelos travessões, preservando os índices.

    A convenção do romance (PT-PT/PT-BR) é: 1.º pedaço antes do 1.º travessão
    é narração; a partir daí alternam fala (índices ímpares) e tag/narração
    (índices pares). Manter os pedaços vazios é essencial para a paridade.
    """
    return re.split(r"\s*[\u2013\u2014]\s*", paragraph)


def attribute_dialogue(
    segments: List[Dict[str, Any]],
    text: str,
    characters: Dict[str, Any],
    aliases: Optional[Dict[str, Sequence[str]]] = None,
    alternate: bool = True,
) -> AttributionStats:
    """Reatribui falas por tags e alternância. Modifica `segments` e
    `characters` no lugar e devolve estatísticas."""
    stats = AttributionStats()
    if not segments or not text:
        return stats

    index = _CharacterIndex(characters, aliases)
    seg_norms = [_norm(str(seg.get("text", ""))) for seg in segments]

    # Indexar os segmentos pelo texto normalizado. A revisão automática
    # reescreve pontuação e pode cortar/fundir segmentos; alinhar por posição
    # no texto perde-se ao primeiro desvio e um "Sim" repetido faz o cursor
    # saltar capítulos. Aqui cada pedaço de diálogo é procurado diretamente
    # no índice (norm → índices de segmento), consumindo as ocorrências por
    # ordem — o que também resolve falas repetidas sem ambiguidade.
    seg_lookup: Dict[str, List[int]] = {}
    for si, ns in enumerate(seg_norms):
        # Inclui respostas curtas ("Não", "Sim", "Vai"): antes ficavam de
        # fora do índice e nunca recebiam o falante da tag adjacente
        # ("— Não — respondeu ela." ficava sempre com o protagonista).
        if len(ns) >= 2:
            seg_lookup.setdefault(ns, []).append(si)

    used_segments: Set[int] = set()
    last_used = [-1]

    # Fotografia das atribuições do modelo: as decisões desta função não
    # podem mudar a avaliação de "cena colapsada" a meio da cena.
    initial_cids = [str(seg.get("character_id") or "") for seg in segments]
    used_ids = set(initial_cids)

    # Personagens com segmentos e género explícito: base para resolver tags
    # pronominais ("disse ela") quando há um único candidato desse género.
    gender_of = {cid: _character_gender(cid, cdata)
                 for cid, cdata in characters.items()}
    by_gender: Dict[str, List[str]] = {"f": [], "m": []}
    for cid, gender in gender_of.items():
        if cid != "narrator" and gender and cid in used_ids:
            by_gender[gender].append(cid)

    # Falante que o modelo mais repete (tipicamente o protagonista). A ordem
    # do diálogo só corrige ESTE falante: uma atribuição do modelo a outra
    # personagem é sinal mais forte do que a alternação e não é sobreposta.
    _counts = Counter(
        str(seg.get("character_id")) for seg in segments
        if seg.get("character_id") and seg.get("character_id") != "narrator"
    )
    dominant = _counts.most_common(1)[0][0] if _counts else None

    def _take(norm: str) -> List[int]:
        candidates = seg_lookup.get(norm) or []
        pick = next(
            (si for si in candidates
             if si not in used_segments and si > last_used[0]),
            None,
        )
        if pick is None:
            pick = next((si for si in candidates if si not in used_segments), None)
        if pick is None:
            return []
        used_segments.add(pick)
        last_used[0] = pick
        return [pick]

    paragraphs = [p for p in re.split(r"\n\s*\n", text) if _norm(p)]

    # Só falantes com pelo menos duas tags entram na alternância. Um nome
    # mencionado uma única vez (ex.: "Linda") pode ser um figurante de uma
    # frase; deixá-lo entrar na alternância fazia-o absorver dezenas de
    # falas de outros personagens. A fala da própria tag continua a ser
    # atribuída — só não serve de âncora para as seguintes.
    tag_counts: Dict[str, int] = {}
    for paragraph in paragraphs:
        chunks = _chunks(paragraph)
        for ci in range(0, len(chunks), 2):
            name = tag_name(chunks[ci], characters)
            if name:
                key = _norm(name).split()[0]
                tag_counts[key] = tag_counts.get(key, 0) + 1
    established = {key for key, count in tag_counts.items() if count >= 2}

    # Quebras de cena/capítulo marcadas pelo modelo na Fase 2. São segmentos
    # vazios com `is_scene_break`/`is_chapter_break`; servem de gatilho de
    # contexto mesmo quando o texto não tem título nem elipse temporal.
    break_indices = {
        i for i, seg in enumerate(segments)
        if isinstance(seg, dict)
        and (seg.get("is_scene_break") or seg.get("is_chapter_break"))
    }

    recent: List[str] = []
    # Falantes confirmados na cena atual (tag, concordância ou primeira
    # atribuição do modelo). É a base da ordem do diálogo: quando só há dois,
    # a fala seguinte sem tag pertence ao outro, mesmo que o modelo a tenha
    # dado ao protagonista.
    scene_speakers: List[str] = []
    # Só vale a pena sobrepor o modelo quando, NA CENA, ele atribuiu todas as
    # falas à mesma personagem. Numa cena em que o modelo já distingue vozes,
    # a atribuição dele é mais fiável do que a alternação.
    scene_collapsed = True
    # Personagens mencionadas na cena (narração, tags ou concordância). Com
    # três ou mais, a alternância de duas vozes deixa de ser válida: um grupo
    # de amigos pode ter falas sem tag de qualquer um deles.
    scene_participants: Set[str] = set()
    scene_mentions: Counter = Counter()
    last_tag_pi: Dict[str, int] = {}
    last_speech_pi = -1
    for pi, paragraph in enumerate(paragraphs):
        # A alternância só vale dentro da mesma cena. Sem este corte, os dois
        # últimos falantes de uma cena familiar continuavam a receber falas
        # numa cena seguinte do Jasper (foi assim que Mitch, um menino de 9
        # anos, apareceu a citar Mateus 19).
        if (_is_scene_heading(paragraph) or _is_scene_shift(paragraph)
                or (last_speech_pi >= 0 and pi - last_speech_pi > 12)):
            recent.clear()
            scene_speakers.clear()
            scene_participants.clear()
            scene_mentions.clear()
            scene_collapsed = True
            last_speech_pi = pi
        stats.paragraphs += 1

        # Quem está presente nesta cena? Nomes próprios do elenco/aliases
        # mencionados no parágrafo. "Tanner, Glen e Casey estavam na sala"
        # torna a cena coletiva mesmo que só dois cheguem a falar com tag.
        for token in re.finditer(_NAME_TOKEN, paragraph):
            mentioned = index.resolve(token.group(0))
            # Só conta quem tem falas no livro e é mencionado mais de uma vez
            # na cena: uma referência passageira ("...antes com Boné") ou uma
            # personagem que nunca fala (Molly) não torna a cena coletiva.
            if mentioned and mentioned != "narrator" and mentioned in used_ids:
                scene_mentions[mentioned] += 1
                if scene_mentions[mentioned] >= 2:
                    scene_participants.add(mentioned)
        # A narração raramente repete o nome: fala de "a garota", "a moça de
        # cabelos escuros", "o rapaz do boné". Sem contar estas descrições,
        # uma cena com três pessoas parecia ter duas — e a ordem do diálogo
        # emprestava a voz de uma à outra. Só resolve o que o elenco/aliases
        # já conhece (e de forma não ambígua); o resto não é adivinhado.
        for match in _RX_EPITHET.finditer(paragraph):
            mentioned = index.resolve(match.group(0))
            if mentioned and mentioned != "narrator" and mentioned in used_ids:
                scene_mentions[mentioned] += 1
                if scene_mentions[mentioned] >= 2:
                    scene_participants.add(mentioned)

        chunks = _chunks(paragraph)
        chunk_norms = [_norm(c) for c in chunks]

        # Mapear cada pedaço ao segmento que o reproduz. A revisão pode ter
        # partido uma fala em vários segmentos; nesse caso o pedaço não casa
        # e fica de fora (conservador: nunca se atribui meia fala à pessoa
        # errada).
        prev_last = last_used[0]
        segment_chunks: Dict[int, List[int]] = {}
        for ci, cn in enumerate(chunk_norms):
            if not cn:
                continue
            got = _take(cn)
            if got:
                segment_chunks[ci] = got

        mapped = [si for segs in segment_chunks.values() for si in segs]
        model_break = bool(mapped) and any(
            prev_last < b < min(mapped) for b in break_indices
        )
        if model_break:
            recent.clear()
            scene_speakers.clear()
            scene_collapsed = True
            last_speech_pi = pi

        speech_segments = {
            ci: segs for ci, segs in segment_chunks.items()
            if ci % 2 == 1 and segs
        }
        if not speech_segments:
            continue
        last_speech_pi = pi

        # Se o modelo já deu esta fala a outra personagem (que não o falante
        # dominante), a cena não está colapsada e a ordem não sobrepõe nada.
        if scene_collapsed:
            for owned in speech_segments.values():
                if any(initial_cids[si] not in ("narrator", dominant)
                       for si in owned):
                    scene_collapsed = False
                    break

        # Nome da tag que fecha/cerca cada fala. A fala ANTES da tag é do
        # falante nomeado (prioridade máxima). A fala DEPOIS da tag, dentro do
        # mesmo parágrafo, é quase sempre a continuação do mesmo falante —
        # neste livro 104 parágrafos têm duas falas e uma só tag, e em todos
        # os casos a segunda é continuação (ex.: "– Espere – disse Glen. – Ela
        # só foi partilhar isso agora?"). Fica como fallback: se a fala
        # seguinte tiver tag própria, essa tag ganha.
        strong_name: Dict[int, str] = {}
        weak_name: Dict[int, str] = {}
        for ci in range(0, len(chunks), 2):
            name = tag_name(chunks[ci], characters)
            if not name:
                continue
            if ci - 1 in speech_segments:
                strong_name.setdefault(ci - 1, name)
            if ci + 1 in speech_segments:
                weak_name.setdefault(ci + 1, name)
        speech_name = {**weak_name, **strong_name}

        # Género indicado por tags pronominais ("disse ela"), na mesma lógica
        # de vizinhança usada para os nomes.
        speech_gender: Dict[int, str] = {}
        for ci in range(0, len(chunks), 2):
            gender = tag_gender(chunks[ci])
            if not gender:
                continue
            if ci - 1 in speech_segments:
                speech_gender.setdefault(ci - 1, gender)
            if ci + 1 in speech_segments:
                speech_gender.setdefault(ci + 1, gender)

        # Parágrafo de fala única, sem tag nem pronome: a ordem do diálogo
        # decide. Só se aplica com dois falantes confirmados na cena e com um
        # falante anterior conhecido — nunca a monólogos (um só falante) nem
        # a cenas com três ou mais vozes (aí não há como saber a ordem).
        order_mode = (
            alternate
            and scene_collapsed
            and len(scene_participants) <= 2
            and len(speech_segments) == 1
            and not speech_name
            and not speech_gender
        )

        for ci in range(1, len(chunks), 2):
            owned_segs = speech_segments.get(ci)
            if not owned_segs:
                continue
            stats.speech_total += 1
            assigned = False

            name = speech_name.get(ci)
            if name:
                cid, created = index.resolve_or_create(name)
                if cid:
                    for si in owned_segs:
                        segments[si]["character_id"] = cid
                        _set_attribution(segments[si], "tag_nome", 0.95)
                    if created:
                        stats.created.append(cid)
                    stats.tagged += 1
                    last_tag_pi[cid] = pi
                    scene_participants.add(cid)
                    if _norm(name).split()[0] in established:
                        _remember(recent, cid)
                        if cid not in scene_speakers:
                            scene_speakers.append(cid)
                    assigned = True

            # Fala sem nome, mas com tag pronominal: o género é evidência
            # gramatical. Só corrige quando o falante atual não é compatível
            # e existe um único candidato desse género com falas no livro.
            if not assigned:
                gender = speech_gender.get(ci)
                pool = by_gender.get(gender, []) if gender else []
                current = {segments[si].get("character_id") for si in owned_segs}
                if (len(pool) == 1 and pool[0] not in current
                        and all(cid == "narrator" or gender_of.get(cid) != gender
                                for cid in current)):
                    for si in owned_segs:
                        segments[si]["character_id"] = pool[0]
                        _set_attribution(segments[si], "tag_genero", 0.8)
                    stats.gendered += 1
                    _remember(recent, pool[0])
                    scene_participants.add(pool[0])
                    if pool[0] not in scene_speakers:
                        scene_speakers.append(pool[0])
                    assigned = True

            # Fala única, sem tag nem pronome: a ordem do diálogo manda.
            # Com dois falantes confirmados na cena, a fala seguinte é do
            # outro — mesmo que o modelo a tenha dado outra vez ao
            # protagonista (foi assim que 30+ falas da rapariga ficaram com a
            # voz do Tanner). A primeira atribuição do modelo serve só para
            # apresentar o segundo falante; a partir daí alterna-se.
            if not assigned and order_mode:
                current = {segments[si].get("character_id") for si in owned_segs}
                current.discard(None)
                cur = next(iter(current)) if len(current) == 1 else None
                if cur and cur != "narrator" and cur == dominant:
                    if cur not in scene_speakers and len(scene_speakers) < 2:
                        scene_speakers.append(cur)
                        _remember(recent, cur)
                        assigned = True
                    elif len(scene_speakers) == 2:
                        prev = recent[-1] if recent else None
                        if prev in scene_speakers:
                            target = (scene_speakers[0]
                                      if scene_speakers[1] == prev
                                      else scene_speakers[1])
                            if target != cur:
                                for si in owned_segs:
                                    segments[si]["character_id"] = target
                                    _set_attribution(
                                        segments[si], "alternancia", 0.7
                                    )
                                stats.ordered += 1
                            _remember(recent, target)
                            assigned = True

            # Fala sem tag (ou com tag ilegível): só se o modelo a deixou no
            # narrador — uma atribuição existente não é sobreposta.
            if alternate and not assigned and all(
                segments[si].get("character_id") == "narrator"
                for si in owned_segs
            ):
                other = _other_speaker(recent)
                # Não emprestar a voz a quem não fala (nem é nomeado numa tag)
                # há muito tempo: numa cena do Jasper, o "outro" guardado
                # podia ser o Mitch do capítulo anterior.
                if other and pi - last_tag_pi.get(other, -10**9) <= 40:
                    for si in owned_segs:
                        segments[si]["character_id"] = other
                        _set_attribution(segments[si], "alternancia", 0.6)
                    stats.alternated += 1
                    _remember(recent, other)
                    assigned = True

            if not assigned and all(
                segments[si].get("character_id") == "narrator"
                for si in owned_segs
            ):
                stats.still_narrator += 1

    # ── Parser gramatical (nova camada determinística) ────────────────────
    # A lógica acima trabalha com os pedaços que o modelo deixou; esta
    # camada relê o parágrafo original e corrige o que o modelo cortou ou
    # tipificou mal. Corre no fim e só toca em unidades que consegue provar;
    # a Fase 3 continua a decidir apenas o que ficar em aberto.
    try:
        from core.direct_speech import reconcile_segments

        grammar = reconcile_segments(segments, text, characters, aliases)
        if grammar.assigned or grammar.protected or grammar.retyped_speech:
            logger.debug(
                "Parser gramatical: %s fala(s) atribuída(s), %s tag(s)/"
                "narração protegida(s), %s tipo(s) corrigido(s).",
                grammar.assigned, grammar.protected, grammar.retyped_speech,
            )
    except Exception as exc:  # noqa: BLE001 — o parser é uma melhoria, não
        # deve impedir o pipeline de continuar se uma heurística falhar.
        logger.debug("Parser gramatical indisponível: %s", exc)

    return stats
