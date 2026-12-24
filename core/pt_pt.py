# core/pt_pt.py
# ─── Conversão determinística PT-BR → PT-PT ───────────────────────────────────
#
# Porquê: o motor de voz não distingue variantes. O Qwen3-TTS tem UM único
# `language="portuguese"` (o token 2071 da config, sem pt-BR nem pt-PT), o
# Kokoro só tem vozes do Brasil e o XTTS decide o sotaque pela âncora clonada.
# Se o texto diz "está falando", nenhum deles soa a Portugal — o modelo lê o que
# lá está.
#
# Este módulo faz a parte determinística e verificável: a perífrase gerundiva,
# o tratamento depois de preposição e o léxico inequívoco. Aplica-se no momento
# da síntese (`TTSEngine._clean_text` e nos motores que não passam por lá), pelo
# que a análise continua a mostrar o texto do livro.
#
# O que NÃO é convertido de propósito (exige reescrita com acordo verbal, e uma
# regra de substituição direta só produziria erros):
#   • "você" como sujeito → "tu": obrigaria a conjugar o verbo, e o advérbio
#     entre pronome e verbo ("você ainda não sabe") não se distingue de um nome
#     por regra cega. "Você" com o verbo na 3.ª pessoa é português de Portugal.
#   • "você" como objeto direto ("não tenho visto você") → "não te tenho visto":
#     a colocação do pronome depende do tempo verbal composto;
#   • "a gente" → "nós" (mudaria o verbo);
#   • léxico ambíguo: "bala" (doce no Brasil, projétil em Portugal), "grama"
#     (relva ou unidade de peso), "legal" (fixe ou jurídico);
#   • léxico que muda de género e obrigaria a reescrever o artigo:
#     "a geladeira" → "o frigorífico", "o banheiro" → "a casa de banho",
#     "a sacola" → "o saco", "o time" → "a equipa". Ficaram de fora — trocar
#     só o substantivo produzia "a frigorífico".
#
# PT_PT_TEXT_VERSION entra no fingerprint do cache: mudar uma regra aqui
# invalida o áudio antigo em vez de o reaproveitar.

from __future__ import annotations

import re

PT_PT_TEXT_VERSION = 1

# ─── Gerúndio perifrástico: "está falando" → "está a falar" ───────────────────
# Só as formas conjugadas dos auxiliares que formam perífrase em PT-BR. A lista
# é fechada (e não um "qualquer palavra antes de -ndo") para nunca tocar em
# gerúndios soltos, que em PT-PT continuam válidos ("Correndo, chegou a tempo").
_AUX_FORMAS = (
    # estar
    "estou", "estás", "está", "estamos", "estão", "estava", "estavas",
    "estávamos", "estavam", "estive", "estiveste", "esteve", "estivemos",
    "estiveram", "estiver", "estivermos", "estiverem", "estivesse",
    "estivéssemos", "estivessem", "esteja", "estejas", "estejamos", "estejam",
    "estando", "estará", "estarão", "estaria", "estariam", "estivera",
    # andar
    "ando", "andas", "anda", "andamos", "andam", "andava", "andavas",
    "andávamos", "andavam", "andei", "andaste", "andou", "andámos", "andaram",
    "ande", "andes", "andemos", "andem", "andando",
    # continuar
    "continuo", "continuas", "continua", "continuamos", "continuam",
    "continuava", "continuavas", "continuávamos", "continuavam", "continuei",
    "continuou", "continuaram", "continue", "continues", "continuemos",
    "continuem", "continuando",
    # ficar
    "fico", "ficas", "fica", "ficamos", "ficam", "ficava", "ficavas",
    "ficávamos", "ficavam", "fiquei", "ficou", "ficaram", "fique", "fiques",
    "fiquem", "ficando",
    # vir
    "venho", "vens", "vem", "vimos", "vêm", "vinha", "vinhas", "vínhamos",
    "vinham", "vim", "vieste", "veio", "viemos", "vieram", "vier", "viermos",
    "vierem", "viesse", "viéssemos", "viessem", "venha", "venhas", "venham",
    "vindo",
    # ir
    "vou", "vais", "vai", "vamos", "vão", "ia", "ias", "íamos", "iam", "fui",
    "foste", "foi", "fomos", "foram", "for", "formos", "forem", "fosse",
    "fôssemos", "fossem", "vá", "vás", "indo",
)

_AUX_RE = "|".join(sorted(_AUX_FORMAS, key=len, reverse=True))

# Gerúndios irregulares: a regra geral (-ndo → -r) só não chega nestes.
_GERUNDIO_IRREGULAR = {
    "fazendo": "fazer",
    "dizendo": "dizer",
    "trazendo": "trazer",
    "pondo": "pôr",
    "vendo": "ver",
    "indo": "ir",
    "vindo": "vir",
    "sendo": "ser",
    "tendo": "ter",
    "querendo": "querer",
    "sabendo": "saber",
    "podendo": "poder",
    "lendo": "ler",
    "crendo": "crer",
    "havendo": "haver",
}

_GERUNDIO_RE = re.compile(
    rf"\b({_AUX_RE})\s+([a-záàâãéêíóôõúüç]+ndo)\b", re.IGNORECASE | re.UNICODE
)

# ─── Tratamento depois de preposição ────────────────────────────────────────
_VOCE_PREPOSICAO = (
    (r"\bcom você\b", "contigo"),
    (r"\bpara você\b", "para ti"),
    (r"\bpor você\b", "por ti"),
    (r"\bde você\b", "de ti"),
    (r"\bem você\b", "em ti"),
    (r"\bsobre você\b", "sobre ti"),
    (r"\bsem você\b", "sem ti"),
    (r"\ba você\b", "a ti"),
)

_VOCE_RE = re.compile(r"\bvoc[êe]\b", re.IGNORECASE | re.UNICODE)

# ─── Léxico ──────────────────────────────────────────────────────────────────
# Só entradas inequívocas (ver o cabeçalho para as que ficaram de fora).
_LEXICO = (
    (r"\bcelulares\b", "telemóveis"),
    (r"\bcelular\b", "telemóvel"),
    (r"\bônibus\b", "autocarro"),
    (r"\btrens\b", "comboios"),
    (r"\btrem\b", "comboio"),
    (r"\bcafé da manhã\b", "pequeno-almoço"),
    (r"\bsorvetes?\b", "gelado"),
    (r"\bxícaras?\b", "chávena"),
    (r"\baçougue\b", "talho"),
    (r"\bcarteira de motorista\b", "carta de condução"),
    (r"\bchuveiros?\b", "duche"),
    # "tênis"/"bermuda" são plurais em Portugal ("as sapatilhas", "os calções"),
    # pelo que a troca arrasta o artigo — senão ficava "o sapatilhas". Sem
    # artigo não se sabe o género, e aí a palavra fica como está.
    (r"\b(o|os)\s+t[eê]nis\b", "as sapatilhas"),
    (r"\b(um|uns)\s+t[eê]nis\b", "umas sapatilhas"),
    (r"\b(a|as)\s+bermudas?\b", "os calções"),
    (r"\b(uma|umas)\s+bermudas?\b", "uns calções"),
    (r"\btorcida\b", "claque"),
    (r"\bcaminhões\b", "camiões"),
    (r"\bcaminhão\b", "camião"),
    (r"\bbilheteria\b", "bilheteira"),
    (r"\bcarona\b", "boleia"),
    (r"\bgarotos\b", "rapazes"),
    (r"\bgaroto\b", "rapaz"),
    (r"\bgarotas\b", "raparigas"),
    (r"\bgarota\b", "rapariga"),
)


def _preservar_caixa(original: str, novo: str) -> str:
    """Mantém a capitalização da expressão substituída."""
    if not original or not novo:
        return novo
    if original.isupper() and len(original) > 1:
        return novo.upper()
    if original[0].isupper():
        return novo[0].upper() + novo[1:]
    return novo


def _infinitivo(gerundio: str) -> str | None:
    """Infinitivo do gerúndio ('falando' → 'falar'); None se não for gerúndio."""
    chave = gerundio.lower()
    if chave in _GERUNDIO_IRREGULAR:
        return _GERUNDIO_IRREGULAR[chave]
    if len(chave) > 4 and chave.endswith("ndo"):
        return chave[:-3] + "r"
    return None


def _gerundio_para_infinitivo(texto: str) -> tuple[str, int]:
    contador = 0

    def _sub(m: re.Match) -> str:
        nonlocal contador
        aux, ger = m.group(1), m.group(2)
        inf = _infinitivo(ger)
        if not inf:
            return m.group(0)
        contador += 1
        return f"{aux} a {_preservar_caixa(ger, inf)}"

    return _GERUNDIO_RE.sub(_sub, texto), contador


def _voce_para_ti(texto: str) -> tuple[str, int]:
    """Só as formas atrás de preposição ('para você' → 'para ti')."""
    contador = 0
    for padrao, novo in _VOCE_PREPOSICAO:
        texto, n = re.subn(
            padrao,
            lambda m, nv=novo: _preservar_caixa(m.group(0), nv),
            texto, flags=re.IGNORECASE | re.UNICODE,
        )
        contador += n
    return texto, contador


def _lexico(texto: str) -> tuple[str, int]:
    contador = 0
    for padrao, novo in _LEXICO:
        texto, n = re.subn(
            padrao,
            lambda m, nv=novo: _preservar_caixa(m.group(0), nv),
            texto, flags=re.IGNORECASE | re.UNICODE,
        )
        contador += n
    return texto, contador


def to_pt_pt(texto: str) -> str:
    """Converte as marcas brasileiras conhecidas em português de Portugal.

    Determinístico e idempotente: um texto já europeu sai inalterado.
    """
    if not texto:
        return texto
    texto, _ = _gerundio_para_infinitivo(texto)
    texto, _ = _voce_para_ti(texto)
    texto, _ = _lexico(texto)
    return texto


def brazilian_markers(texto: str) -> dict[str, int]:
    """Conta as marcas brasileiras detetáveis — relatório e testes.

    `convertiveis` é o que `to_pt_pt` troca; `voce` conta todas as ocorrências
    de "você", incluindo as que ficam de propósito (sujeito, objeto direto).
    """
    if not texto:
        return {"gerundio": 0, "preposicao": 0, "lexico": 0,
                "voce": 0, "convertiveis": 0, "total": 0}
    _, ger = _gerundio_para_infinitivo(texto)
    _, prep = _voce_para_ti(texto)
    _, lex = _lexico(texto)
    voce = len(_VOCE_RE.findall(texto))
    return {
        "gerundio": ger,
        "preposicao": prep,
        "lexico": lex,
        "voce": voce,
        "convertiveis": ger + prep + lex,
        "total": ger + prep + lex + max(0, voce - prep),
    }


def is_pt_pt(texto: str) -> bool:
    """True quando não há marcas brasileiras conhecidas no texto."""
    return brazilian_markers(texto)["total"] == 0
