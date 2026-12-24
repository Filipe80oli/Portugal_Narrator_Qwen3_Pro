# cinema/sound_triggers.py
# ─── Em que palavra do texto entra cada efeito sonoro ────────────────────────
#
# A análise dizia *que* som toca e se ele vem antes, durante ou depois da fala,
# mas não *quando*: sem âncora, todos os cues "during" começavam no instante 0
# do segmento e um tiro disparado a meio da frase ouvia-se antes de a frase
# começar. Pedir segundos ao modelo não resolve — ele não sabe cronometrar e
# inventa números.
#
# A âncora certa é textual: o modelo copia a palavra em que a ação acontece
# ("disparou", "bateu", "trovejou") e o instante sai do FIM dessa palavra mais
# uma margem curta («João bateu a porta» → o som da porta entra depois de
# «porta»). A hipótese é a mesma que o projeto já usa para estimar durações
# (`TTS_CHARS_PER_SECOND`): a fala avança a um ritmo ~constante, pelo que o
# caractere N do texto cai por volta de N/15 segundos depois do início da voz.
# Não é sample-accurate, mas é a ordem de grandeza certa — e o painel de sons
# continua a deixar afinar o offset à mão.

from __future__ import annotations

import re
import unicodedata

from config.settings import SOUND_CATEGORIES, TTS_CHARS_PER_SECOND

# Ritmo usado para converter caracteres em segundos. É o mesmo número que a
# validação de duração do motor usa; ter um só evita duas estimativas
# diferentes para a mesma fala.
CHARS_PER_SECOND = float(TTS_CHARS_PER_SECOND or 15.0)
# Margem depois do fim do gatilho: o efeito começa quando a ação acaba de ser
# dita, não quando a palavra começa. Se o gatilho cair no fim do texto, o
# offset fica limitado à duração estimada do texto.
TRIGGER_AFTER_MARGIN_S = 0.30

# Gatilhos por som do catálogo. Os padrões estão sem acento porque são
# procurados no texto *dobrado* (ver `_fold`): assim "trovão" e "trovao" batem
# no mesmo sítio, sem duplicar cada palavra.
#
# Só entram verbos/substantivos que nomeiam a ação. Ambiências (chuva, café,
# noite) não têm gatilho de propósito: começam com o segmento, que é onde
# fazem sentido.
_SOUND_TRIGGERS: dict[str, str] = {
    "gunshot": r"\b(dispar\w*|tiro|tiros|balead\w*|baleou|revolver|pistola)\b",
    "explosion": r"\b(explod\w*|explosao|explosoes|bomba|explosivos)\b",
    "thunder": r"\b(trovao|trovoes|trovej\w*|trovoada)\b",
    "door_knock": r"\b(bateu|bateram|bater|toque|toques|tocou a porta)\b",
    "door_open": r"\b(abriu a porta|porta se abriu|escancarou)\b",
    "door_close": r"\b(fechou a porta|porta se fechou|porta bateu|bateu a porta)\b",
    "footsteps": r"\b(passos|caminh\w*|aproximou-se|aproximaram-se|andou)\b",
    "phone_ring": r"\b(telefone|telefonema|chamada|tocou)\b",
    "bell": r"\b(sino|sinos|campainha|sino tocou)\b",
    "glass_break": r"\b(vidro|vidros|estilhac\w*|partiu|quebrou)\b",
    "car_crash": r"\b(acidente|embateu|colidiu|capotou|travou a fundo)\b",
    "scream": r"\b(grit\w*|berr\w*|urr\w*)\b",
    "fight": r"\b(luta|briga|agrediu|soco|socos|empurrao)\b",
    "sword": r"\b(espada|lamina|lamina da espada)\b",
    "horse": r"\b(cavalo|cavalos|galop\w*|cavalg\w*)\b",
    "run": r"\b(correu|correram|correr|desatou a correr)\b",
    "fire": r"\b(fogo|chamas|incendio|ardeu|queimava)\b",
    "fire_crackle": r"\b(lareira|fogueira|brasas|crepit\w*)\b",
    "applause": r"\b(aplausos|aplaudiram|palmas)\b",
    "laughter": r"\b(riu|riram|risos|gargalh\w*)\b",
    "crying": r"\b(chorou|choraram|choro|lagrimas|soluc\w*)\b",
    "baby_cry": r"\b(bebe|crianca a chorar|recem-nascid\w*)\b",
    "shouting": r"\b(gritaria|gritos|vocifer\w*)\b",
    "heartbeat": r"\b(coracao|batimentos|pulso)\b",
    "sigh": r"\b(suspir\w*|suspiro)\b",
    "exhale": r"\b(exalou|largou o ar|deixou sair o ar)\b",
    "inhale": r"\b(inalou|inspirou|encheu os pulmoes)\b",
    "water_flow": r"\b(torneira|agua a correr|chuveiro)\b",
    "water_tap": r"\b(abriu a torneira|fechou a torneira|torneira)\b",
    "sip": r"\b(bebeu|sorveu|bebericou)\b",
    "wine_pour": r"\b(serviu o vinho|encheu o copo|vinho)\b",
    "pen_scratch": r"\b(escreveu|caneta|rabiscou|assinou)\b",
    "typing": r"\b(teclado|digitou|dactilograf\w*)\b",
    "paper_rustle": r"\b(papel|pagina|paginas|folhas|envelope)\b",
    "clink": r"\b(copos|brindaram|brinde|tchim)\b",
    "ice_clink": r"\b(gelo|copo com gelo)\b",
    "metal_clink": r"\b(metal|chaves|campainha de metal)\b",
    "bottle_open": r"\b(garrafa|abriu a garrafa|desarrolhou)\b",
    "cigarette_light": r"\b(acendeu o cigarro|isqueiro)\b",
    "match_strike": r"\b(fosforo|riscou o fosforo)\b",
    "cigarette_exhale": r"\b(fumou|tragou o cigarro|deitou fumo)\b",
    "wood_creak": r"\b(madeira|rangeu|rangido|assoalho)\b",
    "grab": r"\b(agarrou|pegou|segurou|arrancou)\b",
    "struggle": r"\b(lutou|debateu-se|forcejou)\b",
    "whoosh": r"\b(passou a voar|varreu|rajada)\b",
    "murmur": r"\b(murmur\w*|sussurr\w*)\b",
}


def _fold(text: str) -> str:
    """Texto em minúsculas e sem acentos.

    A decomposição NFKD separa a letra do acento (``á`` → ``a`` + acento
    combinante) e remover os combinantes mantém o comprimento igual ao do texto
    original — é isso que permite devolver a posição em caracteres do texto
    original a partir de uma posição no texto dobrado.
    """
    bruto = unicodedata.normalize("NFKD", str(text or "").lower())
    return "".join(ch for ch in bruto if not unicodedata.combining(ch))


def find_trigger_span(text: str, trigger: str) -> tuple[int, int] | None:
    """Início e fim (em caracteres) da palavra-gatilho no texto original.

    Aceita a palavra exata ("disparou"), com pontuação à volta ("disparou,") ou
    só o início dela — o modelo às vezes devolve o radical. Devolve ``None``
    quando o gatilho não aparece no texto (uma alucinação), para o chamador não
    colocar o som num sítio inventado.
    """
    alvo = _fold(trigger).strip()
    if not alvo:
        return None
    corpo = _fold(text)
    if not corpo:
        return None
    posicao = corpo.find(alvo)
    if posicao >= 0:
        return posicao, posicao + len(alvo)
    limpo = re.sub(r"[^0-9a-z]+", " ", alvo).strip()
    if not limpo:
        return None
    achado = re.search(r"\b" + re.escape(limpo), corpo)
    return (achado.start(), achado.end()) if achado else None


def find_trigger(text: str, trigger: str) -> int | None:
    """Posição (em caracteres) onde a palavra-gatilho começa no texto."""
    span = find_trigger_span(text, trigger)
    return span[0] if span else None


def trigger_offset_seconds(text: str, trigger: str,
                           chars_per_second: float | None = None) -> float | None:
    """Segundos (desde o início da fala) até o gatilho TERMINAR + margem.

    O som da ação começa depois de a palavra ser dita («bateu a porta» →
    depois de «porta»), não no início dela. ``None`` quando o gatilho não está
    no texto. O resultado é limitado ao tamanho do texto.
    """
    span = find_trigger_span(text, trigger)
    if span is None:
        return None
    ritmo = float(chars_per_second or CHARS_PER_SECOND) or CHARS_PER_SECOND
    total = max(0.0, len(str(text or "")) / ritmo)
    fim = span[1] / ritmo + TRIGGER_AFTER_MARGIN_S
    return round(min(fim, total), 3)


def legacy_trigger_offset_seconds(text: str, trigger: str,
                                  chars_per_second: float | None = None) -> float | None:
    """Cálculo antigo (início do gatilho, sem margem).

    Existe só para migrar offsets automáticos gravados antes da correção:
    ``backfill_sfx_offsets`` reconhece-os por coincidirem com este valor e
    recalcula-os. Não usar em código novo.
    """
    posicao = find_trigger(text, trigger)
    if posicao is None:
        return None
    ritmo = float(chars_per_second or CHARS_PER_SECOND) or CHARS_PER_SECOND
    total = max(0.0, len(str(text or "")) / ritmo)
    return round(min(posicao / ritmo, total), 3)


def guess_trigger(text: str, sound: str) -> str:
    """Palavra do texto que serve de gatilho para este som ("" se não houver).

    Usado quando o modelo não devolve gatilho — análises antigas não têm
    nenhum — e como rede de segurança quando devolve uma palavra que não está
    lá. Devolve a palavra tal como aparece no texto, para o painel a poder
    mostrar.
    """
    padrao = _SOUND_TRIGGERS.get(_base_voz(sound))
    if not padrao:
        return ""
    corpo = _fold(text)
    if not corpo:
        return ""
    achado = re.search(padrao, corpo)
    if not achado:
        return ""
    return str(text)[achado.start():achado.end()].strip()


def cue_offset_seconds(text: str, item: dict) -> float | None:
    """Offset automático (s) de um cue: gatilho já gravado ou descoberto.

    Quem manda é o gatilho; sem gatilho nem palavra de ação conhecida devolve
    ``None`` e o cue fica onde a análise o pôs (início do segmento).
    """
    if not isinstance(item, dict):
        return None
    gatilho = str(item.get("trigger") or "").strip()
    if not gatilho or find_trigger(text, gatilho) is None:
        gatilho = guess_trigger(text, item.get("sound") or "")
    if not gatilho:
        return None
    return trigger_offset_seconds(text, gatilho)


# ─── Quem faz o som ─────────────────────────────────────────────────────────
# Um grito de homem, de mulher e de criança não são o mesmo ficheiro. O texto
# diz quem grita no sujeito da frase ("uma mulher gritou", "o menino chorou",
# "ela riu"); é daí que sai a variante do som.
#
# As palavras estão SEM ACENTO porque são procuradas no texto dobrado. Ficam de
# fora as que só se distinguem pelo acento (avó/avô, avo) — preferimos não
# adivinhar o género a adivinhar mal.
_GENERO_PALAVRAS = (
    ("f", re.compile(
        r"\b(mulher|mulheres|ela|elas|rapariga|menina|senhora|dona|mae|maes|"
        r"irma|irmas|miuda|garota|moca|dama|namorada|esposa|filha|tia|prima|"
        r"neta|amiga|vizinha|aluna|professora|enfermeira|doutora)\b")),
    ("m", re.compile(
        r"\b(homem|homens|ele|eles|rapaz|menino|senhor|pai|pais|irmao|irmaos|"
        r"miudo|garoto|moco|cavalheiro|namorado|marido|filho|tio|primo|"
        r"neto|amigo|vizinho|aluno|professor|enfermeiro|doutor)\b")),
)

_FAIXA_PALAVRAS = (
    # Só o que é claramente criança. "Rapaz"/"rapariga" ficam no género: um
    # adolescente grita como gente crescida, não como um bebé.
    ("crianca", re.compile(
        r"\b(bebe|bebes|crianca|criancas|menino|menina|meninos|meninas|"
        r"miudo|miuda|garoto|garota|recem nascido|recem nascida)\b")),
    ("idoso", re.compile(
        r"\b(idoso|idosa|idosos|idosas|velho|velha|velhos|velhas|ancio|ancia)\b")),
)

# Nomes de som que são feitos por uma VOZ. A variante junta o sujeito da frase
# ("scream" + mulher adulta = "scream_woman").
_VOZES_BASE = {
    "scream": "scream", "screaming": "scream", "shriek": "scream",
    "yell": "scream", "yelling": "scream",
    "crying": "crying", "cry": "crying", "sobbing": "crying",
    "sob": "crying", "weeping": "crying",
    "laughter": "laughter", "laugh": "laughter", "laughing": "laughter",
    "shouting": "shouting", "shout": "shouting",
}
_SUFIXOS_VOZ = ("_man", "_woman", "_child")
# Só se usa uma variante que o catálogo conhece: um nome fora da lista não é
# oferecido ao modelo nem descarregado, e cair no genérico é melhor do que
# inventar uma dependência de um ficheiro que não existe.
_VARIANTES_ATIVAS = {
    str(nome).strip().lower()
    for nome in SOUND_CATEGORIES.get("voices", ()) or ()
}


def _base_voz(sound: str) -> str:
    """Nome do som sem o sufixo de quem o faz ("scream_woman" → "scream")."""
    nome = str(sound or "").strip().lower()
    for sufixo in _SUFIXOS_VOZ:
        if nome.endswith(sufixo):
            return nome[: -len(sufixo)]
    return nome


def _ultimo(texto: str, tabela) -> str:
    """Valor do grupo com a ocorrência mais à direita no texto ("" se nenhum)."""
    melhor, posicao = "", -1
    for valor, padrao in tabela:
        achados = list(padrao.finditer(texto))
        if achados and achados[-1].end() > posicao:
            posicao = achados[-1].end()
            melhor = valor
    return melhor


def actor_hint(text: str, trigger: str = "") -> tuple[str, str]:
    """(género, faixa) de quem pratica a ação do gatilho.

    Olha para a oração onde o gatilho está (o que vem antes dele, desde a
    última pontuação): é aí que está o sujeito de "uma mulher gritou". Se a
    oração não disser nada, procura em todo o segmento ("ela gritou como uma
    criança" continua a dar criança). Devolve ``('', '')`` quando o texto não
    diz quem foi.
    """
    corpo = _fold(text)
    if not corpo:
        return "", ""
    posicao = find_trigger(text, trigger) if trigger else None
    oracao = corpo[:posicao] if posicao else corpo
    oracao = re.split(r"[.!?;:\u2014\u2013\n]", oracao)[-1].strip()
    genero = _ultimo(oracao, _GENERO_PALAVRAS)
    faixa = _ultimo(oracao, _FAIXA_PALAVRAS)
    if not genero or not faixa:
        # "…e ela gritou" pode ter o género só na frase anterior.
        genero = genero or _ultimo(corpo, _GENERO_PALAVRAS)
        faixa = faixa or _ultimo(corpo, _FAIXA_PALAVRAS)
    return genero, faixa


def voice_variant(sound: str, genero: str = "", faixa: str = "") -> str:
    """Variante do som para quem o faz ("scream" + mulher → "scream_woman").

    Sem pista no texto fica o que o modelo pediu: se ele já escolheu uma
    variante, mantém-se; se pediu o genérico, fica o genérico (que é o ficheiro
    que existe sempre).
    """
    nome = str(sound or "").strip().lower()
    base = _base_voz(nome)
    if base not in _VOZES_BASE:
        return sound
    base = _VOZES_BASE[base]
    if faixa == "crianca":
        variante = f"{base}_child"
    elif genero == "f":
        variante = f"{base}_woman"
    elif genero == "m":
        variante = f"{base}_man"
    elif nome.endswith(_SUFIXOS_VOZ):
        return nome          # o modelo já disse quem é
    else:
        return base
    return variante if variante in _VARIANTES_ATIVAS else base


def trigger_for(text: str, sound: str, trigger: str = "") -> str:
    """Gatilho utilizável: o do modelo se estiver mesmo no texto, senão o
    descoberto pelas palavras de ação."""
    if trigger and find_trigger(text, trigger) is not None:
        return str(trigger).strip()
    return guess_trigger(text, sound)


def action_sound_hint(text: str) -> dict | None:
    """Som de ação mais provável numa frase curta, sem chamar o Ollama.

    Usado para frases que não justificam uma chamada ao modelo (ver
    ``_worth_analyzing``): «João bateu a porta com força.» não pode ficar sem
    som. Procura os padrões de ``_SOUND_TRIGGERS`` no texto e escolhe o match
    mais longo — o mais específico («bateu a porta» → ``door_close`` ganha a
    «bateu» → ``door_knock``). Devolve ``{"sound": ..., "trigger": ...}`` ou
    ``None``.
    """
    corpo = _fold(text)
    if not corpo:
        return None
    melhor = None          # (comprimento, som, início, fim)
    for sound, padrao in _SOUND_TRIGGERS.items():
        achado = re.search(padrao, corpo)
        if not achado:
            continue
        candidato = (achado.end() - achado.start(), sound,
                     achado.start(), achado.end())
        if melhor is None or candidato[0] > melhor[0]:
            melhor = candidato
    if melhor is None:
        return None
    _, sound, start, end = melhor
    original = str(text or "")
    gatilho = original[start:end].strip() if end <= len(original) else ""
    return {"sound": sound, "trigger": gatilho}
