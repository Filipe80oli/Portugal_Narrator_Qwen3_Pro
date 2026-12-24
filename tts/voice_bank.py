# tts/voice_bank.py
# ─── Banco de vozes de referência PT-PT ───────────────────────────────────────
#
# As âncoras geradas por descrição (VoiceDesign) obedecem ao prompt, mas o
# Qwen3-TTS não tem português de Portugal: saem com a fonética do modelo. A
# referência única de sotaque resolvia o sotaque e destruía a identidade (todas
# as personagens eram a mesma voz deslocada em pitch). O banco resolve os dois:
# uma coleção de gravações PT-PT **reais**, catalogadas por género e idade, de
# onde cada personagem recebe a sua própria voz.
#
# O banco vive em `settings.VOICE_BANK_DIR` (por omissão `voices/banco_de_vozes/`)
# e é indexado por `tools/banco_vozes.py`:
#
#   python tools/banco_vozes.py --fonte falar --por-categoria 20
#   python tools/banco_vozes.py --wav a_minha_voz.wav --categoria adulto_f
#
# Este módulo só lê: escolhe a voz certa para uma personagem (determinística e
# sem repetir vozes no mesmo elenco) e diz de que ficheiro clonar. A cópia para
# a âncora é feita pelo motor (`TTSEngine._ensure_bank_anchor`), porque só o
# motor conhece o caminho da âncora e o `ref_text`.

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

from config import settings
from core.voice_profile import is_narrator_id

logger = logging.getLogger(__name__)

# ─── Categorias ──────────────────────────────────────────────────────────────
# As faixas etárias são o que decide se um "idoso" soa a idoso. Os limites são
# convenções do projeto (documentadas no README do banco):
#
#   criança  até 12 anos
#   jovem    13-24 anos (adolescente e jovem adulto)
#   adulto   25-59 anos
#   idoso    60 anos ou mais
#
# O género tem de bater certo (nunca se põe voz feminina num homem), a idade é
# o segundo critério — uma criança fica com a voz jovem mais próxima se não
# houver vozes de criança no banco.
IDADE_CRIANCA_MAX = 12
IDADE_JOVEM_MAX = 24
IDADE_ADULTO_MAX = 59

# Um menino com menos de 10 anos é servido pelas vozes de MENINA (crianca_f),
# e não pelas de menino: no banco, as gravações de menino são de rapazes de
# 10-12 anos, em que a voz já mudou, e abaixo dos 10 anos menina e menino soam
# à mesma coisa. É uma decisão do dono do banco (para a desligar, basta pôr
# aqui 0). As vozes de menina são apenas PREFERIDAS: se não existir nenhuma, a
# personagem segue a cadeia masculina normal (menino → jovem → adulto), nunca
# uma voz feminina adulta só por causa desta preferência.
IDADE_MENINA_ATE = 10

# Separação mínima entre o F0 médio das vozes do mesmo género que contracenam.
# O modelo TTS comprime diferenças pequenas (duas referências a 18 Hz podem
# sair a 2 Hz), por isso o limiar é sobre as referências e generoso: 25 Hz é
# cerca de 4 semitons numa voz masculina de 95 Hz e 2,3 semitons numa feminina
# de 190 Hz. A separação não troca a categoria da personagem: se as vozes da
# categoria estiverem todas próximas, escolhe a que mais se afasta (ver
# `escolher`). Homens e mulheres não são comparados: um timbre masculino a
# 150 Hz e um feminino a 150 Hz não se confundem.
F0_SEPARACAO_MIN_HZ = float(
    getattr(settings, "VOICE_BANK_F0_SEPARACAO_HZ", 25.0) or 0.0
)

CATEGORIA_NARRADOR = "narrador"

CATEGORIAS: tuple[str, ...] = (
    "narrador",
    "crianca_f", "crianca_m",
    "jovem_f", "jovem_m",
    "adulto_f", "adulto_m",
    "idoso_f", "idoso_m",
)

ROTULOS: dict[str, str] = {
    "narrador": "narrador",
    "crianca_f": "menina (até 12 anos)",
    "crianca_m": "menino (até 12 anos)",
    "jovem_f": "mulher jovem (13-24)",
    "jovem_m": "homem jovem (13-24)",
    "adulto_f": "mulher adulta (25-59)",
    "adulto_m": "homem adulto (25-59)",
    "idoso_f": "idosa (60+)",
    "idoso_m": "idoso (60+)",
}

# Quando uma categoria está vazia, a voz vem da primeira que existir nesta
# cadeia. Ordem: mantém o género, aproxima a idade.
_FALLBACK: dict[str, tuple[str, ...]] = {
    "crianca_f": ("crianca_f", "jovem_f", "adulto_f"),
    "crianca_m": ("crianca_m", "jovem_m", "adulto_m"),
    "jovem_f": ("jovem_f", "adulto_f"),
    "jovem_m": ("jovem_m", "adulto_m"),
    "adulto_f": ("adulto_f", "jovem_f", "idoso_f"),
    "adulto_m": ("adulto_m", "jovem_m", "idoso_m"),
    "idoso_f": ("idoso_f", "adulto_f"),
    "idoso_m": ("idoso_m", "adulto_m"),
    "narrador": ("narrador", "adulto_m", "adulto_f", "jovem_m", "jovem_f",
                 "idoso_m", "idoso_f"),
}


_IDADE_RE = (
    re.compile(r"(?:cerca de|cerca|aproximadamente|~)?\s*(\d+)\s*anos?"
               r"\s*(?:de\s*idade)?"),
    re.compile(r"(\d+)\s*[-\s]\s*ano[s]?\s*-?\s*old"),
    re.compile(r"(\d+)\s*[-\s]\s*year[s]?\s*-?\s*old"),
)


# Palavras de idade (usadas só quando a descrição não diz a idade em anos).
# A ordem é a prioridade: «bebé/criança» antes de «menino/menina», e «jovem»
# antes de «menino/menina», para «menina ou mulher jovem» valer como jovem.
# O valor é a idade representativa da faixa de `categoria_base`.
_IDADE_PALAVRAS: tuple[tuple[re.Pattern, int], ...] = (
    (re.compile(r"\b(?:beb[ée]s?|crian[cç]as?|criancinhas?|children|child)\b"), 8),
    (re.compile(r"\b(?:adolescentes?|teenagers?|teens?)\b"), 16),
    (re.compile(
        r"\b(?:idosos?|idosas?|velhos?|velhas?|anci[ãa]os?|anci[ãa]s?"
        r"|elderly|old\s+(?:man|woman|lady))\b"
    ), 70),
    (re.compile(r"\b(?:jovem|jovens|young)\b"), 20),
    (re.compile(r"\b(?:meninos?|meninas?|boys?|girls?)\b"), 8),
)


def idade_por_palavra(texto: str) -> int | None:
    """Idade representativa de uma palavra de idade na descrição (None se não houver).

    «jovem» → 20, «idosa/velho» → 70, «criança/bebé/menino» → 8,
    «adolescente» → 16. Não olha a números: quem tem idade em anos fica com
    ela (ver ``idade_da_descricao``).
    """
    baixo = str(texto or "").lower()
    for padrao, idade in _IDADE_PALAVRAS:
        if padrao.search(baixo):
            return idade
    return None


def idade_da_descricao(texto: str) -> int | None:
    """Idade mencionada na descrição de voz (None se não houver).

    É a única fonte de idade do projeto: o motor usa esta função em vez de
    repetir os padrões (ver ``TTSEngine._extract_age``).

    A idade em anos mandou sempre («17 anos», «9-year-old»). Só quando não há
    anos é que entram as palavras de idade («jovem», «idosa», «criança»,
    «velho», «adolescente», «menino»), com o valor de ``idade_por_palavra``.
    """
    baixo = str(texto or "").lower()
    for padrao in _IDADE_RE:
        match = padrao.search(baixo)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                continue
    return idade_por_palavra(baixo)


def idade_valida(valor: Any) -> int | None:
    """Idade numérica plausível (None para vazio, texto ou fora de 1-129)."""
    try:
        idade = int(valor)                     # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return idade if 0 < idade < 130 else None


def f0_da_voz(entrada: dict | None) -> float | None:
    """F0 médio válido de uma entrada do banco (None se não foi medido)."""
    try:
        valor = float((entrada or {}).get("f0_hz"))
    except (TypeError, ValueError):
        return None
    return valor if valor > 0 else None


def genero_curto(valor: Any) -> str:
    """Género em 'f'/'m'/'' a partir de qualquer vocabulário do projeto."""
    chave = str(valor or "").strip().lower()
    if chave in ("f", "fem", "feminina", "feminino", "female", "woman",
                 "girl", "mulher", "menina", "rapariga"):
        return "f"
    if chave in ("m", "masc", "masculina", "masculino", "male", "man",
                 "boy", "homem", "menino", "rapaz"):
        return "m"
    # Descrições inteiras: "Voz feminina, idosa (70 anos)…"
    if re.search(r"\b(feminin\w*|mulher|menina|rapariga|female|woman|girl)\b",
                 chave):
        return "f"
    if re.search(r"\b(masculin\w*|homem|menino|rapaz|male|man|boy)\b", chave):
        return "m"
    return ""


def categoria_base(genero: str, idade: int | None) -> str:
    """Categoria exata (com queda para adulto quando a idade é desconhecida)."""
    letra = genero_curto(genero) or "m"
    if idade is None:
        return f"adulto_{letra}"
    if idade <= IDADE_CRIANCA_MAX:
        return f"crianca_{letra}"
    if idade <= IDADE_JOVEM_MAX:
        return f"jovem_{letra}"
    if idade <= IDADE_ADULTO_MAX:
        return f"adulto_{letra}"
    return f"idoso_{letra}"


def genero_pedido(cid: str, descricao: str = "", genero: str = "",
                  idade: int | None = None) -> str:
    """'f'/'m' com que a personagem é servida pelo banco.

    É a mesma decisão de `categoria_preferida`: a descrição manda, o campo do
    elenco é o recurso, e sem nenhum dos dois vale `character_gender` (nome e
    contexto). Existe à parte para a separação de F0 comparar só vozes do
    mesmo género — um homem a 150 Hz e uma mulher a 150 Hz não se confundem.
    """
    letra = genero_curto(descricao) or genero_curto(genero)
    if not letra:
        from core.voice_profile import character_gender
        letra = genero_curto(
            character_gender({"description": descricao, "name": cid}, cid)
        )
    return letra or "m"


def categoria_preferida(cid: str, descricao: str, genero: str = "",
                        idade: int | None = None) -> str:
    """Categoria pedida por uma personagem (sem considerar disponibilidade)."""
    # Quem é narrador decide-se num só sítio (core/voice_profile.py): as
    # variantes "narrator"/"narrador"/"narradora" são o mesmo papel.
    if is_narrator_id(cid):
        return CATEGORIA_NARRADOR
    idade = idade if idade is not None else idade_da_descricao(descricao)
    return categoria_base(genero_pedido(cid, descricao, genero, idade), idade)


def cadeia(categoria: str) -> tuple[str, ...]:
    """Categorias aceitáveis, da mais para a menos parecida."""
    return _FALLBACK.get(categoria, (categoria, "adulto_f", "adulto_m"))


def categorias_pedidas(cid: str, descricao: str = "", genero: str = "",
                       idade: int | None = None) -> tuple[str, ...]:
    """Categorias por que esta personagem é servida, da melhor para a pior.

    É a `cadeia` da categoria pedida, com a exceção dos meninos com menos de
    `IDADE_MENINA_ATE` anos, que pedem primeiro as vozes de menina (ver o
    comentário da constante). A ordem garante que um menino acaba com a melhor
    voz masculina disponível quando não houver vozes de menina, em vez de
    ficar com uma voz de mulher por causa da preferência.
    """
    idade = idade if idade is not None else idade_da_descricao(descricao)
    categoria = categoria_preferida(cid, descricao, genero, idade)
    if (categoria == "crianca_m" and idade is not None
            and idade < IDADE_MENINA_ATE):
        return ("crianca_f",) + cadeia(categoria)
    return cadeia(categoria)


# ─── Leitura do banco ────────────────────────────────────────────────────────

_cache: dict[str, Any] = {"mtime": None, "vozes": []}


def bank_dir() -> Path:
    return Path(getattr(settings, "VOICE_BANK_DIR",
                        Path(settings.VOICES_DIR) / "banco_de_vozes"))


def index_path() -> Path:
    return bank_dir() / "indice.json"


def is_enabled() -> bool:
    return bool(getattr(settings, "VOICE_BANK_ENABLED", True))


def _mtime(caminho: Path | None = None) -> float | None:
    try:
        return (Path(caminho) if caminho is not None
                else index_path()).stat().st_mtime
    except OSError:
        return None


def hash_audio(caminho: Path | str, bloco: int = 1 << 20) -> str:
    """Impressão digital BLAKE2b (128 bits) do conteúdo de um WAV.

    O índice guarda-a em `wav_hash`. Ao contrário do mtime + tamanho, comparar
    o conteúdo deteta uma gravação substituída mesmo quando o ficheiro novo
    tem o mesmo tamanho e a data de modificação foi preservada (uma cópia com
    `copy2` ou um restauro de backup, por exemplo). Percorrer o banco do
    projeto (145 WAVs, 52 MB) leva ~0,3 s — muito menos do que remedir as vozes
    (~80 s). Devolve "" quando o ficheiro não pode ser lido.
    """
    digest = hashlib.blake2b(digest_size=16)
    try:
        with open(caminho, "rb") as ficheiro:
            for parte in iter(lambda: ficheiro.read(bloco), b""):
                digest.update(parte)
    except OSError:
        return ""
    return digest.hexdigest()


def voz_utilizavel(entrada: dict) -> bool:
    """False quando o índice marca a voz como não utilizável (`utilizavel: false`).

    Serve para tirar de circulação uma gravação que não serve a sua categoria
    (ex.: F0 de homem em ``idoso_f``) sem apagar o WAV. ``vozes()`` não a
    devolve, por isso não é escolhida, não aparece no seletor e uma personagem
    que a tenha guardada (``bank_voice``) recebe outra voz.
    """
    if not isinstance(entrada, dict):
        return False
    valor = entrada.get("utilizavel", True)
    if isinstance(valor, str):
        return valor.strip().lower() not in ("false", "0", "nao", "não", "no")
    return bool(valor)


def vozes(forcar: bool = False) -> list[dict]:
    """Entradas do banco (com cache por mtime do índice).

    As entradas marcadas com ``utilizavel: false`` ficam de fora: continuam no
    índice (com o WAV), mas não são oferecidas nem escolhidas.
    """
    stamp = _mtime()
    if not forcar and _cache["mtime"] == stamp and _cache["vozes"]:
        return _cache["vozes"]
    if stamp is None:
        _cache.update(mtime=None, vozes=[])
        return []
    try:
        data = json.loads(index_path().read_text(encoding="utf-8"))
    except Exception as exc:                                 # noqa: BLE001
        logger.warning("Banco de vozes ilegível (%s): %s", index_path(), exc)
        _cache.update(mtime=stamp, vozes=[])
        return []

    entradas: list[dict] = []
    for item in data.get("vozes", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict):
            continue
        wav = bank_dir() / str(item.get("wav") or "")
        if not item.get("id") or not wav.is_file():
            continue
        if not voz_utilizavel(item):
            continue
        entrada = dict(item)
        entrada["caminho"] = str(wav)
        entradas.append(entrada)
    _cache.update(mtime=stamp, vozes=entradas)
    return entradas


def catalogo_no_lugar() -> bool:
    """True quando o banco é o catálogo indexado no lugar (`--indexar`)."""
    pasta = bank_dir()
    return (pasta / "voice_catalog.json").is_file() or any(
        pasta.glob("*/perfil_vozes.json")
    )


def indice_desatualizado() -> bool:
    """True quando o catálogo mudou depois de o `indice.json` ser escrito.

    O modo `--indexar` lê o catálogo no lugar; ao contrário do importador, não
    há nada a atualizar o índice quando aparece uma voz nova. Sem este aviso,
    a voz nova só entrava depois de alguém se lembrar de correr o comando outra
    vez. Um banco importado (`categoria/` sem `perfil_vozes.json`) não entra
    nesta verificação: o importador escreve o índice ele próprio.

    Além do mtime, as entradas com `wav_hash` são comparadas pelo conteúdo:
    substituir um WAV com `copy2` preserva mtime e tamanho, e só a impressão
    digital revela a troca. Percorrer o banco do projeto custa ~0,15 s.
    """
    if not is_enabled() or not catalogo_no_lugar():
        return False
    indice = index_path()
    limite = _mtime(indice)
    if limite is None:
        return True                    # há catálogo mas nunca foi indexado

    pasta = bank_dir()
    fontes: list[Path] = []
    mestre = pasta / "voice_catalog.json"
    if mestre.is_file():
        fontes.append(mestre)
    fontes.extend(pasta.glob("*/perfil_vozes.json"))
    narrador = pasta / "narrador"
    if narrador.is_dir():
        fontes.append(narrador)        # ficheiro novo/removido muda a pasta
        fontes.extend(narrador.glob("*.wav"))
    for caminho in fontes:
        stamp = _mtime(caminho)
        if stamp is not None and stamp > limite + 0.01:
            return True

    # Lê o índice cru (o `vozes()` esconde as entradas cujo WAV já não existe,
    # e uma voz apagada também deixa o índice desatualizado).
    try:
        cru = json.loads(indice.read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return True
    for entrada in cru.get("vozes") or []:
        if not isinstance(entrada, dict):
            continue
        caminho = pasta / str(entrada.get("wav") or "")
        # Substituir um WAV com o mesmo nome não mexe nos perfis: o índice
        # fica com a F0 e a duração antigas até ser refeito.
        if not caminho.is_file():
            return True                # o índice aponta para uma voz que saiu
        stamp = _mtime(caminho)
        if stamp is not None and stamp > limite + 0.01:
            return True
        # O mtime pode não mudar (cópia com `copy2`): a impressão digital é a
        # única forma de ver o áudio substituído. Entradas antigas, sem hash,
        # continuam a ser avaliadas só pelo mtime até serem reindexadas.
        guardado = str(entrada.get("wav_hash") or "")
        if guardado and hash_audio(caminho) != guardado:
            return True
    return False


def aviso_indice_desatualizado() -> str:
    """Mensagem para o arranque, ou "" quando o índice está em dia."""
    try:
        if not indice_desatualizado():
            return ""
    except Exception as exc:                                 # noqa: BLE001
        logger.debug("Não foi possível verificar o índice do banco: %s", exc)
        return ""
    return (
        "⚠️ O índice do banco de vozes está desatualizado face ao catálogo "
        f"({bank_dir()}). Corre `python tools/banco_vozes.py --indexar` para "
        "incluir as vozes novas ou alteradas."
    )


def reindexar(log_fn=None) -> int:
    """Reconstrói o índice do catálogo que está no lugar do banco.

    É o mesmo trabalho do `python tools/banco_vozes.py --indexar`, mas dentro
    do processo da app: o arranque usa-o quando o índice ficou para trás. O
    import do módulo da linha de comandos é feito aqui e não no topo, para a
    app não pagar (nem carregar numpy/soundfile) quando o índice está em dia.

    Devolve o número de vozes indexadas (0 quando não há catálogo legível) e
    envia cada linha de progresso para `log_fn`; sem ele, imprime no stdout.
    Só as vozes novas ou alteradas são medidas; as restantes reaproveitam as
    métricas do índice (no banco de 143 vozes: ~0,3 s, contra ~80 s de uma
    medição completa). O arranque chama isto numa thread: a primeira indexação
    de um catálogo novo continua a ser pesada.
    """
    from tools import banco_vozes

    return banco_vozes.indexar_catalogo(bank_dir(), log_fn=log_fn)


def por_categoria() -> dict[str, list[dict]]:
    mapa: dict[str, list[dict]] = {c: [] for c in CATEGORIAS}
    for entrada in vozes():
        mapa.setdefault(str(entrada.get("categoria") or ""), []).append(entrada)
    return mapa


def disponivel() -> bool:
    """True quando o banco está ligado e tem pelo menos uma voz."""
    return is_enabled() and bool(vozes())


def resumo() -> dict[str, int]:
    mapa = por_categoria()
    return {categoria: len(mapa.get(categoria) or [])
            for categoria in CATEGORIAS}


def entrada_por_id(voz_id: str) -> dict | None:
    alvo = str(voz_id or "")
    return next((v for v in vozes() if v.get("id") == alvo), None)


def marca(entrada: dict) -> str:
    """Impressão digital do ficheiro de uma voz (nome|mtime|tamanho).

    É o que diz se a âncora de uma personagem ainda é a cópia da MESMA
    gravação: reimportar uma voz (mesmo id, ficheiro novo) tem de obrigar a
    refazer a âncora. O motor grava esta marca em `bank_stamp` ao copiar a
    âncora e é com ela que `pendente` compara (ver `_ensure_bank_anchor`).
    """
    if not isinstance(entrada, dict):
        return ""
    caminho = Path(str(entrada.get("caminho") or ""))
    if not caminho.name:
        caminho = bank_dir() / str(entrada.get("wav") or "")
    try:
        stat = caminho.stat()
        return f"{caminho.name}|{int(stat.st_mtime)}|{stat.st_size}"
    except OSError:
        return caminho.name


def f0_plausivel(entrada: dict) -> bool:
    """A voz está na faixa de F0 da categoria em que foi catalogada?

    O catálogo é feito por pastas e à mão: uma gravação masculina ficou numa
    pasta de mulheres adultas (135 Hz em ``adulto_f``) e era essa a voz
    oferecida às mulheres do elenco — a categoria dizia uma coisa e o áudio
    outra. Vozes sem F0 medido continuam a ser aceites: sem medida não há
    motivo para rejeitar.
    """
    from tts.f0_calibration import FAIXAS_F0, f0_em_faixa

    f0 = f0_da_voz(entrada)
    if f0 is None:
        return True
    categoria = str(entrada.get("categoria") or "").strip().lower()
    return f0_em_faixa(f0, FAIXAS_F0.get(categoria))


def _candidatos_por_categoria(
    categorias: Iterable[str], genero_preferido: str = ""
) -> Iterable[tuple[int, list[dict]]]:
    """Categorias pedidas com vozes, pela ordem de preferência."""
    mapa = por_categoria()
    for rank, nome in enumerate(categorias):
        lista = [v for v in (mapa.get(nome) or [])]
        if nome == CATEGORIA_NARRADOR and genero_preferido:
            preferidas = [v for v in lista
                          if genero_curto(v.get("genero")) == genero_preferido]
            lista = preferidas or [v for v in lista
                                   if not genero_curto(v.get("genero"))]
        if lista:
            yield rank, lista


def _candidatos(categorias: Iterable[str],
                genero_preferido: str = "") -> list[dict]:
    """Vozes da primeira das categorias pedidas que tenha vozes ACEITÁVEIS.

    A queda para outra faixa etária (uma criança sem vozes de criança fica com
    a voz jovem mais próxima) só acontece quando a categoria pedida está vazia:
    se existem vozes de criança, é uma delas que serve — a personagem não vai
    buscar uma voz adulta só porque ela existe.

    Uma categoria cujas vozes estão todas fora da faixa de F0 da categoria é
    saltada: no banco real, 41 de 143 gravações estão catalogadas na faixa
    errada (uma pasta de «mulheres idosas» a 112-126 Hz, ou seja, vozes de
    homem), e oferecê-las é pior do que descer um degrau de idade — uma mulher
    idosa com voz de mulher adulta é menos errado do que uma mulher com voz de
    homem. Se nenhuma categoria da cadeia tiver vozes plausíveis, volta-se à
    primeira que tiver vozes: uma voz do banco (PT-PT real) é melhor do que
    ficar sem âncora.

    ``genero_preferido`` só é usado quando a própria categoria não fixa o
    género (caso do narrador): evita dar uma voz feminina a um narrador homem.
    """
    primeira: list[dict] = []
    for _rank, lista in _candidatos_por_categoria(categorias, genero_preferido):
        if not primeira:
            primeira = lista
        plausiveis = [v for v in lista if f0_plausivel(v)]
        if plausiveis:
            return plausiveis
    return primeira


def _hash_rank(cid: str, voz_id: str) -> int:
    """Desempate estável entre vozes que servem igualmente bem a personagem."""
    chave = f"{cid}:{voz_id}".encode("utf-8")
    return int(hashlib.sha1(chave).hexdigest()[:8], 16)


def escolher(cid: str, descricao: str = "", genero: str = "",
             idade: int | None = None, em_uso: Iterable[str] = (),
             voz_guardada: str = "", manual: bool = False,
             f0_em_uso: Iterable[float] = (),
             separacao_f0_min: float | None = None) -> dict | None:
    """Voz do banco para uma personagem — determinística e sem repetições.

    Regras, por ordem:

    1. `voz_guardada` (o `bank_voice` gravado no JSON) manda, desde que a voz
       ainda exista no banco e corresponda à categoria de agora — editar a voz
       no painel (ex.: de adulta para idosa) tem de mudar a voz, mesmo que o
       banco só tenha vozes adultas para cair. Se a separação for pedida e a
       voz guardada colidir com outra do grupo, é trocada (a não ser que seja
       `manual=True`). Com `manual=True` (voz escolhida à mão no painel) a
       categoria deixa de ser exigida: a escolha do utilizador vale mais do
       que a faixa etária;
    2. entre as vozes livres da categoria (e das categorias de recurso) prefere
       a de idade mais próxima da personagem — com 30 vozes adultas, a hash
       sozinha dava uma voz de 31 anos a uma personagem de 58. O desempate é a
       hash de `cid`+voz, pelo que a mesma personagem continua a soar igual em
       todas as execuções e o cache do áudio continua a bater;
    3. se `f0_em_uso` e `separacao_f0_min` forem indicados, evita as vozes a
       menos dessa distância das já escolhidas, DENTRO da categoria que já
       servia a personagem. A separação nunca troca a faixa etária por uma
       mais distante: um adulto de 40 anos não passa a soar a adolescente só
       porque as vozes adultas estão próximas. Sem voz separada, escolhe a que
       mais se afasta (nunca falha por causa desta regra);
    4. se todas estiverem em uso no elenco, aceita repetir antes de desistir
       (melhor uma voz repetida do que ficar sem âncora).

    ``em_uso`` são os ids já atribuídos a outras personagens deste livro.
    ``f0_em_uso`` são os F0 das vozes do MESMO GÉNERO com quem esta personagem
    vai contracenar (e das escolhas manuais desse grupo). Sem estes argumentos
    o comportamento é o antigo.
    """
    if not is_enabled():
        return None
    categorias = categorias_pedidas(cid, descricao, genero, idade)

    minimo = (F0_SEPARACAO_MIN_HZ if separacao_f0_min is None
              else float(separacao_f0_min or 0.0))
    referencias: list[float] = []
    for valor in f0_em_uso:
        try:
            f0 = float(valor)
        except (TypeError, ValueError):
            continue
        if f0 > 0:
            referencias.append(f0)

    usados = {str(v) for v in em_uso if v}
    guardada = entrada_por_id(voz_guardada)
    # Uma voz gravada no JSON só continua a mandar se for aceitável HOJE: a
    # categoria tem de bater certo e o F0 tem de estar na faixa dela. Sem a
    # segunda condição, uma personagem com uma voz de homem gravada como
    # «mulher adulta» nunca saía dela — a voz guardada vencia a auditoria.
    # A escolha manual continua a valer sobre tudo.
    if guardada is not None and manual:
        return guardada
    if guardada is not None and (
        str(guardada.get("categoria")) == categorias[0]
        and f0_plausivel(guardada)
    ):
        f0_guardada = f0_da_voz(guardada)
        separada = (
            not referencias or minimo <= 0 or f0_guardada is None
            or min(abs(f0_guardada - ref) for ref in referencias) >= minimo
        )
        if manual or (separada and guardada["id"] not in usados):
            return guardada

    genero_preferido = genero_curto(descricao) or genero_curto(genero)
    idade_pedida = idade if idade is not None else idade_da_descricao(descricao)

    def _ordem(entrada: dict) -> tuple[int, int]:
        idade_voz = idade_valida(entrada.get("idade"))
        if idade_pedida is None or idade_voz is None:
            distancia = 1000
        else:
            distancia = abs(idade_voz - idade_pedida)
        return distancia, _hash_rank(str(cid), str(entrada.get("id")))
    candidatos = _candidatos(categorias, genero_preferido)
    if not candidatos:
        return None
    livres = [v for v in candidatos if v["id"] not in usados]
    lista = livres or candidatos

    if minimo > 0 and referencias:
        # Primeiro uma voz CONFIRMADA fora do raio. A categoria é a mesma de
        # sempre: a separação só escolhe dentro dela. Se não houver, prefere
        # uma voz sem F0 medido (pode estar separada) à colisão conhecida; em
        # último caso, a que mais se afasta.
        confirmadas = []
        sem_f0 = []
        medidas = []
        for voz in lista:
            f0 = f0_da_voz(voz)
            if f0 is None:
                sem_f0.append(voz)
                continue
            distancia = min(abs(f0 - ref) for ref in referencias)
            if distancia >= minimo:
                confirmadas.append(voz)
            medidas.append((distancia, voz))
        if confirmadas:
            return min(confirmadas, key=_ordem)
        if sem_f0:
            return min(sem_f0, key=_ordem)
        if medidas:
            return min(medidas, key=lambda par: (-par[0],) + _ordem(par[1]))[1]

    return min(lista, key=_ordem)


def atribuir_elenco(personagens: dict,
                    separar: Iterable[str] | None = None) -> dict[str, str]:
    """Atribui voz do banco a cada personagem de um elenco, sem repetições.

    Chamada uma vez antes de gerar as âncoras (``TTSEngine.prepare_anchors``).
    O resultado fica gravado em `characters[cid]["bank_voice"]`, pelo que a
    atribuição é estável mesmo que o banco cresça depois: mudar a lista só
    afeta personagens novas.

    ``separar`` são as personagens que contracenam no mesmo trecho e entre as
    quais se exige `F0_SEPARACAO_MIN_HZ`. São atribuídas PRIMEIRO (depois das
    escolhas manuais), para ficarem com as vozes mais distintas do banco; o
    resto do elenco reparte as que sobram sem essa exigência. Isto importa num
    livro: 50 personagens não cabem em 25 Hz de F0, mas as cinco de uma cena
    cabem. Sem ``separar``, a exigência aplica-se ao elenco inteiro.

    Nada é escrito no JSON aqui — a UI decide quando persistir a análise.
    """
    todos = {
        cid: cdata for cid, cdata in (personagens or {}).items()
        if isinstance(cdata, dict)
    }
    grupo = set(todos) if separar is None else {
        str(cid) for cid in separar if str(cid) in todos
    }
    atribuicoes: dict[str, str] = {}
    # As escolhas manuais ficam reservadas ANTES do sorteio: sem isto, uma
    # personagem automática podia levar a voz que o utilizador já tinha dado a
    # outra, e a manual só a recuperava por cima (duas personagens iguais).
    em_uso: set[str] = set()
    f0_por_genero: dict[str, list[float]] = {"f": [], "m": []}
    for cid, cdata in todos.items():
        if not cdata.get("bank_voice_manual"):
            continue
        voz_id = str(cdata.get("bank_voice") or "")
        if not voz_id:
            continue
        em_uso.add(voz_id)
        if cid in grupo:
            f0 = f0_da_voz(entrada_por_id(voz_id))
            genero = genero_pedido(
                cid, str(cdata.get("description") or ""),
                str(cdata.get("gender") or ""),
                idade_valida(cdata.get("age")),
            )
            if f0 is not None:
                f0_por_genero.setdefault(genero, []).append(f0)

    # O grupo da cena primeiro; o resto depois. Cada metade por cid, para a
    # atribuição não depender da ordem do dict.
    ordem = sorted(grupo) + sorted(set(todos) - grupo)
    for cid in ordem:
        cdata = todos.get(cid)
        if not isinstance(cdata, dict):
            continue
        # Um WAV escolhido pelo utilizador não é uma voz do banco: não se
        # atribui nada por cima (o motor também nunca o substitui).
        refer = str(cdata.get("ref_audio") or "")
        if refer:
            from tts.engine import is_anchor_filename

            # Só um WAV do utilizador que ainda existe bloqueia o banco. Uma
            # referência em falta (cache limpo, análise antiga) não é uma
            # escolha utilizável: antes impedia a atribuição e a personagem
            # ficava «em falta» para sempre, sem voz do banco.
            if not is_anchor_filename(refer) and Path(refer).is_file():
                continue
        # Vozes de recurso (WAV do utilizador, âncora de sotaque): não entram
        # no sorteio e não ocupam lugar no banco.
        no_grupo = cid in grupo
        descricao = str(cdata.get("description") or "")
        campo_genero = str(cdata.get("gender") or "")
        idade = idade_valida(cdata.get("age"))
        genero = genero_pedido(cid, descricao, campo_genero, idade)
        escolhida = escolher(
            cid,
            descricao=descricao,
            genero=campo_genero,
            idade=idade,
            em_uso=em_uso,
            voz_guardada=str(cdata.get("bank_voice") or ""),
            manual=bool(cdata.get("bank_voice_manual")),
            f0_em_uso=f0_por_genero.get(genero, []) if no_grupo else (),
            separacao_f0_min=F0_SEPARACAO_MIN_HZ if no_grupo else 0.0,
        )
        if escolhida is None:
            continue
        atribuicoes[cid] = escolhida["id"]
        em_uso.add(escolhida["id"])
        if no_grupo:
            # O grupo é o género PEDIDO, não o da gravação: um menino de 8
            # anos é servido por uma voz de menina (crianca_f), mas continua
            # a ser comparado com os outros meninos.
            f0 = f0_da_voz(escolhida)
            if f0 is not None:
                f0_por_genero.setdefault(genero, []).append(f0)
    return atribuicoes


def pendente(cid: str, cdata: dict) -> bool:
    """True quando a voz do banco desta personagem ainda não está na âncora.

    O motor copia a gravação do banco para a âncora da personagem
    (`TTSEngine._ensure_bank_anchor`). Uma personagem que já tinha uma âncora
    antiga — gerada por descrição, de antes de haver banco — só troca de voz
    quando essa cópia é refeita; sem esta pergunta, o painel dizia «voz do
    banco» e o áudio continuava com a voz velha, para sempre, até alguém
    editar a descrição de voz à mão.

    Um WAV escolhido pelo utilizador nunca conta como pendente: essa voz é
    dele e o banco não lha tira.
    """
    if not disponivel() or not isinstance(cdata, dict):
        return False
    actual = str(cdata.get("ref_audio") or "")
    if actual:
        # Import tardio: `tts.engine` importa este módulo.
        from tts.engine import is_anchor_filename

        if not is_anchor_filename(actual) and Path(actual).is_file():
            return False
    escolhida = escolher(
        cid, str(cdata.get("description") or ""),
        str(cdata.get("gender") or ""),
        idade=idade_valida(cdata.get("age")),
        voz_guardada=str(cdata.get("bank_voice") or ""),
        manual=bool(cdata.get("bank_voice_manual")),
    )
    if escolhida is None:
        return False
    if not actual:
        return True
    if not Path(actual).is_file():
        # Uma âncora em falta continua a ser comparada pela marca (o motor
        # sabe regenerá-la); uma referência solta em falta é que não pode
        # bloquear a voz do banco.
        from tts.engine import is_anchor_filename

        if not is_anchor_filename(actual):
            return True
    return (str(cdata.get("bank_voice") or "") != str(escolhida.get("id"))
            or str(cdata.get("voice_source") or "") != "bank"
            or str(cdata.get("bank_stamp") or "") != marca(escolhida))


def descricao_da_voz(entrada: dict) -> str:
    """Texto curto para o painel: 'banco · adulto_m/falar_686 (43 anos, M)'.

    Quando a entrada tem nome e sotaque (catálogo importado), eles aparecem
    depois do id: com 140 vozes, o id sozinho não diz ao utilizador de quem se
    trata. O id fica sempre, para diagnosticar a voz que está a ser usada.
    """
    if not entrada:
        return ""
    categoria = str(entrada.get("categoria") or "")
    idade = entrada.get("idade")
    genero = genero_curto(entrada.get("genero"))
    detalhe = []
    if idade not in (None, ""):
        detalhe.append(f"{idade} anos")
    if genero:
        detalhe.append("F" if genero == "f" else "M")
    extra = f" ({', '.join(detalhe)})" if detalhe else ""
    texto = f"banco · {entrada.get('id')} [{ROTULOS.get(categoria, categoria)}]{extra}"
    nome = str(entrada.get("nome") or "").strip()
    sotaque = str(entrada.get("sotaque") or "").strip()
    if nome:
        texto += f" · {nome}"
    if sotaque:
        texto += f" · {sotaque}"
    return texto
