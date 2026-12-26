# tts/clone_base.py
# ─── Base comum dos motores de clonagem (XTTS-v2 e VoxCPM2) ──────────────────
#
# Os dois motores clonam uma gravação PT-PT (âncora, voz do banco, narrador ou
# referência de sotaque) e correm num worker próprio, num ambiente Python
# separado (ver tts/worker_client.py). O que é comum fica aqui: escolha de
# voz, estado de voz, atribuição de vozes do banco, ciclo de vida do worker e
# cache do TTSEngine. O que muda entre os motores — política de voz, worker e
# síntese — fica nos filhos (tts/xtts_engine.py e tts/voxcpm_engine.py).
#
# Cada filho preenche os atributos de identidade/política para manter o
# comportamento que já tinha (ver as flags `_banco_antes_do_narrador`,
# `_hashed_anchors`, `_preserva_wav_utilizador`, etc.).

from __future__ import annotations

import os
import sys
from pathlib import Path

from config import settings
from tts.engine import TTSEngine, anchor_description_hash
from tts.worker_client import WorkerClient, WorkerError


class CloneEngine(TTSEngine):
    """Lógica partilhada dos motores que clonam um WAV (XTTS-v2, VoxCPM2)."""

    # A voz escolhe-se dentro do motor (âncora/banco/narrador): os itens de
    # um lote não levam `bank_voice` nem `bank_voice_manual`, por isso a
    # geração em lotes do TTSEngine não se aplica.
    supports_batch = False

    # ── identidade do motor (preenchida nos filhos) ──────────────────────────
    clone_label = ""                  # nome curto em detalhes: "XTTS" / "VoxCPM2"
    ready_label = ""                  # nome no log de arranque: "XTTS-v2" / "VoxCPM2"
    worker_script: Path | None = None
    python_setting = ""               # settings.XTTS_PYTHON / VOXCPM_PYTHON
    python_env_var = ""               # variável de ambiente equivalente
    python_candidates_setting = ""    # settings.XTTS_PYTHON_CANDIDATES / ...
    package_name = ""                 # pasta em site-packages que identifica o ambiente
    timeout_setting = ""              # settings.XTTS_TIMEOUT / VOXCPM_TIMEOUT
    timeout_default = 300             # valor se o settings não existir
    min_timeout = 300
    missing_hint = ""                 # mensagem quando não há worker disponível

    # ── política de voz (cada motor mantém a que já tinha) ───────────────────
    _banco_antes_do_narrador = False  # XTTS: narrador antes do banco
    _hashed_anchors = False           # aceita anchor_<cid>_<hash(descrição)>.wav
    _banco_verifica_ficheiro = False  # exige que o WAV do banco exista
    _desloca_pitch = False            # XTTS: pitch shift para quem não tem voz própria
    _preserva_wav_utilizador = False  # não trocar um WAV escolhido pelo utilizador
    nota_banco = ""                   # texto do detalhe no estado "voz do banco"

    def __init__(self, temp_dir: Path, log_fn=None, python_exe: str | None = None):
        super().__init__(temp_dir=temp_dir, log_fn=log_fn)
        self._client: WorkerClient | None = None
        self._python_exe = python_exe or getattr(settings, self.python_setting, "") or ""
        self._failed_pythons: set[str] = set()

    # ── capacidades ──────────────────────────────────────────────────────────
    def is_ready(self) -> bool:
        return self._client is not None

    @staticmethod
    def needs_base(characters: dict) -> bool:
        return False

    @staticmethod
    def needs_voicedesign(characters: dict) -> bool:
        return False

    async def load_base(self):
        return

    async def load_voicedesign(self):
        return

    def release_base(self):
        return

    def release_voicedesign(self):
        return

    def release(self):
        if self._client is not None:
            self._client.close()
            self._client = None

    # ── vozes ────────────────────────────────────────────────────────────────
    def _anchor_roots(self) -> list[Path]:
        # As âncoras vivem na pasta de trabalho da app, que pode não ser a
        # pasta de cache recebida (ex.: cache isolado por livro/teste).
        # Depois de uma exportação, as vozes são movidas para VOICES_DIR,
        # organizadas pelo namespace do livro.
        roots = [Path(self.temp_dir)]
        if Path(settings.TEMP_DIR) not in roots:
            roots.append(Path(settings.TEMP_DIR))
        voices = getattr(settings, "VOICES_DIR", None)
        if voices:
            namespace = getattr(self, "_namespace", "") or "default"
            for candidate in (Path(voices) / namespace, Path(voices)):
                if candidate not in roots:
                    roots.append(candidate)
        return roots

    @staticmethod
    def _e_ancora(path) -> bool:
        """True para um ficheiro com o nome das âncoras da app (com ou sem hash)."""
        name = Path(str(path or "")).name.lower()
        return name.startswith("anchor_") and name.endswith(".wav")

    def _own_anchor(self, character_id: str, descricao: str = "") -> str:
        """Âncora da personagem: `anchor_<cid>.wav`; nos motores com hash,
        também `anchor_<cid>_<hash(descrição atual)>.wav`."""
        cid = (character_id or "narrator").strip()
        nomes = [f"anchor_{cid}.wav"]
        if self._hashed_anchors:
            nomes.append(
                f"anchor_{cid}_{anchor_description_hash(descricao or '')}.wav")
        for root in self._anchor_roots():
            for nome in nomes:
                try:
                    path = root / nome
                    if path.is_file():
                        return str(path)
                except OSError:
                    continue
        return ""

    def _ancora_narrador(self) -> str:
        """Âncora do narrador: `anchor_narrator.wav` (e, com hash, `anchor_narrator_*.wav`)."""
        for root in self._anchor_roots():
            try:
                path = root / "anchor_narrator.wav"
                if path.is_file():
                    return str(path)
            except OSError:
                pass
            if self._hashed_anchors:
                try:
                    for path in sorted(root.glob("anchor_narrator_*.wav")):
                        if path.is_file():
                            return str(path)
                except OSError:
                    pass
        return ""

    def _banco_voz(self, character_id: str, descricao: str = "",
                   genero: str = "", voz_guardada: str = "",
                   manual: bool = False) -> dict | None:
        from tts import voice_bank

        if not voice_bank.disponivel():
            return None
        return voice_bank.escolher(
            character_id, descricao, genero,
            voz_guardada=voz_guardada, manual=manual,
        )

    def _ref_audio_preferido(self, ref_audio: str, character_id: str = "",
                             descricao: str = "") -> str:
        """WAV de `cdata["ref_audio"]` que deve mandar na escolha de voz.

        Por omissão (XTTS) não é usado: o motor re-deriva a voz do banco pela
        descrição. O VoxCPM2 usa-o (WAV do utilizador ou âncora atual).
        """
        return ""

    def _resolver_voz(self, character_id: str, descricao: str = "",
                      genero: str = "", voz_guardada: str = "",
                      manual: bool = False,
                      ref_audio: str = "") -> tuple[str, dict | None]:
        """(WAV de clonagem, entrada do banco ou None se a voz não veio do banco).

        Ordem base: WAV preferido (ver `_ref_audio_preferido`) → âncora
        própria → [banco →] narrador → [banco →] referência de sotaque.
        """
        ref = self._ref_audio_preferido(ref_audio, character_id, descricao)
        if ref:
            return ref, None
        own = self._own_anchor(character_id, descricao)
        if own:
            return own, None

        def _banco() -> tuple[str, dict | None]:
            entrada = self._banco_voz(character_id, descricao, genero,
                                      voz_guardada=voz_guardada, manual=manual)
            if entrada is None:
                return "", None
            caminho = str(entrada.get("caminho") or "")
            if self._banco_verifica_ficheiro and not (
                    caminho and Path(caminho).is_file()):
                return "", None
            return caminho, entrada

        if self._banco_antes_do_narrador:
            caminho, entrada = _banco()
            if caminho:
                return caminho, entrada

        narrator = self._ancora_narrador()
        if narrator:
            return narrator, None

        if not self._banco_antes_do_narrador:
            caminho, entrada = _banco()
            if caminho:
                return caminho, entrada

        # Referência de sotaque PT-PT (tts/pt_reference.py): sem âncoras no
        # disco nem banco, o motor clona-a. As personagens ficam com a mesma
        # referência deslocada em pitch pelo filho (XTTS), que é o caminho
        # já existente.
        from tts import pt_reference
        ref_pt = pt_reference.reference_path()
        if ref_pt is not None:
            return str(ref_pt), None
        return "", None

    def _voice_plan(self, character_id: str, descricao: str = "",
                    genero: str = "", voz_guardada: str = "",
                    manual: bool = False, ref_audio: str = "") -> tuple[str, bool]:
        """(WAV de clonagem, veio do banco de vozes).

        O `bool` diz se a voz veio do banco (nesse caso não se aplica
        deslocamento de pitch: a personagem tem a sua voz).
        """
        caminho, entrada = self._resolver_voz(
            character_id, descricao, genero,
            voz_guardada=voz_guardada, manual=manual, ref_audio=ref_audio,
        )
        return caminho, entrada is not None

    def _anchor_for(self, character_id: str, descricao: str = "",
                    genero: str = "") -> str:
        return self._voice_plan(character_id, descricao, genero)[0]

    def _deve_deslocar_pitch(self, cid: str, da_banco: bool = False,
                             descricao: str = "") -> bool:
        """True se a personagem recebe o deslocamento de pitch da voz do narrador.

        Só os motores com `_desloca_pitch` (XTTS) o fazem, e só para quem não
        tem âncora própria nem voz do banco. É a única decisão de pitch: o
        `_synth` do XTTS e o estado de voz usam-na.
        """
        if not self._desloca_pitch or da_banco:
            return False
        cid = (cid or "narrator").strip()
        if not cid or cid == "narrator":
            return False
        return not self._own_anchor(cid, descricao)

    async def ensure_anchor(self, cid: str, cdata: dict):
        self.copy_bank_anchor(cid, cdata)

    def copy_bank_anchor(self, cid: str, cdata: dict) -> bool:
        """Resolve o WAV a clonar (estes motores não geram âncoras).

        A «âncora» é a própria gravação (âncora existente, voz do banco,
        narrador ou referência PT-PT): aqui só se escreve o caminho em
        `cdata`. Sem modelo nem cópia de ficheiros, pode correr em paralelo.
        """
        if self._preserva_wav_utilizador:
            ref = str(cdata.get("ref_audio") or "")
            if ref and Path(ref).is_file() and not self._e_ancora(ref):
                # WAV escolhido pelo utilizador: a voz dele vale mais que o
                # banco e a descrição (como no Qwen). Não se substitui nem se
                # reescreve.
                return True

        descricao = str(cdata.get("description") or "")
        genero = str(cdata.get("gender") or "")
        path, entrada = self._resolver_voz(
            cid, descricao, genero,
            voz_guardada=str(cdata.get("bank_voice") or ""),
            manual=bool(cdata.get("bank_voice_manual")),
        )
        if path:
            cdata["ref_audio"] = path
            cdata["ref_text"] = ""
        if entrada is not None:
            cdata["bank_voice"] = entrada["id"]
            cdata["voice_source"] = "bank"
            # Voz clonada de uma gravação do banco: o painel passa a dizê-lo
            # (o modo «design» gravado de execuções antigas deixava a
            # personagem a parecer outra, no painel).
            cdata["voice_mode"] = "clone"
        return bool(path)

    def atribuir_vozes(self, characters: dict) -> int:
        """Dá a cada personagem a sua voz do banco (estes motores clonam, não geram).

        A UI chama isto antes de decidir o cache: a voz entra na chave do
        cache e uma voz nova tem de invalidar o áudio antigo.
        """
        from tts import voice_bank

        atribuidas = 0
        if voice_bank.disponivel() and isinstance(characters, dict):
            for cid, voz_id in voice_bank.atribuir_elenco(characters).items():
                cdata = characters.get(cid)
                if isinstance(cdata, dict) and cdata.get("bank_voice") != voz_id:
                    cdata["bank_voice"] = voz_id
                    atribuidas += 1
        return atribuidas

    async def prepare_anchors(self, characters: dict) -> int:
        """Atribui vozes do banco ao elenco (estes motores clonam, não geram âncoras)."""
        return self.atribuir_vozes(characters)

    # ── estado de voz ────────────────────────────────────────────────────────
    def _voice_status_especial(self, cid: str, cdata: dict, motor: str) -> dict | None:
        """Estados que só alguns motores distinguem (ex.: VoxCPM2: WAV do
        utilizador e âncora obsoleta). Por omissão não há estado especial."""
        return None

    def _entrada_banco(self, cid: str, cdata: dict) -> dict | None:
        from tts import voice_bank

        entrada = voice_bank.entrada_por_id(str(cdata.get("bank_voice") or ""))
        if entrada is None and voice_bank.disponivel():
            entrada = voice_bank.escolher(
                cid, str(cdata.get("description") or ""),
                str(cdata.get("gender") or ""),
            )
        return entrada

    def voice_status(self, cid: str, cdata: dict) -> dict:
        """Estado da voz no painel: âncora, voz do banco, sotaque ou narrador.

        Estes motores não geram âncoras (clonam as que existem), por isso o
        estado é sobre ficheiros e vozes do banco. O VoxCPM2 acrescenta
        «escolhida» (WAV do utilizador) e «obsoleta» (âncora de outra
        descrição) via `_voice_status_especial`.
        """
        from tts import pt_reference, voice_bank
        from tts.engines import engine_label

        cdata = cdata if isinstance(cdata, dict) else {}
        motor = engine_label(self.engine_id)
        descricao = str(cdata.get("description") or "")

        especial = self._voice_status_especial(cid, cdata, motor)
        if especial is not None:
            return especial

        own = self._own_anchor(cid, descricao)
        if own:
            return {
                "state": "pronta",
                "label": "✅ âncora PT-PT",
                "color": "#2ecc71",
                "detail": f"Clonagem {self.clone_label} a partir de {Path(own).name} ({motor}).",
            }
        # Banco de vozes PT-PT: a personagem tem uma gravação própria (género
        # e idade), pelo que não leva o deslocamento de pitch da voz do
        # narrador.
        entrada_banco = self._entrada_banco(cid, cdata)
        if entrada_banco is not None:
            return {
                "state": "pronta",
                "label": "🎙️ voz do banco",
                "color": "#2ecc71",
                "detail": (
                    f"{voice_bank.descricao_da_voz(entrada_banco)} ({motor}) — "
                    f"clonagem {self.clone_label} da gravação, {self.nota_banco}."
                ),
            }
        # Referência de sotaque PT-PT instalada: há voz, mesmo sem âncoras no
        # disco — o narrador clona-a tal e qual, as personagens com pitch
        # deslocado (XTTS). Sem isto o painel dizia "por criar" a uma voz que
        # já funciona.
        ref_pt = pt_reference.reference_path()
        if ref_pt is not None:
            detalhe = (f"Clonagem {self.clone_label} da referência PT-PT "
                       f"({ref_pt.name}), ")
            semitons = 0.0
            if (self._deve_deslocar_pitch(cid, descricao=descricao)
                    and (cid or "").strip().lower() not in ("narrator", "narrador")):
                semitons = pt_reference.character_shift(
                    cid, descricao, str(cdata.get("gender") or ""),
                )
            detalhe += (f"deslocada {semitons:+.1f} semitons." if semitons
                        else "voz tal e qual.")
            return {
                "state": "pronta",
                "label": "🇵🇹 sotaque PT-PT",
                "color": "#2ecc71",
                "detail": detalhe,
            }
        if self._anchor_for(cid, descricao, str(cdata.get("gender") or "")):
            if self._desloca_pitch:
                detalhe = (
                    "Sem âncora própria: clona a voz do narrador com "
                    "deslocamento de pitch. Gera alguns capítulos com o Qwen "
                    "para criar âncoras por personagem."
                )
            else:
                detalhe = (
                    "Sem voz própria: clona a voz do narrador. Gera alguns "
                    "capítulos com o Qwen para criar âncoras ou usa o banco."
                )
            return {
                "state": "narrador",
                "label": "🎭 voz do narrador",
                "color": "#f39c12",
                "detail": detalhe,
            }
        if self._desloca_pitch:
            detalhe = (
                "Não há âncoras PT-PT no disco: o XTTS não as gera, só as "
                "clona. Gera primeiro com o Qwen3-TTS."
            )
        else:
            detalhe = (
                "Não há âncoras PT-PT nem voz do banco: o VoxCPM2 não gera "
                "vozes, só clona. Gera primeiro com o Qwen3-TTS."
            )
        return {
            "state": "por_criar",
            "label": "🌱 por criar",
            "color": "#f39c12",
            "detail": detalhe,
        }

    # ── síntese (comum) ──────────────────────────────────────────────────────
    def _cache_meta(self, character_id: str, voice_description: str, gender: str,
                    bank_voice: str, bank_voice_manual: bool, ref_audio: str,
                    emotion: str) -> dict:
        """Campos específicos do motor no sidecar do cache (ver `_write_cache_meta`)."""
        raise NotImplementedError

    def clone_with_emotion(self, text: str, ref_audio: str | None,
                           emotion: str, pace: float, out_path: str,
                           ref_text: str = "",
                           voice_description: str = "",
                           cache_key: str | None = None,
                           character_id: str = "",
                           tts_voice: str = "",
                           gender: str = "",
                           bank_voice: str = "",
                           bank_voice_manual: bool = False,
                           **_) -> bool:
        """Sintetiza um segmento com a voz de clonagem do motor.

        Interface comum dos motores (o pipeline chama `clone_with_emotion`);
        o `_synth` do filho faz o trabalho e o `_cache_meta` do filho grava o
        que é específico do motor no sidecar do cache.
        """
        ok = self._synth(
            text, out_path, character_id, emotion, pace,
            description=voice_description, gender=gender,
            bank_voice=bank_voice, bank_voice_manual=bank_voice_manual,
            ref_audio=str(ref_audio or ""),
        )
        if ok:
            self._write_cache_meta(
                out_path, text, cache_key or "",
                self._cache_meta(
                    character_id, voice_description, gender,
                    bank_voice, bank_voice_manual,
                    str(ref_audio or ""), emotion,
                ),
            )
        return ok

    def generate_design(self, text: str, description: str, emotion: str,
                        out_path: str, pace: float = 1.0,
                        cache_key: str | None = None,
                        gender: str = "") -> bool:
        return self.clone_with_emotion(text, None, emotion, pace, out_path,
                                       voice_description=description,
                                       cache_key=cache_key, gender=gender,
                                       character_id="narrator")

    # ── worker ───────────────────────────────────────────────────────────────
    def _candidate_pythons(self) -> list[str]:
        candidates = []
        if self._python_exe:
            candidates.append(self._python_exe)
        env_override = os.environ.get(self.python_env_var, "").strip()
        if env_override:
            candidates.append(env_override)
        candidates.append(sys.executable)
        candidates.extend(getattr(settings, self.python_candidates_setting, []) or [])
        seen, ordered = set(), []
        for path in candidates:
            if not path:
                continue
            key = str(Path(path)).lower()
            if key in seen or key in self._failed_pythons:
                continue
            if Path(path).exists():
                seen.add(key)
                ordered.append(str(path))
        # Tentar primeiro os ambientes que já têm o pacote instalado: evita
        # arrancar (e falhar) no interpretador da app, que não o tem.
        ordered.sort(key=lambda p: 0 if self._has_package(p) else 1)
        return ordered

    def _has_package(self, python_exe: str) -> bool:
        exe = Path(python_exe)
        roots = [exe.parent, exe.parent.parent]
        pacote = self.package_name
        for r in roots:
            if (r / "Lib" / "site-packages" / pacote).is_dir():
                return True
            try:
                if any(r.glob(f"lib/python*/site-packages/{pacote}")):
                    return True
            except OSError:
                pass
        return False

    def _worker_env(self) -> dict:
        return {}

    def _ensure_client(self) -> WorkerClient:
        if self._client is not None:
            return self._client
        errors = []
        timeout = max(int(getattr(settings, self.timeout_setting, self.timeout_default)),
                      self.min_timeout)
        for python in self._candidate_pythons():
            client = WorkerClient(
                python, self.worker_script, log_fn=self.log,
                env_extra=self._worker_env(),
            )
            try:
                client.start(timeout=timeout)
            except Exception as exc:
                errors.append(f"{python}: {exc}")
                try:
                    client.close()
                except Exception:
                    pass
                self._failed_pythons.add(str(Path(python)).lower())
                continue
            self._client = client
            self.log(f"✅ {self.ready_label} pronto ({python}).")
            return client
        detail = "\n".join(errors[-2:]) or "nenhum interpretador candidato encontrado"
        raise WorkerError(f"{self.missing_hint}{detail}")
