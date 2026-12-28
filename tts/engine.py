# ─── Motor TTS: Qwen3-TTS Base (clonagem) + VoiceDesign (síntese) ─────────────
# Melhorias v7.4:
# • Validação de qualidade de áudio (RMS, ZCR, silêncio, duração)
# • Retry automático com temperature escalante
# • Carregamento seletivo de modelos (só carrega o necessary)
# • Cache de segmentos: reutiliza WAVs já gerados em runs anteriores (verificação rápida)
import os
import subprocess
import re
import shutil
import asyncio
import hashlib
import importlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
# O torch só é preciso para carregar o modelo (~2,4 s de import). Fica para
# `_load_model_sync()`: abrir a app não paga esse custo, e a primeira síntese
# já ia carregar o modelo de qualquer forma.

from config import settings
from config.settings import (
    QWEN3_MODEL_BASE, QWEN3_MODEL_VOICEDESIGN,
    ANCHOR_TEXT,
    TTS_MAX_RETRIES,
    ANCHOR_TIMEOUT, ANCHOR_MAX_NEW_TOKENS,
    TTS_MAX_NEW_TOKENS, TTS_BASE_TEMPERATURE,
    TTS_PACE_MIN, TTS_PACE_MAX,
    VOICES_DIR
)
from core.pt_pt import PT_PT_TEXT_VERSION, to_pt_pt
from core.voice_profile import character_uses_clone
from core.subprocess_utils import no_window_kwargs
from tts import pt_reference, voice_bank, voice_guard
from tts.audio_validator import (
    QUALITY_REJECTED, QUALITY_VALIDATED, QUALITY_WARNING,
    classify_failed_audio, quality_status_from_meta, validate_audio,
)
from tts.vram_manager import release_model, log_vram

logger = logging.getLogger(__name__)

# Repetições extra quando o áudio saiu com outro falante (ver tts/voice_guard.py).
# Não contam para o limite de tentativas normais: a voz errada não é um erro de
# leitura, é um falante diferente, e repetir com a mesma temperatura repõe-na.
TENTATIVAS_VOZ_MAX = 2

# Geração em lotes por personagem (Qwen3-TTS). Um lote é uma chamada ao
# modelo com os textos da mesma voz; o pós-processamento (validação, F0,
# velocidade, sidecar) continua por segmento. Os limites evitam sequências
# gigantes e picos de VRAM: 4 segmentos ou ~4000 caracteres por chamada.
BATCH_MAX_SEGMENTS = 4
BATCH_MAX_CHARS = 4000

# ─── Âncoras de voz ──────────────────────────────────────────────────────────
# Nome das âncoras geradas pela app: anchor_<cid>_<hash da descrição>.wav.
# O hash no nome é o que permite saber se a âncora ainda corresponde à
# descrição de voz atual: se a descrição for editada (ou normalizada, como a
# passagem das vozes para PT-PT), a âncora antiga deixou de representar a voz
# pedida e tem de ser substituída.
_ANCHOR_NAME_RE = re.compile(r"^anchor_(?P<cid>.+)_(?P<hash>[0-9a-f]{8})\.wav$")


def anchor_description_hash(description: str) -> str:
    """Hash curto da descrição de voz usado no nome das âncoras."""
    return hashlib.sha1(
        (description or "").encode("utf-8", "ignore")
    ).hexdigest()[:8]


def anchor_name_hash(path) -> str:
    """Hash da descrição gravado no nome de uma âncora ("" se não for âncora)."""
    match = _ANCHOR_NAME_RE.match(Path(str(path or "")).name)
    return match.group("hash") if match else ""


def anchor_name_character(path) -> str:
    """ID da personagem gravado no nome de uma âncora ("" se não for âncora)."""
    match = _ANCHOR_NAME_RE.match(Path(str(path or "")).name)
    return match.group("cid") if match else ""


def is_anchor_filename(path) -> bool:
    """True se o caminho tem o nome de uma âncora gerada pela app."""
    return bool(anchor_name_hash(path))


def quarantine_anchor_file(path) -> str:
    """Tira de circulação uma âncora obsoleta, guardando-a em ``obsoletas/``.

    A âncora é um artefacto gerado pela app (não um ficheiro do utilizador),
    mas em vez de ser apagada fica de fora: deixa de alimentar a voz antiga e
    continua recuperável à mão, se o utilizador preferir essa voz.
    Devolve o caminho final, ou "" se não moveu nada.
    """
    source = Path(str(path or ""))
    if not source.is_file():
        return ""
    destination = source.parent / "obsoletas" / source.name
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        source.replace(destination)
        return str(destination)
    except OSError as exc:
        logger.warning(
            "Não foi possível guardar a âncora obsoleta %s: %s", source, exc
        )
        return ""


class TTSEngine:
    """Gere o carregamento lazy dos modelos Qwen3-TTS e a síntese de áudio."""

    engine_id = "qwen3"
    cache_tag = "qwen3"
    supports_voice_design = True
    # Geração em lotes por personagem (ver clone_batch_with_emotion /
    # generate_design_batch). Motores que escolhem a voz dentro do próprio
    # motor (XTTS, VoxCPM2, Kokoro) põem isto a False.
    supports_batch = True
    # WAVs antigos sem sidecar vieram do Qwen (o único motor que existia).
    # Motores novos desativam isto: ver is_segment_cached().
    accepts_legacy_cache = True

    # Limites da geração em lotes (ver clone_batch_with_emotion /
    # generate_design_batch).
    batch_max_segments = BATCH_MAX_SEGMENTS
    batch_max_chars = BATCH_MAX_CHARS

    def is_ready(self) -> bool:
        """True quando o motor já pode sintetizar (modelo carregado, worker vivo)."""
        return self.model_base is not None or self.model_design is not None

    def release(self):
        """Liberta recursos do motor (modelos em VRAM, processos filhos)."""
        self.release_base()
        self.release_voicedesign()

    def __init__(
        self, temp_dir: Path, log_fn=None
    ):
        self.temp_dir    = temp_dir
        self.log         = log_fn or logger.info
        self.model_base   = None   # Base  — clonagem de voz (ICL / x-vector)
        self.model_design = None   # VoiceDesign — síntese por descrição
        # Prompt de clonagem por personagem/referência: criado uma vez com
        # create_voice_clone_prompt e reutilizado nos segmentos seguintes.
        self._clone_prompts = {}

        # Cache por livro. O diretório plano histórico é "adotado" pelo primeiro
        # livro que correr depois desta versão (para não perder 4,7 GB de WAVs já
        # gerados); os livros seguintes usam temp_audio_chunks/book_<hash>/.
        self._namespace = "default"
        self._cache_dir = self.temp_dir

        # Verificar se ffmpeg está disponível
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True, **no_window_kwargs())
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.log("⚠️ FFmpeg não encontrado. Algumas funcionalidades podem não funcionar.")

    # ═══════════════════════════════════════════════════════════════════════════
    # Carregamento / Libertação de Modelos
    # ═══════════════════════════════════════════════════════════════════════════

    def _load_model_sync(self, model_id: str, label: str):
        import torch

        try:
            qwen_tts_mod = importlib.import_module('qwen_tts')
            Qwen3TTSModel = getattr(qwen_tts_mod, 'Qwen3TTSModel')
        except ImportError as e:
            raise ImportError(
                "Módulo 'qwen_tts' não encontrado. Instale 'qwen-tts' "
                "ou use o ambiente de execução correto."
            ) from e

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        dtype  = torch.bfloat16 if device == 'cuda' else torch.float32
        attn   = 'sdpa' if device == 'cuda' else 'eager'
        self.log(f'   {label} -> {device.upper()} | attn={attn}')
        return Qwen3TTSModel.from_pretrained(
            model_id, device_map=device, dtype=dtype, attn_implementation=attn,
        )

    async def load_base(self):
        if self.model_base is not None:
            return
        log_vram(self.log)
        self.log(f'🤖 A carregar Base (clonagem) -- {QWEN3_MODEL_BASE} ...')
        self.model_base = await asyncio.to_thread(
            self._load_model_sync, QWEN3_MODEL_BASE, 'Base'
        )
        if hasattr(self, "_clone_prompts"):
            self._clone_prompts.clear()
        log_vram(self.log)
        self.log('✅ Modelo Base carregado.')

    async def load_voicedesign(self):
        if self.model_design is not None:
            return
        log_vram(self.log)
        self.log(f'🤖 A carregar VoiceDesign -- {QWEN3_MODEL_VOICEDESIGN} ...')
        self.model_design = await asyncio.to_thread(
            self._load_model_sync, QWEN3_MODEL_VOICEDESIGN, 'VoiceDesign'
        )
        log_vram(self.log)
        self.log('✅ Modelo VoiceDesign carregado.')

    def release_base(self):
        # Os prompts de clonagem pertencem ao modelo Base; saem com ele.
        cache = getattr(self, "_clone_prompts", None)
        if cache:
            cache.clear()
        release_model("model_base", self, self.log)

    def release_voicedesign(self):
        release_model("model_design", self, self.log)

    # ═══════════════════════════════════════════════════════════════════════════
    # Carregamento Seletivo (análise dos segmentos)
    # ═══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def needs_base(characters: dict) -> bool:
        """True se alguma personagem vai ser sintetizada por clonagem.

        A pergunta é o MODO pedido (``voice_mode``), não a existência de um
        WAV: uma personagem em «design» pode ter uma âncora guardada e mesmo
        assim não a usar — carregar o Base por causa dela era carregar 3,4 GB
        para nada.
        """
        return any(
            character_uses_clone(c) for c in (characters or {}).values()
            if isinstance(c, dict)
        )

    @staticmethod
    def needs_voicedesign(characters: dict) -> bool:
        """True se alguma personagem vai ser sintetizada por descrição."""
        return any(
            not character_uses_clone(c) for c in (characters or {}).values()
            if isinstance(c, dict)
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # Cache de Segmentos (VERIFICAÇÃO RÁPIDA)
    # ═══════════════════════════════════════════════════════════════════════════

    CACHE_OWNER_FILE = "cache_owner.json"

    @property
    def cache_dir(self) -> Path:
        return self._cache_dir

    def _legacy_cache_matches(self, sample_texts) -> bool:
        """
        Confirma se o cache plano histórico pertence ao livro atual, usando
        os textos guardados no antigo segment_metadata.json. Sem essa prova
        (ficheiro ausente ou poucas amostras), devolve True para preservar o
        comportamento de adoção.
        """
        if not sample_texts:
            return True
        meta_file = self.temp_dir / "segment_metadata.json"
        if not meta_file.exists():
            return True
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            return True

        checked = matched = 0
        for key, entry in list(data.items())[:60]:
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            if idx >= len(sample_texts) or not isinstance(entry, dict):
                continue
            meta_text = str(entry.get("text", "")).rstrip(".").strip()
            current = (sample_texts[idx] or "").strip()
            if not meta_text or not current:
                continue
            checked += 1
            if meta_text[:80] in current:
                matched += 1

        if checked < 3:
            return True
        return (matched / checked) >= 0.6

    def set_book_namespace(self, namespace: str, sample_texts=None) -> Path:
        """
        Isola o cache de áudio por livro.

        BUG CORRIGIDO: o cache era apenas temp_audio_chunks/seg_00000.wav,
        global e sem qualquer noção de livro ou de texto. Gerar um segundo
        livro reutilizava os WAVs do primeiro em todos os índices iguais
        (vozes e conteúdo errados), e reanalisar o mesmo livro com outro texto
        também reaproveitava áudio antigo. Agora cada livro tem um namespace:
        o cache histórico só é adotado se os textos do antigo
        segment_metadata.json corresponderem ao livro atual; caso contrário
        (ou para livros seguintes) usa-se book_<namespace>/.
        """
        safe = re.sub(r'[^A-Za-z0-9_-]', '', str(namespace or ""))[:40]
        if not safe:
            safe = "default"

        owner_file = self.temp_dir / self.CACHE_OWNER_FILE
        owner = {}
        if owner_file.exists():
            try:
                owner = json.loads(owner_file.read_text(encoding="utf-8"))
            except Exception:
                owner = {}

        if not owner and self._legacy_cache_matches(sample_texts):
            self._cache_dir = self.temp_dir
            try:
                owner_file.write_text(
                    json.dumps({"namespace": safe,
                                "created_at": datetime.now().isoformat()},
                               ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError as e:
                logger.warning(f"Não foi possível gravar {owner_file}: {e}")
            self.log(f"🗂️ Cache de áudio associado ao livro atual: {self.temp_dir.name}/")
        elif owner.get("namespace") == safe:
            self._cache_dir = self.temp_dir
        else:
            self._cache_dir = self.temp_dir / f"book_{safe}"
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self.log(f"🗂️ Cache deste livro: {self._cache_dir.name}/")

        self._namespace = safe
        return self._cache_dir

    def segment_cache_path(self, seg_index: int) -> Path:
        return self._cache_dir / f"seg_{seg_index:05d}.wav"

    def _fingerprint(self, text: str, voice_key: str = "") -> str:
        """Chave do cache de um segmento: texto lido, voz e sotaque.

        O texto entra JÁ convertido para PT-PT (é esse que o motor lê) e a
        versão do conversor entra na chave, para que mudar uma regra em
        `core/pt_pt.py` invalide o áudio antigo em vez de o reaproveitar. O
        mesmo para a referência de sotaque PT-PT: trocar de referência tem de
        obrigar a regerar, senão continuaria a ouvir-se a voz antiga.
        """
        if getattr(settings, "TTS_PT_PT_TEXT", False):
            text = to_pt_pt(text or "")
        h = hashlib.sha256()
        h.update((voice_key or "").encode("utf-8", "ignore"))
        h.update(b"\x00")
        h.update((text or "").encode("utf-8", "ignore"))
        if getattr(settings, "TTS_PT_PT_TEXT", False):
            h.update(f"\x00ptpt{PT_PT_TEXT_VERSION}".encode("utf-8"))
        ref_pt = pt_reference.reference_path()
        if ref_pt is not None:
            h.update(
                f"\x00refpt|{ref_pt.name}|{int(ref_pt.stat().st_mtime)}"
                .encode("utf-8")
            )
        return h.hexdigest()[:16]

    def _meta_path(self, wav_path) -> Path:
        return Path(wav_path).with_suffix(".meta.json")

    def _write_cache_meta(self, wav_path, text: str, voice_key: str = "",
                          extra: Optional[dict] = None):
        """Sidecar por segmento: permite invalidar cache quando texto/voz mudam."""
        data = {
            "fingerprint": self._fingerprint(text, voice_key),
            "voice_key": (voice_key or "")[:300],
            "text_chars": len(text or ""),
            "namespace": self._namespace,
            "generated_at": datetime.now().isoformat(),
        }
        if extra:
            data.update(extra)
        try:
            self._meta_path(wav_path).write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as e:
            logger.debug(f"Falha ao gravar meta de cache: {e}")

    def referencia_f0(self, ref_audio: str) -> float:
        """F0 mediana da referência de voz, com cache por ficheiro.

        A referência é lida uma vez por ficheiro (mtime+tamanho): medir a altura
        de um WAV de 15 s em cada segmento seria trabalho repetido milhares de
        vezes para o mesmo resultado.
        """
        if not ref_audio:
            return 0.0
        try:
            stat = Path(ref_audio).stat()
        except OSError:
            return 0.0
        chave = (str(ref_audio), stat.st_mtime_ns, stat.st_size)
        cache = getattr(self, "_f0_referencias", None)
        if cache is None:
            cache = self._f0_referencias = {}
        if chave not in cache:
            cache[chave] = voice_guard.f0_do_ficheiro(ref_audio)
        return cache[chave]

    def _voz_confere_com_referencia(self, out_path: str,
                                    ref_audio: str) -> tuple[bool, str]:
        """A voz gerada está na zona de altura da referência?

        Devolve ``(ok, nota)``; `nota` explica o desvio para o log e para o
        sidecar, e é vazia quando confere. Sem referência mensurável (WAV
        ilegível, silêncio) não se rejeita nada.
        """
        f0_ref = self.referencia_f0(ref_audio)
        if not f0_ref:
            return True, ""
        f0_saida = voice_guard.f0_do_ficheiro(out_path)
        if voice_guard.registo_compativel(f0_saida, f0_ref):
            return True, ""
        return False, voice_guard.descrever(f0_saida, f0_ref)

    def is_segment_cached(self, seg_index: int, text: str = "",
                          voice_key: str = "") -> bool:
        """
        True se o WAV existe e (quando há sidecar) corresponde ao texto/voz atuais.
        Ficheiros sem sidecar são cache antigo: aceites uma vez para não forçar
        a regeneração de milhares de segmentos já produzidos.
        """
        path = self.segment_cache_path(seg_index)
        if not path.exists():
            return False
        if path.stat().st_size <= 1024:
            path.unlink(missing_ok=True)
            self._meta_path(path).unlink(missing_ok=True)
            return False

        meta_path = self._meta_path(path)
        if not meta_path.exists():
            # Sem sidecar não há prova de que voz/motor/texto sejam os atuais.
            # O Qwen aceita (cache histórico), mas Kokoro/XTTS não podem
            # reaproveitar áudio sintetizado por outro motor.
            return self.accepts_legacy_cache
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        # Um WAV rejeitado na validação nunca é cache válido, mesmo que tenha
        # sobrevivido a uma falha entre a gravação do sidecar e o unlink.
        if str(meta.get("quality_status") or "").lower() == QUALITY_REJECTED:
            path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            return False
        return meta.get("fingerprint") == self._fingerprint(text, voice_key)

    def save_segment_metadata(self, seg_index: int, text: str, audio_path: str,
                              success: bool = True, details: str = ""):
        """
        Atualiza o sidecar do segmento (sem reescrever um JSON global).

        A versão anterior guardava tudo em segment_metadata.json e reescrevia o
        ficheiro inteiro por cada segmento (O(n²) de I/O em livros com milhares
        de segmentos). Além disso era chamada com argumentos trocados pela UI
        (emotion em vez de audio_path), corrompendo os metadados.
        """
        meta_path = self._meta_path(audio_path)
        data = {}
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        data.update({
            "audio_path": str(audio_path),
            "success": bool(success),
            "details": details,
            "saved_at": datetime.now().isoformat(),
        })
        try:
            meta_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError as e:
            logger.debug(f"Falha ao gravar metadados do segmento: {e}")

    def segment_quality(self, seg_index: int) -> dict:
        """Estado de validação do segmento gravado no sidecar.

        Devolve ``{"status": "validated"|"warning"|"rejected"|"unknown",
        "reasons": [...]}``. Um WAV em cache não é automaticamente «validado»:
        só o é quando o sidecar o diz; sidecars antigos com ``validation`` ou
        ``voice_check`` ficam como aviso e os restantes como desconhecidos.
        """
        meta_path = self._meta_path(self.segment_cache_path(seg_index))
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {"status": "unknown", "reasons": []}
        status, reasons = quality_status_from_meta(meta)
        return {"status": status or "unknown", "reasons": reasons}

    def _finalize_failed_validation(self, out_path: str, text: str,
                                    voice_key: str, quality,
                                    mode: str, emotion: str,
                                    pace: float) -> bool:
        """Decide o destino de um WAV que falhou a validação.

        Aviso: só uma falha ligeira de duração com o resto do áudio saudável.
        Nesse caso o ficheiro fica em cache marcado como ``warning``. Nos
        restantes casos (silêncio, ruído, clipping, ilegível, duração muito
        curta) o WAV é apagado e o sidecar fica com ``rejected`` para o
        relatório de exportação explicar a falha.
        """
        status, validation_reason = classify_failed_audio(out_path, quality)
        meta = {"mode": mode, "emotion": emotion}
        if status == QUALITY_WARNING and Path(out_path).exists():
            self.log(
                f"   ⚠️ Validação falhou ({validation_reason}), "
                "mas o áudio é utilizável com aviso — aceite e marcado."
            )
            self._apply_pace(out_path, pace)
            meta.update({"validation": validation_reason,
                         "quality_status": QUALITY_WARNING})
            self._write_cache_meta(out_path, text, voice_key, meta)
            return True
        self.log(f"   ❌ Áudio rejeitado na validação ({validation_reason}).")
        meta.update({"validation": validation_reason,
                     "quality_status": QUALITY_REJECTED})
        self._write_cache_meta(out_path, text, voice_key, meta)
        Path(out_path).unlink(missing_ok=True)
        return False

    # ═══════════════════════════════════════════════════════════════════════════
    # Âncoras PT-PT
    # ═══════════════════════════════════════════════════════════════════════════

    def _generate_anchor_sync(self, cid: str, instruct: str,
                               anchor_path: str, cdata: dict) -> bool:
        """
        Gera âncora com retry interno + validação de qualidade.
        SEM ThreadPoolExecutor interno — o timeout é gerido pelo asyncio.wait_for
        em ensure_anchor, evitando conflito entre dois timeouts.
        """
        BASE_TEMP = TTS_BASE_TEMPERATURE   # usa constante do settings (0.15)
        TEMP_STEP = 0.04

        # A voz tem de cair na faixa do género e da idade pedidos. O VoiceDesign
        # não obedece de forma fiável: com a MESMA descrição ("Voz neutra, tom
        # neutro") saíram âncoras de 85 Hz e de 217 Hz, e um homem a 217 Hz soa
        # a mulher/criança. Aqui a tentativa fora da faixa é rejeitada (e a
        # tentativa seguinte parte com outra temperatura); se nenhuma cair
        # dentro, fica a mais próxima, corrigida até SEMITONS_MAX semitons —
        # uma voz corrigida é melhor do que nenhuma, porque sem âncora a
        # personagem muda de voz a cada segmento.
        from tts import f0_calibration as f0cal

        _genero, _idade = f0cal.genero_e_idade(cdata)
        _faixa = f0cal.faixa_f0(_genero, _idade)
        melhor: dict | None = None          # melhor candidato fora da faixa
        candidato = Path(str(anchor_path)).with_name(
            f"{Path(str(anchor_path)).stem}_cand.wav"
        )

        for attempt in range(1, TTS_MAX_RETRIES + 1):
            temp  = min(BASE_TEMP + (attempt - 1) * TEMP_STEP, 0.32)
            top_p = 0.80 if temp <= 0.20 else max(0.65, 0.80 - (attempt - 1) * 0.04)

            try:
                self.log(f"   ⚓ Âncora {cid} tentativa {attempt}/{TTS_MAX_RETRIES} "
                         f"(temp={temp:.2f}, top_p={top_p:.2f})...")

                wavs, sr = self.model_design.generate_voice_design(
                    text=ANCHOR_TEXT,
                    instruct=instruct,
                    language="portuguese",
                    temperature=temp,
                    top_p=top_p,
                    max_new_tokens=ANCHOR_MAX_NEW_TOKENS,  # 260 tokens ≈ 11s
                )

                if not self._write_audio(wavs, sr, anchor_path):
                    self.log(f"   ⚠️ [{attempt}] _write_audio falhou.")
                    continue

                q = validate_audio(anchor_path, ANCHOR_TEXT)

                # ── ADICIONAR LIMITE DE 390KB SÓ PARA ÂNCORAS AQUI ──
                if q.ok and Path(anchor_path).stat().st_size > 390 * 1024:
                    self.log(f"   ⚠️ [{attempt}] Âncora gerada é demasiado grande (>390KB). A rejeitar...")
                    Path(anchor_path).unlink(missing_ok=True)
                    continue # Vai para a próxima tentativa       

                f0 = 0.0
                if q.ok:
                    try:
                        f0 = f0cal.f0_do_ficheiro(anchor_path)
                    except Exception:
                        f0 = 0.0
                    if _faixa and not f0cal.f0_em_faixa(f0, _faixa):
                        desvio = f0cal.desvio_da_faixa(f0, _faixa)
                        self.log(
                            f"   ⚠️ [{attempt}] Voz fora da faixa "
                            f"({_genero or '?'} {_idade or '?'} anos: "
                            f"{f0:.0f} Hz, esperado {_faixa[0]:.0f}-{_faixa[1]:.0f} Hz)"
                            f" — a tentar outra voz."
                        )
                        # Guarda a tentativa mais próxima da faixa: é ela que
                        # fica se todas falharem.
                        if melhor is None or abs(desvio) < abs(melhor["desvio"]):
                            try:
                                os.replace(anchor_path, candidato)
                            except OSError as exc:
                                self.log(f"   ⚠️ Candidato descartado: {exc}")
                            else:
                                melhor = {"desvio": desvio, "f0": f0}
                        else:
                            Path(anchor_path).unlink(missing_ok=True)
                        continue

                if q.ok:
                    self.log(f"   ✅ Âncora OK [{cid}]: dur={q.duration:.1f}s "
                             f"rms={q.rms:.4f} zcr={q.zcr:.4f}"
                             + (f" f0={f0:.0f}Hz" if f0 else ""))
                    # A tentativa aceite é a voz da personagem: o candidato
                    # de uma tentativa anterior já não serve para nada.
                    candidato.unlink(missing_ok=True)
                    cdata["ref_audio"] = anchor_path
                    cdata["ref_text"]  = ANCHOR_TEXT
                    return True
                else:
                    self.log(f"   ⚠️ [{attempt}] Âncora inválida: {q.reason} "
                             f"(rms={q.rms:.4f}, zcr={q.zcr:.4f}, dur={q.duration:.2f}s)")
                    Path(anchor_path).unlink(missing_ok=True)

            except Exception as e:
                self.log(f"   ❌ [{attempt}] Excepção: {e}")

        if melhor is not None and candidato.is_file():
            # Nenhuma tentativa caiu na faixa: fica a mais próxima, aproximada
            # até ao limite em que ainda é a mesma pessoa (SEMITONS_MAX).
            semitons = max(-f0cal.SEMITONS_MAX,
                           min(f0cal.SEMITONS_MAX, melhor["desvio"]))
            if abs(semitons) >= f0cal.SEMITONS_MIN and f0cal.deslocar_ficheiro(
                candidato, anchor_path, semitons
            ):
                self.log(
                    f"   ⚠️ Âncora {cid}: {melhor['f0']:.0f} Hz fora da faixa "
                    f"({_faixa[0]:.0f}-{_faixa[1]:.0f} Hz) em todas as "
                    f"tentativas — corrigida em {semitons:+.1f} semitons."
                )
            else:
                try:
                    os.replace(candidato, anchor_path)
                    self.log(
                        f"   ⚠️ Âncora {cid}: voz fora da faixa pedida "
                        f"({melhor['f0']:.0f} Hz); fica a melhor tentativa."
                    )
                except OSError as exc:
                    self.log(f"   ❌ Âncora {cid}: candidato ilegível: {exc}")
                    candidato.unlink(missing_ok=True)
                    return False
            candidato.unlink(missing_ok=True)
            if Path(str(anchor_path)).is_file() and Path(anchor_path).stat().st_size > 1024:
                cdata["ref_audio"] = anchor_path
                cdata["ref_text"] = ANCHOR_TEXT
                return True

        self.log(f"   ❌ Âncora {cid} falhou após {TTS_MAX_RETRIES} tentativas.")
        candidato.unlink(missing_ok=True)
        return False


    def _anchor_path(self, cid: str, description: str) -> Path:
        """
        Âncora por personagem E por descrição de voz.

        BUG CORRIGIDO: o nome era anchor_<cid>.wav, sem qualquer relação com a
        descrição. Se o utilizador editava a voz no painel (ex.: mudar idade/
        tom), a âncora antiga era reutilizada e a voz nova nunca era aplicada.
        Incluir um hash curto da descrição faz a âncora ser regenerada quando
        (e só quando) a voz pedida muda.
        """
        return self._cache_dir / (
            f"anchor_{cid}_{anchor_description_hash(description)}.wav"
        )

    def is_anchor_stale(self, cdata: dict) -> bool:
        """True se a âncora apontada por `cdata` foi gerada para OUTRA descrição.

        Só se aplica a âncoras geradas pela app (anchor_<cid>_<hash>.wav). Um
        WAV escolhido pelo utilizador nunca é considerado desatualizado: a
        escolha dele vale mais do que a descrição.
        """
        cdata = cdata if isinstance(cdata, dict) else {}
        ref = str(cdata.get("ref_audio") or "")
        if not ref:
            return False
        match = _ANCHOR_NAME_RE.match(Path(ref).name)
        if not match:
            return False
        current = anchor_description_hash(str(cdata.get("description") or ""))
        return match.group("hash") != current

    def discard_stale_anchor(self, cid: str, cdata: dict) -> list[str]:
        """Larga a âncora que já não corresponde à descrição atual.

        Devolve os caminhos tratados. Só toca em ficheiros com o nome das
        âncoras da app (`anchor_<cid>_<hash>.wav`) — nunca num WAV escolhido
        pelo utilizador — e nunca na âncora da descrição atual. A cópia do
        cache temporário é apagada; a cópia persistente em `voices/<livro>/`
        é movida para `obsoletas/`, porque era ela que continuava a alimentar
        a voz antiga se o `ref_audio` voltasse a apontar-lhe.
        """
        cdata = cdata if isinstance(cdata, dict) else {}
        description = str(cdata.get("description") or "")
        current = self._anchor_path(cid, description)
        try:
            current_key = str(current.resolve())
        except OSError:
            current_key = str(current)

        candidates: list[Path] = []
        ref = str(cdata.get("ref_audio") or "")
        if is_anchor_filename(ref):
            candidates.append(Path(ref))
            candidates.append(
                Path(VOICES_DIR) / (self._namespace or "default") / Path(ref).name
            )
        try:
            candidates.extend(sorted(Path(self._cache_dir).glob(f"anchor_{cid}_*.wav")))
        except OSError as exc:
            logger.warning("Não foi possível procurar âncoras antigas: %s", exc)

        voices_root = Path(VOICES_DIR)
        removed: list[str] = []
        seen: set[str] = set()
        for path in candidates:
            try:
                key = str(path.resolve())
            except OSError:
                key = str(path)
            if key in seen or key == current_key or not path.is_file():
                continue
            seen.add(key)
            if voices_root in path.parents or path.parent == voices_root:
                # Cópia persistente: sai de circulação, mas não se apaga.
                moved = quarantine_anchor_file(path)
                if moved:
                    removed.append(moved)
                continue
            try:
                path.unlink()
                removed.append(str(path))
            except OSError as exc:
                logger.warning("Não foi possível remover a âncora %s: %s", path, exc)

        cdata["ref_audio"] = None
        cdata["ref_text"] = None
        return removed

    def voice_status(self, cid: str, cdata: dict) -> dict:
        """Estado da voz da personagem para o painel de personagens.

        Devolve ``{"state", "label", "color", "detail"}``:

        * ``por_criar``  — sem âncora; será gerada a partir da descrição;
        * ``pronta``     — âncora da descrição atual, no disco;
        * ``obsoleta``   — âncora gerada para outra descrição (descrição mudou);
        * ``em_falta``   — a referência aponta para um ficheiro que já não existe;
        * ``escolhida``  — WAV do utilizador (a descrição não altera esta voz).
        """
        from tts.engines import engine_label

        cdata = cdata if isinstance(cdata, dict) else {}
        ref = str(cdata.get("ref_audio") or "")
        motor = engine_label(self.engine_id)

        # O modo «design» é uma escolha explícita: a voz sai da descrição, e
        # uma âncora/referência guardada não a substitui. O painel tem de
        # dizer isto em vez de mostrar «clone» só porque há um WAV em disco.
        # Sem `voice_mode` gravado, mantém-se o estado histórico da âncora
        # ("por criar"/"pronta"/…), que é o que as análises antigas esperam.
        if str(cdata.get("voice_mode") or "").strip().lower() == "design":
            detalhe = (
                f"Modo design ({motor}): a voz é gerada de «"
                f"{str(cdata.get('description') or 'voz neutra')}» em cada "
                "segmento"
                + (f"; a referência {Path(ref).name} fica guardada mas não é usada."
                   if ref else ".")
            )
            entrada_design = voice_bank.entrada_por_id(
                str(cdata.get("bank_voice") or ""))
            if (cdata.get("bank_voice_manual") and entrada_design is not None
                    and str(entrada_design.get("tts_prompt") or "").strip()):
                detalhe += (
                    " A descrição vem do prompt da voz do banco «"
                    f"{entrada_design.get('nome') or entrada_design.get('id')}»."
                )
            return {
                "state": "design",
                "label": "🎨 por descrição",
                "color": "#8e7bff",
                "detail": detalhe,
            }

        entrada_banco = voice_bank.entrada_por_id(
            str(cdata.get("bank_voice") or ""))
        if (entrada_banco is not None
                and (not ref or not Path(ref).is_file())):
            # A voz já foi escolhida, mas a cópia para a âncora ainda não
            # existe. Sem isto, o painel dizia «ficheiro em falta» e parecia
            # que a voz automática não tinha atribuído nada.
            return {
                "state": "por_criar",
                "label": "🎙️ voz do banco (por preparar)",
                "color": "#f39c12",
                "detail": (
                    f"{voice_bank.descricao_da_voz(entrada_banco)} ({motor}) — "
                    "a âncora é preparada no próximo ▶/GERAR."
                ),
            }
        if not ref:
            return {
                "state": "por_criar",
                "label": "🌱 por criar",
                "color": "#f39c12",
                "detail": (
                    f"Voz por descrição ({motor}): a âncora é gerada a partir "
                    "da descrição no início da geração, ou com 🔁 Regerar Âncoras."
                ),
            }
        if not Path(ref).is_file():
            return {
                "state": "em_falta",
                "label": "⚠️ ficheiro em falta",
                "color": "#e74c3c",
                "detail": (
                    f"{Path(ref).name} já não existe no disco — a âncora é "
                    "regerada na próxima geração."
                ),
            }
        if self.is_anchor_stale(cdata):
            return {
                "state": "obsoleta",
                "label": "🔁 obsoleta",
                "color": "#e67e22",
                "detail": (
                    f"A âncora {Path(ref).name} foi gerada para a descrição "
                    "antiga — clica em 🔁 Regerar Âncoras para a substituir."
                ),
            }
        if entrada_banco is not None:
            # A clonagem em modo ICL (texto alinhado com o áudio, mais estável)
            # só é possível com a transcrição da gravação no índice; sem ela a
            # voz clona-se pelo timbre — e o painel tem de dizer qual é o caso.
            modo = ("com a transcrição da própria gravação como texto de "
                    "referência."
                    if str(entrada_banco.get("texto") or "").strip()
                    else "só pelo timbre (esta voz não tem transcrição no banco).")
            return {
                "state": "pronta",
                "label": "\U0001F399\uFE0F voz do banco",
                "color": "#2ecc71",
                "detail": (
                    f"{voice_bank.descricao_da_voz(entrada_banco)} ({motor}) — "
                    f"clonagem de gravação PT-PT real, {modo}"
                ),
            }
        if cdata.get("voice_source") == "pt_reference" or str(
                cdata.get("pt_reference") or ""):
            semitons = float(cdata.get("pt_reference_shift") or 0.0)
            return {
                "state": "pronta",
                "label": "\U0001F1F5\U0001F1F9 sotaque PT-PT",
                "color": "#2ecc71",
                "detail": (
                    f"Clonagem da referência PT-PT instalada ({motor}), "
                    + (f"deslocada {semitons:+.1f} semitons." if semitons
                       else "voz tal e qual.")
                ),
            }
        if is_anchor_filename(ref):
            return {
                "state": "pronta",
                "label": "✅ âncora pronta",
                "color": "#2ecc71",
                "detail": (
                    f"Âncora {Path(ref).name} ({motor}): VoiceDesign a partir "
                    "da descrição + clonagem."
                ),
            }
        return {
            "state": "escolhida",
            "label": "🎤 voz escolhida",
            "color": "#3498db",
            "detail": (
                f"{Path(ref).name} (WAV do utilizador) — clonagem com o "
                "modelo Base; a descrição não altera esta voz."
            ),
        }

    def _ensure_bank_anchor(self, cid: str, cdata: dict,
                            anchor_path: Path) -> bool:
        """Prepara a âncora a partir do banco de vozes PT-PT. True se pronta.

        A voz vem de `settings.VOICE_BANK_DIR` (`voices/banco_de_vozes/`:
        gravações PT-PT reais, catalogadas por género e idade) e a transcrição
        da própria gravação segue em `ref_text`: o Qwen clona em modo ICL —
        alinhando o texto com o áudio — em vez de receber texto de referência
        inventado. A cópia por
        personagem mantém o nome `anchor_<cid>_<hash da descrição>`, pelo que
        editar a voz no painel continua a regenerar a âncora.
        """
        if not voice_bank.disponivel():
            return False
        descricao = str(cdata.get("description") or "")
        escolhida = voice_bank.escolher(
            cid, descricao, str(cdata.get("gender") or ""),
            idade=voice_bank.idade_valida(cdata.get("age")),
            voz_guardada=str(cdata.get("bank_voice") or ""),
            manual=bool(cdata.get("bank_voice_manual")),
        )
        if escolhida is None:
            return False

        origem = Path(str(escolhida.get("caminho") or ""))
        if not origem.is_file():
            self.log(f"   ⚠️ Banco de vozes: {escolhida.get('id')} já não existe "
                     "no disco — a saltar para a voz por descrição.")
            return False
        marca = voice_bank.marca(escolhida)

        # Reaproveita a âncora só se for a MESMA voz, do MESMO ficheiro (a
        # marca muda se a gravação for substituída no banco) e da descrição
        # atual: editar a voz no painel tem de obrigar a refazer a âncora.
        actual = str(cdata.get("ref_audio") or "")
        if (cdata.get("bank_voice") == escolhida["id"] and actual
                and cdata.get("bank_stamp") == marca
                and Path(actual).is_file()
                and anchor_name_hash(actual) == anchor_description_hash(descricao)):
            cdata["ref_text"] = escolhida.get("texto") or cdata.get("ref_text") or ""
            # setdefault: uma escolha explícita de «design» no painel não pode
            # ser revertida só porque o banco tem voz para a personagem.
            cdata.setdefault("voice_mode", "clone")
            return True
        try:
            anchor_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origem, anchor_path)
        except OSError as exc:
            self.log(f"   ❌ Banco de vozes: âncora de {cid} falhou: {exc}")
            return False

        cdata["ref_audio"] = str(anchor_path)
        cdata["ref_text"] = escolhida.get("texto") or ""
        cdata["bank_voice"] = escolhida["id"]
        cdata["bank_stamp"] = marca
        cdata["voice_source"] = "bank"
        # A voz do banco é uma gravação clonada; `setdefault` respeita um
        # «design» escolhido explicitamente pelo utilizador.
        cdata.setdefault("voice_mode", "clone")
        self.log(
            f"   🎙️ {cid}: voz do banco {escolhida['id']} "
            f"[{voice_bank.ROTULOS.get(str(escolhida.get('categoria')), '')}] "
            f"({escolhida.get('duracao_s')}s, F0 {escolhida.get('f0_hz')} Hz)."
        )
        return True

    def copy_bank_anchor(self, cid: str, cdata: dict) -> bool:
        """Copia a gravação do banco para a âncora desta personagem.

        É o passo caro das vozes automáticas e NÃO carrega modelos: só lê o
        banco, copia o WAV e atualiza o dicionário da personagem. Por isso pode
        correr em vários threads ao mesmo tempo (ver
        `AudiobookController._prepare_bank_anchors`), ao contrário de
        `ensure_anchor`, que pode carregar o VoiceDesign.

        Devolve True se a personagem ficou com uma referência pronta.
        """
        if not isinstance(cdata, dict) or not cdata.get("bank_voice"):
            return False
        actual = str(cdata.get("ref_audio") or "")
        if actual and not is_anchor_filename(actual):
            # WAV do utilizador: o banco nunca o substitui (mesma regra de
            # `ensure_anchor`).
            return Path(actual).is_file()
        anchor_path = self._anchor_path(
            cid, str(cdata.get("description") or "Voz neutra")
        )
        self._ensure_bank_anchor(cid, cdata, anchor_path)
        ref = str(cdata.get("ref_audio") or "")
        return bool(ref) and Path(ref).is_file()

    def anchor_needs_voicedesign(self, cid: str, cdata: dict) -> bool:
        """True se a âncora desta personagem ainda precisa do VoiceDesign.

        O VoiceDesign passou a ser o último recurso: entra quando não há voz
        do utilizador, voz do banco, nem referência de sotaque. Saber isto
        antes evita carregar 3,4 GB de modelo para nada.
        """
        if not isinstance(cdata, dict):
            return False
        if str(cdata.get("voice_mode") or "").strip().lower() == "design":
            # Vai ser sintetizada por descrição no segmento; a âncora não
            # interessa e não vale carregar o VoiceDesign só por causa dela.
            return False
        ref = str(cdata.get("ref_audio") or "")
        if ref and Path(ref).is_file():
            if not is_anchor_filename(ref) or not self.is_anchor_stale(cdata):
                return False
        if voice_bank.disponivel() and voice_bank.escolher(
                cid, str(cdata.get("description") or ""),
                str(cdata.get("gender") or ""),
                idade=voice_bank.idade_valida(cdata.get("age")),
                voz_guardada=str(cdata.get("bank_voice") or ""),
                manual=bool(cdata.get("bank_voice_manual"))) is not None:
            return False
        return not pt_reference.is_active()

    def atribuir_vozes(self, characters: dict) -> int:
        """Dá a cada personagem a sua voz do banco. Não carrega modelos.

        Devolve quantas personagens receberam voz nova nesta chamada. A
        atribuição é feita de uma vez para o elenco inteiro: escolher
        personagem a personagem, sem ver o resto, garantiria estabilidade mas
        não garantia que duas personagens não ficassem com a mesma voz.

        Está separada de `prepare_anchors` porque a UI precisa dela ANTES de
        decidir o cache: a voz entra na chave do cache, e uma voz nova tem de
        contar como «por gerar» (ver `AudiobookController._attribute_bank_voices`).
        """
        atribuidas = 0
        if voice_bank.disponivel() and isinstance(characters, dict):
            for cid, voz_id in voice_bank.atribuir_elenco(characters).items():
                cdata = characters.get(cid)
                if isinstance(cdata, dict) and cdata.get("bank_voice") != voz_id:
                    cdata["bank_voice"] = voz_id
                    atribuidas += 1
        return atribuidas

    async def prepare_anchors(self, characters: dict) -> int:
        """Atribui vozes do banco ao elenco e carrega o VoiceDesign se preciso."""
        atribuidas = self.atribuir_vozes(characters)
        precisa = any(
            self.anchor_needs_voicedesign(cid, cdata)
            for cid, cdata in (characters or {}).items()
            if isinstance(cdata, dict)
        )
        if precisa:
            await self.load_voicedesign()
        return atribuidas

    def _ensure_pt_reference_anchor(self, cid: str, cdata: dict,
                                    anchor_path: Path) -> bool:
        """Prepara a âncora a partir da referência PT-PT. True se ficou pronta.

        O narrador clona a referência tal e qual; cada personagem recebe uma
        cópia deslocada em pitch (determinística pelo nome e género), para que
        duas personagens não soem exatamente à mesma voz. O deslocamento é
        aplicado À ÂNCORA (e não a cada segmento), pelo que o custo é pago uma
        vez por personagem e o cache dos segmentos continua válido.
        """
        ref = pt_reference.reference_path()
        if ref is None:
            return False
        marca = f"{ref.name}|{int(ref.stat().st_mtime)}"
        cid_norm = (cid or "").strip().lower()
        semitons = 0.0
        if cid_norm not in ("narrator", "narrador"):
            semitons = pt_reference.character_shift(
                cid, str(cdata.get("description") or ""),
                str(cdata.get("gender") or ""),
            )
        # Reaproveita só se a referência E o deslocamento forem os mesmos: o
        # deslocamento vem da descrição/género, por isso editar a voz no painel
        # tem de refazer a âncora (senão a edição era ignorada).
        if (cdata.get("pt_reference") == marca and cdata.get("ref_audio")
                and Path(str(cdata["ref_audio"])).is_file()
                and float(cdata.get("pt_reference_shift") or 0.0) == semitons):
            return True
        if not pt_reference.shifted_copy(ref, anchor_path, semitons, self.log):
            return False

        cdata["ref_audio"] = str(anchor_path)
        cdata["ref_text"] = ""
        cdata["pt_reference"] = marca
        cdata["pt_reference_shift"] = semitons
        cdata["voice_source"] = "pt_reference"
        if semitons:
            self.log(f"   🇵🇹 {cid}: voz da referência PT-PT "
                     f"({ref.name}) deslocada {semitons:+.1f} semitons.")
        else:
            self.log(f"   🇵🇹 {cid}: voz da referência PT-PT ({ref.name}).")
        return True

    async def ensure_anchor(self, cid: str, cdata: dict):
        base_desc = cdata.get("description", "Voz neutra")
        anchor_path = self._anchor_path(cid, base_desc)

        # Uma referência que aponta para um ficheiro inexistente (ex.: cache
        # temporário limpo manualmente ou JSON antigo) não pode ser usada para
        # clonagem. Limpar aqui permite regenerar a âncora em vez de falhar
        # todos os segmentos dessa personagem.
        ref = cdata.get("ref_audio")
        if ref and not Path(str(ref)).is_file():
            old_path = Path(str(ref))
            # A limpeza move as vozes para voices/<namespace>/; se o JSON
            # ainda apontar para o caminho temporário antigo, recupera pelo
            # nome antes de desistir e regenerar a âncora.
            recovered = Path(VOICES_DIR) / (self._namespace or "default") / old_path.name
            if recovered.is_file():
                cdata["ref_audio"] = str(recovered)
                self.log(
                    f"   ♻️ Referência de voz recuperada para {cid}: "
                    f"{recovered.name}"
                )
            else:
                self.log(
                    f"   ⚠️ Referência de voz ausente para {cid} "
                    f"({old_path.name}) — a regenerar âncora."
                )
                cdata["ref_audio"] = None
                cdata["ref_text"] = None

        # A descrição mudou (edição no painel ou vozes normalizadas) mas a
        # âncora apontada foi gerada para a descrição antiga: sem a largar
        # aqui, o `if cdata["ref_audio"] … return` abaixo mantinha a voz velha
        # para sempre — a personagem nunca chegava a ser regenerada.
        if self.is_anchor_stale(cdata):
            ref_name = Path(str(cdata.get("ref_audio"))).name
            self.log(
                f"   🔁 Âncora de {cid} desatualizada (a descrição da voz mudou): "
                f"{ref_name} — a gerar nova."
            )
            cdata["ref_audio"] = None
            cdata["ref_text"] = None

        # Ordem das fontes de voz (uma voz escolhida pelo utilizador, isto é um
        # WAV que não é uma âncora nossa, nunca é substituída):
        #   1. banco de vozes PT-PT (tts/voice_bank.py) — gravações reais, uma
        #      voz por personagem, escolhida por género e idade;
        #   2. referência única de sotaque (tts/pt_reference.py) — quando o
        #      banco não tem voz que sirva esta personagem;
        #   3. âncora por descrição (VoiceDesign) — o último recurso.
        actual_ref = str(cdata.get("ref_audio") or "")
        voz_do_utilizador = bool(actual_ref) and not is_anchor_filename(actual_ref)
        if not voz_do_utilizador:
            if self._ensure_bank_anchor(cid, cdata, anchor_path):
                return
        if pt_reference.is_active() and not voz_do_utilizador:
            if self._ensure_pt_reference_anchor(cid, cdata, anchor_path):
                return

        if anchor_path.exists() and anchor_path.stat().st_size > 1024:
            q = validate_audio(str(anchor_path), ANCHOR_TEXT)
            if q.ok:
                self.log(f"   ♻️ Âncora reutilizada: {cid} ({q.duration:.1f}s, rms={q.rms:.4f})")
                cdata["ref_audio"] = str(anchor_path)
                cdata["ref_text"]  = ANCHOR_TEXT
                return
            else:
                self.log(f"   ♻️❌ Âncora em disco inválida ({q.reason}) — a regenerar...")
                anchor_path.unlink(missing_ok=True)

        if cdata.get("ref_audio") and cdata.get("ref_text") is not None:
            return

        if cdata.get("ref_audio") and not anchor_path.exists():
            cdata.setdefault("ref_text", "")
            return

        age = self._extract_age(base_desc.lower())
        gender = self._resolve_gender(str(base_desc).lower(), cdata.get("gender", ""))

        instruct = self._anchor_instruct(str(base_desc), gender)

        if self.model_design is None:
            await self.load_voicedesign()

        try:
            success = await asyncio.wait_for(
                asyncio.to_thread(
                    self._generate_anchor_sync,
                    cid, instruct, str(anchor_path), cdata
                ),
                timeout=ANCHOR_TIMEOUT
            )
        except asyncio.TimeoutError:
            self.log(f"   ⏰ Timeout ({ANCHOR_TIMEOUT}s) ao gerar âncora para {cid}.")
            Path(anchor_path).unlink(missing_ok=True)
            success = False

        if not success:
            self.log(f"   ⚠️ Âncora falhou → '{cdata.get('name', cid)}' usará VoiceDesign PT-PT por segmento.")
            cdata["ref_audio"] = None
            cdata["ref_text"] = None

    def _anchor_instruct(self, base_desc: str, gender: str) -> str:
        """Prompt (em inglês) da âncora de voz de uma personagem.

        O género entra aqui como palavra (woman/man) porque é isso que o
        modelo obedece; a descrição em português pode não o dizer ("Voz
        neutra" = sem expressão, não ausência de género).
        """
        age = self._extract_age(str(base_desc or "").lower())
        if age is None:
            age_text = "adult"
        elif age <= 10:
            age_text = f"{age}-year-old child"
        elif age <= 18:
            age_text = f"{age}-year-old teenager"
        elif age >= 65:
            age_text = "elderly"
        else:
            age_text = f"{age}-year-old adult"

        gender_text = "woman" if gender == "female" else "man"

        return f"""
    European Portuguese.

    A {age_text} {gender_text}.

    {base_desc}

    Never use a Brazilian accent.

    Speak naturally.

    Maintain the requested age.

    Maintain the requested gender.
    """

    def _build_voice_prompt(self, description: str, emotion: str,
                            gender: str = "") -> tuple[str, float, float, int]:
        """
        Constrói um prompt natural para o VoiceDesign, com base na descrição e emoção.
        Retorna: (prompt, temperature, top_p, pitch_semitones)
        """
        desc_lower = description.lower()
        age = self._extract_age(desc_lower)
        gender = self._resolve_gender(desc_lower, gender)

        # Mapeamento de emoção para descrições naturais
        emotion_text = {
            "joyful": "happy, smiling, energetic",
            "sad": "soft, emotional, quiet",
            "angry": "strong, tense, intense",
            "fearful": "hesitant, trembling",
            "calm": "gentle, relaxed",
            "neutral": "natural and conversational"
        }.get(emotion.lower(), "natural and conversational")

        # --------------------------------------------
        # CRIANÇAS (até 10 anos) – pitch shift +3~7 semitones
        # --------------------------------------------
        if age is not None and age <= 10:
            if gender == "female":
                prompt = f"""
    A Portuguese girl aged {age}.

    Her voice is unmistakably that of a little child.

    Very high natural pitch.

    Small vocal tract.

    Tiny body.

    Playful.

    Sweet.

    Curious.

    Energetic.

    Laughs easily.

    Never sounds like a teenager.

    Never sounds like an adult.

    European Portuguese accent.

    Speech style:
    {emotion_text}.
    """
                return prompt, 0.18, 0.88, 7   # pitch +7 semitones para meninas
            else:
                prompt = f"""
    A Portuguese boy aged {age}.

    His voice is clearly that of an eight-year-old child.

    High natural pitch.

    Small vocal tract.

    Light resonance.

    No signs of puberty.

    Playful.

    Excited.

    Energetic.

    Very expressive.

    Never sounds like a teenager.

    Never sounds like an adult.

    European Portuguese accent.

    Speech style:
    {emotion_text}.
    """
                return prompt, 0.18, 0.88, 5   # pitch +5 semitones para meninos

        # --------------------------------------------
        # ADOLESCENTES (11-18 anos) – pitch shift leve ou nenhum
        # --------------------------------------------
        if age is not None and age <= 18:
            if gender == "female":
                prompt = f"""
    Portuguese teenage girl.

    Age {age}.

    Bright feminine voice.

    Youthful.

    Natural.

    Fresh.

    Slightly immature.

    European Portuguese accent.

    Speech style:
    {emotion_text}.
    """
                return prompt, 0.15, 0.82, 2   # +2 semitones para suavizar
            else:
                prompt = f"""
    Portuguese teenage boy.

    Age {age}.

    Voice beginning puberty.

    Still youthful.

    Medium-high pitch.

    European Portuguese accent.

    Speech style:
    {emotion_text}.
    """
                return prompt, 0.15, 0.82, 1   # +1 semitone (ligeiro)

        # --------------------------------------------
        # MULHER ADULTA
        # --------------------------------------------
        if gender == "female":
            prompt = f"""
    Adult Portuguese woman.

    Natural feminine voice.

    Clear head resonance.

    Elegant.

    Natural.

    European Portuguese accent.

    Speech style:
    {emotion_text}.
    """
            return prompt, 0.08, 0.75, 0

        # --------------------------------------------
        # HOMEM ADULTO (fallback)
        # --------------------------------------------
        prompt = f"""
    Adult Portuguese man.

    Natural masculine voice.

    Chest resonance.

    Warm.

    Natural.

    European Portuguese accent.

    Speech style:
    {emotion_text}.
    """
        return prompt, 0.08, 0.75, 0

    # ═══════════════════════════════════════════════════════════════════════════
    # Síntese com Retry + Validação de Qualidade (TEMPERATURA BAIXA PARA EVITAR RUÍDO)
    # ═══════════════════════════════════════════════════════════════════════════

    def _get_clone_prompt(self, ref_audio: str, ref_text: str = ""):
        """Prompt de clonagem da personagem, criado uma vez e reutilizado.

        `create_voice_clone_prompt` extrai o embedding do falante (e os códigos
        da referência, quando há transcrição) a partir do WAV. Sem cache, esse
        trabalho era repetido em cada segmento. Devolve `(prompt_itens, chave)`
        ou `(None, None)` quando o modelo não expõe a API (motores/fakes
        antigos) ou quando a referência não é legível — nesse caso o chamador
        segue pelo caminho de sempre (`ref_audio`/`ref_text`).
        """
        if not ref_audio or self.model_base is None:
            return None, None
        criar = getattr(self.model_base, "create_voice_clone_prompt", None)
        if not callable(criar):
            return None, None
        try:
            stat = Path(ref_audio).stat()
            chave = (str(ref_audio), stat.st_mtime_ns, stat.st_size,
                     ref_text or "")
            cache = getattr(self, "_clone_prompts", None)
            if cache is None:
                cache = self._clone_prompts = {}
            prompt = cache.get(chave)
            if prompt is None:
                kwargs = dict(ref_audio=ref_audio)
                if ref_text:
                    kwargs["ref_text"] = ref_text
                    kwargs["x_vector_only_mode"] = False
                else:
                    kwargs["x_vector_only_mode"] = True
                prompt = criar(**kwargs)
                if not prompt:
                    return None, None
                if len(cache) >= 256:
                    cache.clear()
                cache[chave] = prompt
            return prompt, chave
        except Exception as exc:
            self.log(f"   ⚠️ Prompt de clonagem indisponível: {exc}")
            return None, None

    def clone_with_emotion(self, text: str, ref_audio: str|None,
                       emotion: str, pace: float, out_path: str,
                       ref_text: str="",
                       voice_description: str="",
                       cache_key: str|None = None,
                       character_id: str = "",
                       tts_voice: str = "",
                       gender: str = "",
                       **_ignored) -> bool:
        """
        Clona voz com retry automático, validação e aplicação de velocidade.

        `cache_key` tem de ser exatamente a mesma chave usada por
        is_segment_cached() (a UI calcula-a em _segment_voice_key); caso
        contrário o fingerprint gravado nunca corresponde ao validado e o
        cache é regenerado em todas as execuções.
        """

        if text.strip() == ANCHOR_TEXT.strip():
            self.log(f"   ⚠️ Tentativa de usar texto de âncora como conteúdo - corrigindo...")
            desc = voice_description or "Voz neutra, português de Portugal, sotaque de Lisboa."
            return self.generate_design(text, desc, emotion, out_path,
                                        pace=pace, cache_key=cache_key, gender=gender)

        if len(text.strip()) < 20 and "portugal" in text.lower() and "sotaque" in text.lower():
            self.log(f"   ⚠️ Texto suspeito de ser âncora detectado - usando VoiceDesign")
            desc = voice_description or "Voz neutra, português de Portugal, sotaque de Lisboa."
            return self.generate_design(text, desc, emotion, out_path,
                                        pace=pace, cache_key=cache_key, gender=gender)

        if not ref_audio:
            desc = voice_description or "Voz neutra, português de Portugal, sotaque de Lisboa."
            return self.generate_design(text, desc, emotion, out_path,
                                        pace=pace, cache_key=cache_key, gender=gender)

        if self.model_base is None:
            self.log("   ❌ Modelo Base (clonagem) não está carregado — a saltar segmento.")
            return False

        voice_key = cache_key or f"clone|{Path(ref_audio).name}|{voice_description}|{pace:.2f}"
        # 0,05 desde 2026-12-23 (pedido do utilizador): no ensaio do narrador
        # (ICL) com 0,15, 2 de 8 parágrafos passaram de 2 st (3,05 e 3,73 st);
        # a 0,05, 15 de 16 parágrafos ficaram ≤ 2,04 st (média 1,20 st) — um
        # é uma nota de rodapé a 4,83 st, não narração. O passo de 0,05 por
        # tentativa mantém-se.
        base_temp = 0.05
        max_tokens = TTS_MAX_NEW_TOKENS
        # Repetições por falante trocado. O modelo, em modo x-vector, às vezes
        # devolve outro falante (ver tts/voice_guard.py); a chave do cache não
        # vê isso, por isso o áudio errado ficaria lá para sempre. Repetir com
        # a MESMA temperatura (ver `temp` abaixo) é o que repõe a voz.
        tentativas_voz = 0
        # Prompt da referência já extraído (reutilizado entre segmentos).
        prompt_itens, _ = self._get_clone_prompt(ref_audio, ref_text)

        for attempt in range(1, TTS_MAX_RETRIES + 1):
            temp = min(
                base_temp + max(0, attempt - 1 - tentativas_voz) * 0.05, 0.35
            )
            try:
                clean = self._clean_text(text)
                kwargs = dict(
                    text=clean,
                    language='portuguese',
                    temperature=temp,
                    top_p=0.85,
                    max_new_tokens=max_tokens,
                )
                # IMPORTANTE: em modo de clonagem o Qwen3-TTS não aceita
                # `instruct` (é ignorado silenciosamente por **kwargs). O
                # sotaque vem da própria âncora. Quando não há transcrição da
                # referência, usa-se x_vector_only_mode (clonagem só pelo
                # embedding do falante) em vez de inventar ref_text=ANCHOR_TEXT,
                # que corrompia a clonagem de WAVs escolhidos pelo utilizador.
                # Com o prompt da personagem já extraído (cache por referência),
                # reutiliza-se em vez de reencodar o WAV em cada segmento.
                if prompt_itens is not None:
                    kwargs["voice_clone_prompt"] = prompt_itens
                else:
                    kwargs["ref_audio"] = ref_audio
                    if ref_text:
                        kwargs["ref_text"] = ref_text
                        kwargs["x_vector_only_mode"] = False
                    else:
                        kwargs["x_vector_only_mode"] = True

                wavs, sr = self.model_base.generate_voice_clone(**kwargs)
                if not self._write_audio(wavs, sr, out_path):
                    self.log(f"   ⚠️ Tentativa {attempt}: falha ao escrever áudio.")
                    continue
                
            except Exception as e:
                if attempt == TTS_MAX_RETRIES: 
                    self.log(f"   ❌ Falha após {TTS_MAX_RETRIES} tentativas: {e}")
                    return False
                self.log(f"   ⚠️ Tentativa {attempt} falhou, tentando novamente...")
                continue

            if not Path(out_path).exists():
                self.log(f"   ❌ Arquivo de saída não foi criado: {out_path}")
                if attempt == TTS_MAX_RETRIES: 
                    return False
                continue
                
            # VALIDAÇÃO (feita com a velocidade natural, antes do atempo)
            q = validate_audio(out_path, text)
            if q.ok:
                ok_voz, nota = self._voz_confere_com_referencia(out_path, ref_audio)
                if not ok_voz:
                    tentativas_voz += 1
                    if (tentativas_voz <= TENTATIVAS_VOZ_MAX
                            and attempt < TTS_MAX_RETRIES):
                        self.log(f"   ⚠️ {nota} — a repetir o segmento.")
                        Path(out_path).unlink(missing_ok=True)
                        continue
                    # A voz continua fora do registo depois de repetir:
                    # aceitar (um buraco no livro é pior) e deixar a marca,
                    # que `tools/verificar_vozes.py` usa para a limpeza.
                    self.log(f"   ⚠️ {nota} — aceite à última, segmento marcado.")
                    self._apply_pace(out_path, pace)
                    self._write_cache_meta(out_path, text, voice_key,
                                           {"mode": "clone", "emotion": emotion,
                                            "voice_check": nota,
                                            "quality_status": QUALITY_WARNING})
                    return True
                self._apply_pace(out_path, pace)
                self._write_cache_meta(out_path, text, voice_key,
                                       {"mode": "clone", "emotion": emotion,
                                        "quality_status": QUALITY_VALIDATED})
                self.log(f"   ✅ Áudio validado: {q}")
                return True
            else:
                self.log(f"   ⚠️ Validação falhou na tentativa {attempt}: {q.reason}")
                if attempt < TTS_MAX_RETRIES:
                    Path(out_path).unlink(missing_ok=True)

            # Última tentativa: aviso só para falha ligeira de duração;
            # silêncio, ruído, clipping ou ficheiro ilegível são rejeitados.
            if attempt == TTS_MAX_RETRIES:
                return self._finalize_failed_validation(
                    out_path, text, voice_key, q, "clone", emotion, pace
                )

        return False

    def clone_batch_with_emotion(self, items: list[dict]) -> list[bool]:
        """Gera vários segmentos da MESMA voz numa só chamada ao Qwen3 Base.

        `items` é uma lista de dicionários com as mesmas chaves de
        `clone_with_emotion` (text, ref_audio, emotion, pace, out_path,
        ref_text, voice_description, cache_key, character_id, tts_voice,
        gender). Os itens têm de partilhar a mesma referência (ref_audio e
        ref_text); a UI agrupa por personagem.

        A chamada em lote devolve um WAV por texto, na mesma ordem. Cada WAV
        passa pelas MESMAS garantias do caminho individual: trim, validação de
        qualidade, verificação de F0 contra a referência, velocidade e sidecar.
        Se o lote falhar (tamanho errado, exceção, validação ou voz fora do
        registo), o item é refeito pelo `clone_with_emotion` (que repete a voz
        e grava `voice_check` se for preciso). Assim, a atribuição de voz nunca
        fica pior do que na geração individual.
        """
        itens = list(items or [])
        resultados = [False] * len(itens)
        if not itens:
            return resultados

        def individual(i: int) -> None:
            it = itens[i]
            try:
                resultados[i] = bool(self.clone_with_emotion(
                    it.get("text", ""),
                    it.get("ref_audio"),
                    it.get("emotion", "neutral"),
                    it.get("pace", 1.0),
                    it.get("out_path", ""),
                    it.get("ref_text", ""),
                    it.get("voice_description", ""),
                    cache_key=it.get("cache_key"),
                    character_id=it.get("character_id", ""),
                    tts_voice=it.get("tts_voice", ""),
                    gender=it.get("gender", ""),
                ))
            except Exception as exc:
                self.log(f"   ❌ Falha no segmento individual do lote: {exc}")
                resultados[i] = False

        if len(itens) < 2 or self.model_base is None:
            for i in range(len(itens)):
                individual(i)
            return resultados

        refs = {
            (str(it.get("ref_audio") or ""), str(it.get("ref_text") or ""))
            for it in itens
        }
        if len(refs) != 1 or not next(iter(refs))[0]:
            for i in range(len(itens)):
                individual(i)
            return resultados
        ref_audio, ref_text = next(iter(refs))

        # Texto de âncora (ou suspeito de o ser) não é conteúdo: o caminho
        # individual encaminha-o para VoiceDesign.
        especiais = set()
        for i, it in enumerate(itens):
            texto = str(it.get("text", "")).strip()
            if (texto == ANCHOR_TEXT.strip()
                    or (len(texto) < 20 and "portugal" in texto.lower()
                        and "sotaque" in texto.lower())):
                especiais.add(i)
                individual(i)
        indices = [i for i in range(len(itens)) if i not in especiais]
        if len(indices) < 2:
            for i in indices:
                individual(i)
            return resultados

        prompt_itens, _ = self._get_clone_prompt(ref_audio, ref_text)
        if prompt_itens is None:
            for i in indices:
                individual(i)
            return resultados

        clean_texts = [self._clean_text(itens[i].get("text", ""))
                       for i in indices]
        wavs = None
        sr = 24000
        try:
            wavs, sr = self.model_base.generate_voice_clone(
                text=clean_texts,
                voice_clone_prompt=prompt_itens,
                language='portuguese',
                temperature=0.05,
                top_p=0.85,
                max_new_tokens=TTS_MAX_NEW_TOKENS,
            )
        except Exception as exc:
            self.log(f"   ⚠️ Lote de {len(indices)} falhou na chamada ao modelo: {exc}")
            wavs = None
        if not isinstance(wavs, (list, tuple)) or len(wavs) != len(indices):
            # Modelo sem lote (fakes/antigos) ou resposta inesperada: um a um.
            for i in indices:
                individual(i)
            return resultados

        for pos, i in enumerate(indices):
            it = itens[i]
            texto = str(it.get("text", ""))
            out_path = it.get("out_path", "")
            if not out_path or not self._write_audio([wavs[pos]], sr, out_path):
                individual(i)
                continue
            q = validate_audio(out_path, texto)
            if not q.ok:
                self.log(
                    f"   ⚠️ Lote: validação falhou ({q.reason}) — "
                    "a repetir o segmento individualmente."
                )
                Path(out_path).unlink(missing_ok=True)
                individual(i)
                continue
            ok_voz, nota = self._voz_confere_com_referencia(out_path, ref_audio)
            if not ok_voz:
                self.log(
                    f"   ⚠️ Lote: {nota} — a repetir o segmento individualmente."
                )
                Path(out_path).unlink(missing_ok=True)
                individual(i)
                continue
            self._apply_pace(out_path, it.get("pace", 1.0))
            voice_key = it.get("cache_key") or (
                f"clone|{Path(ref_audio).name}|{it.get('voice_description', '')}"
                f"|{float(it.get('pace', 1.0)):.2f}"
            )
            self._write_cache_meta(
                out_path, texto, voice_key,
                {"mode": "clone", "emotion": it.get("emotion", "neutral"),
                 "quality_status": QUALITY_VALIDATED},
            )
            resultados[i] = True

        self.log(
            f"   🧩 Lote: {sum(1 for r in resultados if r)}/{len(itens)} "
            "segmento(s) concluído(s)."
        )
        return resultados

    def generate_clone(self, text: str, ref_audio: str, out_path: str,
                       ref_text: str = "", pace: float = 1.0,
                       cache_key: str|None = None) -> bool:
        return self.clone_with_emotion(
            text, ref_audio, "neutral", pace, out_path, ref_text,
            cache_key=cache_key,
        )

    def generate_design(self, text: str, description: str, emotion: str,
                        out_path: str, pace: float = 1.0,
                        cache_key: str|None = None,
                        gender: str = "") -> bool:
        """
        Gera áudio usando VoiceDesign com prompt natural e pós-processamento de pitch.
        """
        if self.model_design is None:
            self.log("   ❌ Modelo VoiceDesign não está carregado — a saltar segmento.")
            return False

        voice_key = cache_key or f"design|{description}|{emotion}|{pace:.2f}"

        # 1. Construir prompt e parâmetros
        prompt, temp, top_p, pitch_semitones = self._build_voice_prompt(
            description, emotion, gender,
        )

        self.log(f"   🎤 Gerando voz com prompt: {prompt[:80]}...")

        # 2. Gerar áudio com retry
        for attempt in range(1, TTS_MAX_RETRIES + 1):
            try:
                wavs, sr = self.model_design.generate_voice_design(
                    text=text,
                    instruct=prompt,
                    language='portuguese',
                    temperature=temp,
                    top_p=top_p,
                    max_new_tokens=TTS_MAX_NEW_TOKENS,
                )
                if not self._write_audio(wavs, sr, out_path):
                    continue

                # 3. Aplicar pitch shift se necessário
                if pitch_semitones > 0:
                    shifted_path = out_path + ".shifted.wav"
                    if self._pitch_shift(out_path, shifted_path, semitones=pitch_semitones):
                        import shutil
                        shutil.move(shifted_path, out_path)
                        self.log(f"   ✅ Pitch shift aplicado: +{pitch_semitones} semitones")
                    else:
                        self.log("   ⚠️ Pitch shift falhou, a usar áudio original")

                # 4. Validar qualidade
                q = validate_audio(out_path, text)
                if q.ok:
                    self._apply_pace(out_path, pace)
                    self._write_cache_meta(
                        out_path, text, voice_key,
                        {"mode": "design", "emotion": emotion,
                         "quality_status": QUALITY_VALIDATED},
                    )
                    self.log(f"   ✅ Áudio validado: {q}")
                    return True
                else:
                    self.log(f"   ⚠️ Validação falhou na tentativa {attempt}: {q.reason}")
                    # Só apaga se não for a última tentativa
                    if attempt < TTS_MAX_RETRIES:
                        Path(out_path).unlink(missing_ok=True)

                # Última tentativa: aviso só para falha ligeira de duração;
                # silêncio, ruído, clipping ou ficheiro ilegível são rejeitados.
                if attempt == TTS_MAX_RETRIES:
                    return self._finalize_failed_validation(
                        out_path, text, voice_key, q, "design", emotion, pace
                    )

            except Exception as e:
                self.log(f"   ❌ Erro na tentativa {attempt}: {e}")
                if attempt < TTS_MAX_RETRIES:
                    temp += 0.03
                    continue
                return False

        return False

    def generate_design_batch(self, items: list[dict]) -> list[bool]:
        """Gera vários segmentos com o MESMO prompt de VoiceDesign numa chamada.

        `items` tem as chaves de `generate_design` (text, description, emotion,
        out_path, pace, cache_key, gender). Todos os itens do lote têm de
        partilhar descrição, emoção e género: é isso que garante o mesmo
        `instruct`, temperatura, top_p e pitch. O pós-processamento e a
        validação são feitos por segmento; em falha, o item é refeito pelo
        `generate_design` individual (com retry e temperatura escalonada).
        """
        itens = list(items or [])
        resultados = [False] * len(itens)
        if not itens:
            return resultados

        def individual(i: int) -> None:
            it = itens[i]
            try:
                resultados[i] = bool(self.generate_design(
                    it.get("text", ""),
                    it.get("description", ""),
                    it.get("emotion", "neutral"),
                    it.get("out_path", ""),
                    pace=it.get("pace", 1.0),
                    cache_key=it.get("cache_key"),
                    gender=it.get("gender", ""),
                ))
            except Exception as exc:
                self.log(f"   ❌ Falha no segmento individual do lote: {exc}")
                resultados[i] = False

        if len(itens) < 2 or self.model_design is None:
            for i in range(len(itens)):
                individual(i)
            return resultados

        chaves = {
            (str(it.get("description") or ""),
             str(it.get("emotion", "neutral")),
             str(it.get("gender") or ""))
            for it in itens
        }
        if len(chaves) != 1:
            for i in range(len(itens)):
                individual(i)
            return resultados
        description, emotion, gender = next(iter(chaves))
        prompt, temp, top_p, pitch_semitones = self._build_voice_prompt(
            description, emotion, gender,
        )
        textos = [str(it.get("text", "")) for it in itens]
        wavs = None
        sr = 24000
        try:
            wavs, sr = self.model_design.generate_voice_design(
                text=textos,
                instruct=prompt,
                language='portuguese',
                temperature=temp,
                top_p=top_p,
                max_new_tokens=TTS_MAX_NEW_TOKENS,
            )
        except Exception as exc:
            self.log(f"   ⚠️ Lote VoiceDesign de {len(itens)} falhou: {exc}")
            wavs = None
        if not isinstance(wavs, (list, tuple)) or len(wavs) != len(itens):
            for i in range(len(itens)):
                individual(i)
            return resultados

        for i, it in enumerate(itens):
            texto = str(it.get("text", ""))
            out_path = it.get("out_path", "")
            if not out_path or not self._write_audio([wavs[i]], sr, out_path):
                individual(i)
                continue
            if pitch_semitones > 0:
                shifted_path = out_path + ".shifted.wav"
                if self._pitch_shift(out_path, shifted_path,
                                     semitones=pitch_semitones):
                    shutil.move(shifted_path, out_path)
                else:
                    self.log("   ⚠️ Pitch shift falhou, a usar áudio original")
            q = validate_audio(out_path, texto)
            if not q.ok:
                self.log(
                    f"   ⚠️ Lote VoiceDesign: validação falhou ({q.reason}) — "
                    "a repetir o segmento individualmente."
                )
                Path(out_path).unlink(missing_ok=True)
                individual(i)
                continue
            self._apply_pace(out_path, it.get("pace", 1.0))
            voice_key = it.get("cache_key") or (
                f"design|{description}|{emotion}"
                f"|{float(it.get('pace', 1.0)):.2f}"
            )
            self._write_cache_meta(
                out_path, texto, voice_key,
                {"mode": "design", "emotion": emotion,
                 "quality_status": QUALITY_VALIDATED},
            )
            resultados[i] = True

        self.log(
            f"   🧩 Lote VoiceDesign: {sum(1 for r in resultados if r)}/"
            f"{len(itens)} segmento(s) concluído(s)."
        )
        return resultados

    # --- FUNÇÕES AUXILIARES ---

    def _apply_pace(self, wav_path: str, pace: float) -> bool:
        """
        Aplica a velocidade global pedida (0.5x–2.0x) com ffmpeg atempo, que
        preserva o pitch.

        BUG CORRIGIDO: o parâmetro `pace` existia na assinatura de
        clone_with_emotion, era calculado a partir do slider da UI e nunca era
        usado — o slider "Velocidade Global" não tinha qualquer efeito.
        """
        try:
            pace = float(pace)
        except (TypeError, ValueError):
            return True
        pace = max(TTS_PACE_MIN, min(TTS_PACE_MAX, pace))
        if abs(pace - 1.0) < 0.02:
            return True

        path = Path(wav_path)
        tmp = path.with_suffix(".pace.wav")
        try:
            subprocess.run(
                ['ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                 '-i', str(path),
                 '-filter:a', f'atempo={pace:.4f}',
                 '-c:a', 'pcm_s16le', str(tmp)],
                capture_output=True, check=True, timeout=180,
                **no_window_kwargs(),
            )
            tmp.replace(path)
            self.log(f"   ⏩ Velocidade aplicada: {pace:.2f}x")
            return True
        except Exception as e:
            tmp.unlink(missing_ok=True)
            self.log(f"   ⚠️ Não foi possível aplicar velocidade {pace:.2f}x: {e}")
            return False

    def _pitch_shift(self, input_path: str, output_path: str, semitones: float) -> bool:
        """
        Altera o pitch (e formantes, se Rubber Band estiver disponível).

        BUG CORRIGIDO: se `pyrubberband` estava instalado mas o binário
        `rubberband` não existia no PATH, o subprocess falhava e a função
        devolvia False — as vozes de criança ficavam com a voz adulta original.
        Agora qualquer falha do Rubber Band cai para ffmpeg, e só se ambos
        falharem é que o pitch fica por aplicar.
        """
        # 1. Tentar Rubber Band (melhor qualidade, ajusta formantes)
        try:
            import pyrubberband as pyrb  # type: ignore
            y, sr = sf.read(input_path, dtype='float32')
            y_shifted = pyrb.pitch_shift(y, sr, semitones)
            sf.write(output_path, y_shifted, sr)
            return True
        except Exception as e:
            self.log(f"   ⚠️ Rubber Band indisponível ({e}); a usar ffmpeg.")

        # 2. Fallback ffmpeg (sem formant correction, apenas pitch)
        try:
            # O Qwen3-TTS produz 24000 Hz. O filtro antigo assumia 44100 Hz,
            # alterando também a duração/velocidade. Lê o sample rate real e
            # repõe-no com aresample depois de mudar o pitch.
            sr = sf.info(input_path).samplerate
            factor = 2 ** (semitones / 12.0)
            cmd = [
                'ffmpeg', '-y', '-hide_banner', '-loglevel', 'error',
                '-i', input_path,
                '-af', (f'asetrate={sr}*{factor:.6f},'
                        f'aresample={sr},atempo={1/factor:.6f}'),
                '-ar', str(sr),
                '-c:a', 'pcm_s16le', output_path
            ]
            subprocess.run(cmd, capture_output=True, check=True, timeout=60, **no_window_kwargs())
            return True
        except Exception as e:
            self.log(f"   ❌ ffmpeg pitch shift falhou: {e}")
            return False

    def _extract_age(self, desc_lower: str) -> Optional[int]:
        """Idade mencionada na descrição de voz.

        Os padrões vivem em `tts/voice_bank.py` (é a mesma idade que decide a
        categoria da voz do banco): aqui só se delega, para não haver duas
        leituras diferentes da mesma descrição.
        """
        return voice_bank.idade_da_descricao(desc_lower)

    def _infer_gender(self, desc_lower: str) -> str:
        """Infere gênero a partir de palavras-chave na descrição."""
        female_words = ["feminin", "mulher", "female", "woman", "rapariga", "menina", "mrs", "miss", "sra", "senhora", "misteriosa"]
        male_words = ["masculin", "homem", "male", "man", "rapaz", "menino", "mr", "sr", "senhor"]

        if any(k in desc_lower for k in female_words):
            return "female"
        elif any(k in desc_lower for k in male_words):
            return "male"
        else:
            return "unknown"

    def _resolve_gender(self, desc_lower: str, gender: str = "") -> str:
        """Género em termos do motor (``female``/``male``/``unknown``).

        A descrição manda (é o que o utilizador edita); o campo ``gender`` do
        elenco só entra quando ela não diz nada. Era aqui que uma "Voz
        neutra" — tom sem expressão, sem género nenhum — caía sempre em voz
        masculina: agora o género vem do nome/ID/elenco e a descrição deixa de
        ser a única fonte.
        """
        resolved = self._infer_gender(desc_lower)
        if resolved != "unknown":
            return resolved
        # O campo pode ter sido escrito à mão no JSON ("F", "feminino",
        # "male"): normaliza-se com o mesmo vocabulário do elenco.
        from core.voice_profile import normalize_gender_field
        mapped = {"feminina": "female", "masculina": "male"}.get(
            normalize_gender_field(gender), "")
        return mapped or "unknown"

    # ═══════════════════════════════════════════════════════════════════════════
    # Utilitários
    # ═══════════════════════════════════════════════════════════════════════════

    def _write_audio(self, wavs, sr: int, out_path: str):
        """Escreve o áudio no disco, removendo automaticamente silêncio excessivo no início/fim."""
        import numpy as np
        import soundfile as sf
        
        try:
            import librosa
            # 1. Extrair o array de áudio
            audio = wavs[0] if (hasattr(wavs, '__len__') and not isinstance(wavs, np.ndarray)) else wavs
            if hasattr(audio, 'cpu'): audio = audio.cpu().numpy()
            if hasattr(audio, 'numpy'): audio = audio.numpy()

            # Garantir que é um array 1D (mono)
            if audio.ndim > 1:
                audio = np.mean(audio, axis=0)

            # 2. REMOVER SILÊNCIO EXCESSIVO (A correção para os 10-15s)
            try:
                # top_db=30 é menos agressivo que 25, preservando mais conteúdo
                audio_trimmed, _ = librosa.effects.trim(
                    audio, 
                    top_db=30, 
                    frame_length=2048, 
                    hop_length=512
                )
                audio = audio_trimmed
            except Exception as e:
                # Fallback: se o librosa falhar por algum motivo, guarda o áudio original
                self.log(f"   ⚠️ Falha ao trimar silêncio: {e}")
                return False

            # 3. Verificar se o áudio não ficou muito curto após o trim
            duration = len(audio) / sr
            if duration < 0.1:  # Menos de 100ms
                self.log(f"   ⚠️ Áudio muito curto após trim ({duration:.3f}s), usando áudio original")
                # Usar o áudio original
                audio = wavs[0] if (hasattr(wavs, '__len__') and not isinstance(wavs, np.ndarray)) else wavs
                if hasattr(audio, 'cpu'): audio = audio.cpu().numpy()
                if hasattr(audio, 'numpy'): audio = audio.numpy()
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=0)

            # 4. Guardar o ficheiro final
            sf.write(out_path, audio, sr)
            return True 
            
        except ImportError:
            # Se librosa não estiver disponível, usar método simples
            audio = wavs[0] if (hasattr(wavs, '__len__') and not isinstance(wavs, np.ndarray)) else wavs
            if hasattr(audio, 'cpu'): audio = audio.cpu().numpy()
            if hasattr(audio, 'numpy'): audio = audio.numpy()
            if audio.ndim > 1:
                audio = np.mean(audio, axis=0)
            sf.write(out_path, audio, sr)
            return True 

    def _clean_text(self, text: str) -> str:
        if getattr(settings, "TTS_PT_PT_TEXT", False):
            text = to_pt_pt(text)
        text = text.replace('\u201c', '«').replace('\u201d', '»')
        text = text.replace('"', '«').replace('"', '»')
        text = text.replace('\u2018', "'").replace('\u2019', "'")
        text = re.sub(r'[^\w\s«»\'\-.,;:!?…]', '', text, flags=re.UNICODE)
        if text and text[-1] not in '.!?…':
            text += '.'
        return text.strip()

    def create_silence(self, duration: float, filename: str) -> Path:
        """Cria um ficheiro WAV de silêncio para usar como pausa entre segmentos."""
        path = self.temp_dir / filename
        if not path.exists():
            cmd = [
                'ffmpeg', '-y', '-f', 'lavfi',
                '-i', 'anullsrc=r=24000:cl=mono',
                '-t', str(duration),
                '-c:a', 'pcm_s16le',
                str(path)
            ]
            try:
                subprocess.run(cmd, capture_output=True, check=True, timeout=30, **no_window_kwargs())
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                self.log(f"   ⚠️ Erro ao criar silêncio com ffmpeg: {e}")
                # Criar arquivo vazio como fallback
                silence = np.zeros(int(24000 * duration), dtype=np.int16)
                sf.write(str(path), silence, 24000)
        return path