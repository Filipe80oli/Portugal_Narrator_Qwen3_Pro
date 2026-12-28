# tts/vram_manager.py
# ─── Gestão de VRAM: Ollama unload + carregamento seletivo de modelos TTS ─────

import gc
import logging

logger = logging.getLogger(__name__)


# ─── Ollama ───────────────────────────────────────────────────────────────────

def unload_ollama(ollama_base_url: str, model_name: str, log_fn=None) -> bool:
    """
    Força o motor local ativo (Ollama ou Basalt) a libertar a VRAM do modelo
    carregado. No Ollama usa keep_alive=0; no Basalt o adaptador chama
    /v1/unload. Retorna True se bem-sucedido.
    """
    log = log_fn or logger.info
    try:
        from core import llm_backend
        label = llm_backend.backend_label()
        log(f"🧹 A libertar VRAM do {label} ({model_name})...")
        r = llm_backend.llm_post(
            f"{ollama_base_url}/api/generate",
            json={"model": model_name, "keep_alive": 0},
            timeout=30,
        )
        if r.status_code in (200, 204):
            log(f"✅ {label} VRAM libertada.")
            return True
        else:
            log(f"⚠️ {label} respondeu {r.status_code} ao unload.")
            return False
    except Exception as e:
        log(f"⚠️ Não foi possível descarregar o modelo: {e}")
        return False


# ─── TTS ─────────────────────────────────────────────────────────────────────

def release_model(model_attr: str, engine, log_fn=None) -> None:
    """
    Liberta um modelo TTS da VRAM e força o garbage collector.
    `model_attr`: "model_base" ou "model_design"
    """
    log = log_fn or logger.info
    model = getattr(engine, model_attr, None)
    if model is None:
        return
    log(f"🧹 A libertar modelo TTS '{model_attr}' da VRAM...")
    try:
        # Mover para CPU antes de apagar (evita fragmentação)
        if hasattr(model, "to"):
            model.to("cpu")
    except Exception:
        pass
    setattr(engine, model_attr, None)
    del model
    gc.collect()
    # Sem torch instalado (testes, ambientes mínimos) a limpeza de VRAM não
    # se aplica; libertar o modelo não pode falhar só por isso.
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass
    log(f"✅ '{model_attr}' libertado.")


def log_vram(log_fn=None) -> None:
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            used = (total - free) // (1024 * 1024)
            tot  = total // (1024 * 1024)
            log  = log_fn or logger.info
            log(f"   💾 VRAM: {used} MB usados / {tot} MB total  "
                f"({free//(1024*1024)} MB livres)")
    except Exception:
        pass
