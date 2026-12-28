# core/ollama_utils.py
import asyncio
import logging
import time
import subprocess
import os
import requests
try:
    import aiohttp
except ImportError:
    aiohttp = None

logger = logging.getLogger(__name__)

# CORREÇÃO CRÍTICA: Usar 1 ano em segundos (31536000) em vez de -1.
# O Ollama (Go) tem bugs com o inteiro -1 em algumas versões, dando erro de "duration".
# 31536000 segundos = 1 ano. Garante que o modelo nunca é descarregado.
_KEEP_ALIVE = 31536000 

def ensure_ollama_server(base_url: str) -> bool:
    """
    Verifica se o servidor Ollama está a correr. 
    Se não estiver, tenta arrancá-lo automaticamente em background.
    """
    from core import llm_backend
    if llm_backend.active_backend() == llm_backend.BASALT:
        # O Basalt é outro servidor: /health e `bin\basalt.exe serve`.
        return llm_backend.ensure_basalt_server()

    try:
        # 1. Tenta comunicar com a API (timeout curto)
        requests.get(f"{base_url}/api/tags", timeout=2)
        logger.info("✅ Servidor Ollama já está em execução.")
        return True
    except requests.exceptions.Timeout:
        # BUG CORRIGIDO: só ConnectionError era apanhado. Se o Ollama estivesse
        # ocupado (a carregar um modelo de 20 GB), /api/tags podia demorar mais
        # de 2s e a app morria no arranque com ReadTimeout. Um timeout significa
        # que a porta respondeu e o servidor existe — não arrancar outra
        # instância e continuar.
        logger.warning("⚠️ Ollama respondeu devagar (timeout de 2s), mas está a correr. A continuar...")
        return True
    except requests.exceptions.ConnectionError:
        logger.warning("⚠️ Servidor Ollama não detetado. A tentar arrancar automaticamente...")
    except requests.exceptions.RequestException as e:
        logger.warning(f"⚠️ Erro ao contactar o Ollama: {e}. A tentar arrancar...")
    
    # 2. Tenta arrancar o servidor em background
    try:
        cmd = "ollama"
        # Flags para não abrir janela de consola no Windows
        creation_flags = 0
        if os.name == 'nt':
            creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            
        subprocess.Popen(
            [cmd, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags
        )
        
        # 3. Aguardar o servidor ficar pronto (até 15 segundos)
        for i in range(15):
            time.sleep(1)
            try:
                requests.get(f"{base_url}/api/tags", timeout=2)
                logger.info("✅ Servidor Ollama arrancado com sucesso pela App!")
                return True
            except requests.exceptions.Timeout:
                logger.info("✅ Servidor Ollama arrancado (ainda a carregar)...")
                return True
            except requests.exceptions.ConnectionError:
                continue
                
        logger.error("❌ O servidor Ollama não respondeu após 15s. Verifica a instalação.")
        return False
        
    except FileNotFoundError:
        logger.error("❌ Comando 'ollama' não encontrado no PATH. Instala o Ollama no sistema.")
        return False
    except Exception as e:
        # Se der erro (ex: porta já ocupada por outro processo), pode ser que já esteja a correr
        logger.debug(f"Nota ao arrancar servidor: {e}")
        try:
            requests.get(f"{base_url}/api/tags", timeout=2)
            return True # Se conseguiu conectar agora, está tudo bem
        except:
            return False

def _ensure_aiohttp():
    if aiohttp is None:
        raise ImportError(
            "O pacote 'aiohttp' é necessário para esta funcionalidade. "
            "Instale com: pip install aiohttp"
        )

# ═══════════════════════════════════════════════════════════════════════════════
# FUNÇÃO PRINCIPAL: AGUARDAR MODELO
# ═══════════════════════════════════════════════════════════════════════════════

async def wait_for_model_async(
    base_url: str,
    model_name: str,
    max_wait: int = 300,
    check_interval: int = 3,
    progress_callback=None,
    num_ctx: int = 2048,
) -> bool:
    """
    Aguarda até que o modelo Ollama esteja carregado, pronto e estável em memória.
    Se não estiver carregado, envia um prompt de aquecimento (warmup) para forçar o carregamento.

    `num_ctx` tem de ser o mesmo que a análise vai usar. O Ollama recarrega o
    modelo sempre que o contexto muda; aquecer a 2048 e analisar a 16384 custa
    um segundo carregamento completo (≈2 min num 27B).
    """
    from core import llm_backend
    if llm_backend.active_backend() == llm_backend.BASALT:
        return await _wait_for_basalt_model(
            base_url, model_name, max_wait=max_wait,
            check_interval=check_interval, progress_callback=progress_callback,
        )

    _ensure_aiohttp()
    start_time = time.time()
    last_status = None

    if progress_callback:
        progress_callback(0.05, f"A verificar/carregar {model_name}...")
    logger.info(f"⏳ A verificar / carregar modelo {model_name}...")

    # 1. Iniciar o Warmup IMEDIATAMENTE em background
    warmup_task = asyncio.create_task(
        _send_warmup_request(base_url, model_name, "Aquecimento do modelo.", num_ctx=num_ctx)
    )

    # 2. Verificação rápida se o modelo já está carregado e estável
    status = await _get_model_status(base_url, model_name)
    if status == "loaded":
        if await _test_model_ready(base_url, model_name, num_ctx=num_ctx):
            await asyncio.sleep(2)
            if await _get_model_status(base_url, model_name) == "loaded":
                if not warmup_task.done():
                    warmup_task.cancel()
                logger.info(f"✅ Modelo {model_name} já estava carregado e estável.")
                if progress_callback:
                    progress_callback(0.3, f"{model_name} pronto!")
                return True
        else:
            logger.warning("⚠️ Modelo aparece no /api/ps mas não responde. A aguardar warmup...")

    # 3. Loop de monitorização até o modelo carregar e responder
    while (time.time() - start_time) < max_wait:
        status = await _get_model_status(base_url, model_name)
        
        if status == "loaded":
            if await _test_model_ready(base_url, model_name, num_ctx=num_ctx):
                await asyncio.sleep(2)
                if await _get_model_status(base_url, model_name) == "loaded":
                    if not warmup_task.done():
                        warmup_task.cancel()
                    logger.info(f"✅ Modelo {model_name} carregado com sucesso e estável.")
                    if progress_callback:
                        progress_callback(0.3, f"{model_name} pronto!")
                    return True
            else:
                logger.info("   Modelo carregado mas ainda não responde (a processar...)")
        else:
            if status != last_status:
                logger.info(f"   Estado do modelo: {status}")
                last_status = status

        elapsed = time.time() - start_time
        progress = min(0.3, 0.05 + 0.25 * (elapsed / max_wait))
        if progress_callback:
            progress_callback(progress, f"A carregar {model_name}... ({int(elapsed)}s)")

        await asyncio.sleep(check_interval)

    logger.warning(f"⏰ Timeout: {model_name} não ficou estável em {max_wait}s. Continuando mesmo assim.")
    return False

# ═══════════════════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES (INTERNAS)
# ═══════════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════════
# BASALT: ESPERAR PELO MODELO
# ═══════════════════════════════════════════════════════════════════════════════

async def _wait_for_basalt_model(
    base_url: str,
    model_name: str,
    max_wait: int = 300,
    check_interval: int = 3,
    progress_callback=None,
) -> bool:
    """Como `wait_for_model_async`, para o servidor Basalt.

    O Basalt carrega o modelo ao primeiro pedido; `/health` diz `loaded` e
    `loading`. O pedido mínimo de warmup corre numa thread e o estado é lido
    até o modelo ficar pronto (ou acabar o tempo).
    """
    from core import llm_backend

    start_time = time.time()
    if progress_callback:
        progress_callback(0.05, f"A verificar/carregar {model_name}...")
    logger.info(f"⏳ A verificar / carregar modelo {model_name} no Basalt...")

    warmup_task = asyncio.create_task(
        asyncio.to_thread(llm_backend.basalt_warmup, model_name, 600)
    )
    try:
        while (time.time() - start_time) < max_wait:
            health = await asyncio.to_thread(llm_backend.basalt_health)
            if health is not None and health.get("loaded"):
                if progress_callback:
                    progress_callback(0.3, f"{model_name} pronto!")
                logger.info(f"✅ Modelo {model_name} carregado no Basalt.")
                return True
            elapsed = time.time() - start_time
            progress = min(0.3, 0.05 + 0.25 * (elapsed / max_wait))
            if progress_callback:
                progress_callback(progress, f"A carregar {model_name}... ({int(elapsed)}s)")
            await asyncio.sleep(check_interval)
        logger.warning(
            f"⏰ Timeout: {model_name} não ficou pronto em {max_wait}s. "
            "Continuando mesmo assim."
        )
        return False
    finally:
        if not warmup_task.done():
            warmup_task.cancel()


async def _get_model_status(base_url: str, model_name: str) -> str:
    """
    Consulta /api/ps para saber se o modelo está carregado.
    Retorna: 'loaded', 'unloaded' ou 'error'.
    """
    _ensure_aiohttp()
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{base_url}/api/ps", timeout=aiohttp.ClientTimeout(total=10)) as resp:
                if resp.status != 200:
                    return "error"
                data = await resp.json()
                models = data.get("models", [])
                for m in models:
                    if m.get("name") == model_name or m.get("name", "").startswith(model_name):
                        return "loaded"
                return "unloaded"
    except Exception as e:
        logger.debug(f"Erro ao consultar /api/ps: {e}")
        return "error"

async def _test_model_ready(base_url: str, model_name: str, num_ctx: int = 2048) -> bool:
    """
    Envia um pedido de geração mínimo para verificar se o modelo responde.
    - keep_alive=-1 (inteiro) impede o Ollama de descarregar o modelo.
    - Usa /api/generate para evitar erro 400.
    """
    _ensure_aiohttp()
    try:
        async with aiohttp.ClientSession() as session:
            payload = {
                "model": model_name,
                "prompt": "Teste",
                "stream": False,
                "think": False,
                "keep_alive": _KEEP_ALIVE,  # INTEIRO -1 (Corrigido)
                "options": {
                    "num_predict": 1,
                    "num_ctx": num_ctx
                }
            }
            timeout = aiohttp.ClientTimeout(total=60)
            
            async with session.post(
                f"{base_url}/api/generate",
                json=payload,
                timeout=timeout
            ) as resp:
                if resp.status == 200:
                    return True
                
                text = await resp.text()
                logger.debug(f"Teste de prontidão falhou: {resp.status} - {text[:200]}")
                return False
                
    except asyncio.TimeoutError:
        logger.debug("Timeout no teste de prontidão.")
        return False
    except Exception as e:
        logger.debug(f"Erro de exceção no teste de prontidão: {e}")
        return False

async def _send_warmup_request(base_url: str, model_name: str, prompt: str, num_ctx: int = 2048):
    """
    Envia uma requisição de geração para forçar o carregamento do modelo.
    - keep_alive=-1 (inteiro) mantém o modelo em memória.
    """
    _ensure_aiohttp()
    try:
        async with aiohttp.ClientSession() as session:
            payload = {
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": _KEEP_ALIVE,  # INTEIRO -1 (Corrigido)
                "options": {
                    "num_predict": 1,
                    "num_ctx": num_ctx
                }
            }
            timeout = aiohttp.ClientTimeout(total=600)
            
            async with session.post(
                f"{base_url}/api/generate",
                json=payload,
                timeout=timeout
            ) as resp:
                if resp.status == 200:
                    logger.debug("✅ Warmup request concluída com sucesso.")
                else:
                    text = await resp.text()
                    logger.warning(f"⚠️ Warmup falhou: {resp.status} - {text[:200]}")
                    
    except asyncio.CancelledError:
        logger.debug("Warmup cancelado (modelo já estava pronto).")
    except asyncio.TimeoutError:
        logger.warning("⏰ Timeout no warmup (demorou mais de 10 minutos).")
    except Exception as e:
        logger.warning(f"❌ Erro inesperado no warmup: {e}")