from __future__ import annotations

import os
import sys
import sysconfig
from pathlib import Path
from types import ModuleType
from typing import Iterable, Mapping

DEFAULT_SUMO_BACKEND = "libsumo"
SUMO_BACKENDS = ("external_traci", "libsumo")
SUMO_BACKEND_ENV_VAR = "FORMAL_RUNTIME_SUMO_BACKEND"
LIBSUMO_SITE_PACKAGES_ENV_VAR = "FORMAL_RUNTIME_LIBSUMO_SITE_PACKAGES"
LIBSUMO_AS_TRACI_ENV_VAR = "LIBSUMO_AS_TRACI"
DEFAULT_LIBSUMO_ENV_CANDIDATES: tuple[str, ...] = ()


class SumoBackendUnavailableError(RuntimeError):
    """Raised when a requested SUMO backend cannot be imported or started."""


def normalize_sumo_backend(value: str | None) -> str:
    backend = str(value or DEFAULT_SUMO_BACKEND).strip().lower()
    if backend not in SUMO_BACKENDS:
        raise ValueError(
            f"Unsupported sumo_backend: {value!r}. Expected one of {SUMO_BACKENDS}."
        )
    return backend


def _site_packages_for_env(env_name: str) -> Path:
    version_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return Path.home() / "conda38" / "envs" / str(env_name) / "lib" / version_dir / "site-packages"


def _site_packages_for_current_python() -> Path:
    return Path(sysconfig.get_path("purelib"))


def _looks_like_sumo_home(path: Path) -> bool:
    return (path / "tools" / "traci" / "__init__.py").is_file() and (path / "data" / "xsd").is_dir()


def resolve_eclipse_sumo_home(env: Mapping[str, str] | None = None) -> str | None:
    search_roots = [_site_packages_for_current_python()]
    libsumo_site = resolve_libsumo_site_packages(env)
    if libsumo_site:
        search_roots.append(Path(libsumo_site))
    for site_packages in search_roots:
        candidate = Path(site_packages).expanduser() / "sumo"
        if _looks_like_sumo_home(candidate):
            return candidate.as_posix()
    env_map = os.environ if env is None else env
    existing_text = str(env_map.get("SUMO_HOME", "")).strip()
    if existing_text:
        existing = Path(existing_text).expanduser()
        if _looks_like_sumo_home(existing):
            return existing.as_posix()
    return None


def _looks_like_libsumo_site_packages(path: Path) -> bool:
    libsumo_dir = path / "libsumo"
    native_module_candidates = ("_libsumo.so", "_libsumo.pyd")
    return (libsumo_dir / "__init__.py").is_file() and any(
        (libsumo_dir / name).is_file() for name in native_module_candidates
    )


def _split_pythonpath(value: str | None) -> list[str]:
    return [segment for segment in str(value or "").split(os.pathsep) if segment]


def _join_pythonpath(parts: list[str]) -> str:
    unique_parts: list[str] = []
    for part in parts:
        if part and part not in unique_parts:
            unique_parts.append(part)
    return os.pathsep.join(unique_parts)


def _iter_libsumo_site_packages_candidates(env: Mapping[str, str] | None = None) -> list[str]:
    env_map = os.environ if env is None else env
    explicit = str(env_map.get(LIBSUMO_SITE_PACKAGES_ENV_VAR, "")).strip()
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    candidates.append(_site_packages_for_current_python().as_posix())
    candidates.extend(_site_packages_for_env(name).as_posix() for name in DEFAULT_LIBSUMO_ENV_CANDIDATES)
    return _split_pythonpath(_join_pythonpath(candidates))


def resolve_libsumo_site_packages(env: Mapping[str, str] | None = None) -> str | None:
    for candidate in _iter_libsumo_site_packages_candidates(env):
        resolved = Path(candidate).expanduser()
        if _looks_like_libsumo_site_packages(resolved):
            return resolved.as_posix()
    return None


def _prepend_pythonpath(path: str, pythonpath: str | None) -> str:
    parts = _split_pythonpath(pythonpath)
    if path in parts:
        parts.remove(path)
    parts.insert(0, path)
    return _join_pythonpath(parts)


def _remove_known_libsumo_paths(pythonpath: str | None, env: Mapping[str, str] | None = None) -> str:
    blocked = set(_iter_libsumo_site_packages_candidates(env))
    return _join_pythonpath([part for part in _split_pythonpath(pythonpath) if part not in blocked])


def build_backend_environment(
    sumo_backend: str = DEFAULT_SUMO_BACKEND,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    backend = normalize_sumo_backend(sumo_backend)
    env = dict(os.environ if base_env is None else base_env)
    env[SUMO_BACKEND_ENV_VAR] = backend
    if backend != "libsumo":
        env.pop(LIBSUMO_AS_TRACI_ENV_VAR, None)
        env.pop(LIBSUMO_SITE_PACKAGES_ENV_VAR, None)
        env["PYTHONPATH"] = _remove_known_libsumo_paths(env.get("PYTHONPATH"), env)
        return env

    site_packages = resolve_libsumo_site_packages(env)
    if not site_packages:
        raise SumoBackendUnavailableError(
            "libsumo backend requested but no compatible libsumo site-packages were found."
        )
    env[LIBSUMO_SITE_PACKAGES_ENV_VAR] = site_packages
    env[LIBSUMO_AS_TRACI_ENV_VAR] = "1"
    sumo_home = resolve_eclipse_sumo_home(env)
    if sumo_home:
        env["SUMO_HOME"] = sumo_home
    env["PYTHONPATH"] = _prepend_pythonpath(site_packages, env.get("PYTHONPATH"))
    return env


def prepare_runtime_for_backend(
    sumo_backend: str = DEFAULT_SUMO_BACKEND,
    *,
    env: dict[str, str] | None = None,
    sys_path: list[str] | None = None,
) -> str:
    backend = normalize_sumo_backend(sumo_backend)
    if backend != "libsumo":
        return backend

    env_map = os.environ if env is None else env
    site_packages = resolve_libsumo_site_packages(env_map)
    if not site_packages:
        raise SumoBackendUnavailableError(
            "libsumo backend requested but no compatible libsumo site-packages were found."
        )
    env_map[SUMO_BACKEND_ENV_VAR] = backend
    env_map[LIBSUMO_SITE_PACKAGES_ENV_VAR] = site_packages
    env_map[LIBSUMO_AS_TRACI_ENV_VAR] = "1"
    sumo_home = resolve_eclipse_sumo_home(env_map)
    if sumo_home:
        env_map["SUMO_HOME"] = sumo_home
    env_map["PYTHONPATH"] = _prepend_pythonpath(site_packages, env_map.get("PYTHONPATH"))
    target_sys_path = sys.path if sys_path is None else sys_path
    if site_packages not in target_sys_path:
        target_sys_path.insert(0, site_packages)
    return backend


def _bootstrap_backend_from_env() -> None:
    requested_backend = os.environ.get(SUMO_BACKEND_ENV_VAR)
    if not requested_backend:
        return
    prepare_runtime_for_backend(requested_backend)


_ACTIVE_TRACI_MODULE: ModuleType | None = None


def get_traci_module(sumo_backend: str = DEFAULT_SUMO_BACKEND) -> ModuleType:
    backend = normalize_sumo_backend(sumo_backend)
    if backend == "libsumo":
        try:
            prepare_runtime_for_backend(backend)
            import libsumo as traci_module
        except (ImportError, SumoBackendUnavailableError) as exc:
            raise SumoBackendUnavailableError(
                "libsumo backend requested but libsumo is unavailable."
            ) from exc
        return traci_module

    import traci as traci_module

    return traci_module


def get_active_traci_module() -> ModuleType:
    if _ACTIVE_TRACI_MODULE is not None:
        return _ACTIVE_TRACI_MODULE
    return get_traci_module(os.environ.get(SUMO_BACKEND_ENV_VAR, DEFAULT_SUMO_BACKEND))


class BackendTraCIProxy:
    def __getattr__(self, name: str):
        return getattr(get_active_traci_module(), name)


BACKEND_TRACI_PROXY = BackendTraCIProxy()


def start_sumo(command: Iterable[str], sumo_backend: str = DEFAULT_SUMO_BACKEND) -> ModuleType:
    global _ACTIVE_TRACI_MODULE
    traci_module = get_traci_module(sumo_backend)
    traci_module.start(list(command))
    _ACTIVE_TRACI_MODULE = traci_module
    return traci_module


def close_sumo(traci_module: ModuleType) -> None:
    global _ACTIVE_TRACI_MODULE
    try:
        traci_module.close()
    finally:
        if _ACTIVE_TRACI_MODULE is traci_module:
            _ACTIVE_TRACI_MODULE = None


def is_sumo_loaded(traci_module: ModuleType) -> bool:
    is_loaded = getattr(traci_module, "isLoaded", None)
    if not callable(is_loaded):
        return False
    try:
        return bool(is_loaded())
    except Exception:
        return False


_bootstrap_backend_from_env()
