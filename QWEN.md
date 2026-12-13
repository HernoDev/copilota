<<<<<<< HEAD
# Copilota - Local Code Assistant with RAG

## Project Overview

**Copilota** is a local code assistant that uses Retrieval-Augmented Generation (RAG) to answer questions about codebases. It supports multiple programming languages through tree-sitter parsers and stores code embeddings in a local ChromaDB vector database.

### Key Features

- **Multi-language support**: Python, JavaScript/TypeScript, PHP, Go, Rust (extensible to 30+ languages via tree-sitter)
- **Local-first**: All processing happens locally - no cloud dependencies
- **Git-aware**: Indexes tracked files from Git repositories
- **Dual LLM mode**: Mock mode for testing (no server needed) or real Ollama integration
- **Extensible architecture**: Easy to add new languages or LLM providers

### Architecture

```
src/copilota/
├── cli.py              # Click-based CLI interface
├── config.py           # YAML configuration loading
├── core/
│   ├── embedder.py     # Embedding generation (sentence-transformers or mock)
│   ├── indexer.py      # Orchestrates: git repo → parser → chunks → vector DB
│   ├── rag.py          # RAG pipeline: retriever + LLM → answer
│   └── retriever.py    # Vector search with filters
├── llm/
│   ├── base.py         # Abstract LLM interface
│   ├── factory.py      # Factory pattern for LLM creation
│   ├── ollama.py       # Stub LLM (test mode, no server)
│   └── ollama_real.py  # Real Ollama HTTP client
├── parser/
│   ├── base.py         # BaseParser abstract class
│   ├── registry.py     # ParserRegistry for dynamic registration
│   ├── python.py       # Python parser
│   ├── javascript.py   # JavaScript/TypeScript parser
│   ├── php.py          # PHP parser
│   ├── go.py           # Go parser
│   └── rust.py         # Rust parser
└── storage/
    ├── models.py       # ASTNode, CodeChunk, NodeType dataclasses
    └── vector_db.py    # ChromaDB wrapper
```

## Building and Running

### Installation

```bash
# Clone and install locally
=======
# Copilota - Contexto del Proyecto

## Resumen del Proyecto

**Copilota** es un asistente de codigo local que utiliza Retrieval Augmented Generation (RAG) para responder preguntas sobre codigo indexado. Soporta multiples lenguajes de programacion (Python, JavaScript/TypeScript, PHP, Go, Rust) y permite:

- Indexar repositorios Git
- Buscar fragmentos de codigo relevantes mediante busqueda vectorial
- Responder preguntas sobre el codigo usando un LLM local (Ollama)

### Tecnologias Clave

| Capa | Tecnologia |
|------|------------|
| Parsing | tree-sitter (30+ lenguajes) |
| Vector DB | ChromaDB (local, persistente) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) o mock |
| LLM | Ollama (configurable, extensible) |
| CLI | Click + Rich |
| Config | YAML (pyyaml) |

### Arquitectura

```
src/copilota/
├── cli.py              # CLI (Click)
├── config.py           # Carga de configuracion YAML
├── core/
│   ├── embedder.py     # Generador de embeddings
│   ├── indexer.py      # Orquesta: git repo → parser → chunks → vector DB
│   ├── rag.py          # Pipeline RAG: retriever + LLM → respuesta
│   └── retriever.py    # Busqueda vectorial con filtros
├── llm/
│   ├── base.py         # Interfaz LLM (abstracta)
│   ├── factory.py      # Factory: crea el LLM correcto segun config
│   ├── ollama.py       # Stub LLM (modo test, sin servidor)
│   └── ollama_real.py  # Ollama real (HTTP a API local)
├── parser/
│   ├── base.py         # Interfaz BaseParser
│   ├── registry.py     # ParserRegistry (registro dinamico)
│   ├── python.py       # Parser Python
│   ├── javascript.py   # Parser JS/TS
│   ├── php.py          # Parser PHP
│   ├── go.py           # Parser Go
│   └── rust.py         # Parser Rust
└── storage/
    ├── models.py       # ASTNode, CodeChunk, NodeType
    └── vector_db.py    # Wrapper ChromaDB
config/
└── default.yaml        # Configuracion por defecto
```

---

## Construccion y Ejecucion

### Instalacion

```bash
# Clonar y activar entorno virtual
>>>>>>> db90d40305eaa472718595b90050d29e589c6267
git clone https://github.com/HernoDev/copilota.git
cd copilota
python3 -m venv venv
source venv/bin/activate
<<<<<<< HEAD
pip install -e .
pip install -e ".[dev]"  # for development with tests/linters

# Or install directly from GitHub
pip install git+https://github.com/HernoDev/copilota.git
```

#### Standalone installer (taskrunner / RAG use)

`install.sh` sets up a dedicated, non-editable install in `~/.local/copilota`
(own venv), verifies the binary, and wires the taskrunner's `.config`
(`COPILOTA_PATH`) if taskrunner is installed. Idempotent — re-run it to
update the install after code changes:

```bash
./install.sh                        # installs to ~/.local/copilota
COPILOTA_HOME=/other/prefix ./install.sh
```

### Commands

```bash
# Index a repository
copilota index /path/to/repo --mock-embeddings

# Search for relevant code
copilota search "how auth works" --mock-embeddings
copilota search "database connection" -l python -k 10 --mock-embeddings

# Ask questions (RAG)
copilota ask "How does the login system work?" --mock-embeddings

# Show info
copilota info --mock-embeddings
```

### Configuration

The `config/default.yaml` controls LLM behavior:

```yaml
llm:
  enabled: false          # false = mock mode, true = real LLM
  provider: ollama
  model: qwen2.5-coder
  base_url: http://localhost
  port: 11434
  temperature: 0.7
  max_tokens: 2048
```

**Mock mode** (default): Uses hash-based embeddings and stub LLM responses. No external services needed.

**Real mode**: Requires Ollama running locally with the specified model.

### Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=src/copilota

# Lint with ruff
ruff check src/
```

## Development Conventions

### Code Style

- **Formatter**: Black-compatible (line length 100)
- **Linter**: Ruff with rules E, F, I
- **Type hints**: Required for all new code
- **Docstrings**: Use triple-quoted strings at module/class/function level

### Testing Practices

- **Unit tests**: Located in `tests/` directory
- **Async support**: Uses `pytest-asyncio` with `asyncio_mode = "auto"`
- **Mock-first**: Tests use mock embeddings by default (no model downloads)
- **Coverage**: Aim for high coverage on core logic

### Adding New Languages

1. Create `src/copilota/parser/newlang.py` extending `BaseParser`
2. Install tree-sitter grammar: `pip install tree-sitter-newlang`
3. Import in `cli.py` `_import_parsers()` function
4. Register via `@ParserRegistry.register` decorator

### Adding New LLM Providers

1. Create `src/copilota/llm/newprovider.py` implementing `BaseLLM`
2. Register in `llm/factory.py` `create_llm()` function
3. Add provider name to config options

### Key Design Patterns

- **Factory Pattern**: LLM creation via `create_llm()` factory function
- **Registry Pattern**: Parsers registered dynamically via `ParserRegistry`
- **Strategy Pattern**: Embedding generation (mock vs real)
- **Repository Pattern**: VectorStore abstracts ChromaDB operations

## Tech Stack

| Layer | Technology |
|-------|-------|
| Parsing | tree-sitter (language grammars) |
| Vector DB | ChromaDB (local, persistent) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Ollama (configurable, extensible) |
| CLI | Click + Rich |
| Config | YAML (pyyaml) |
| Tests | pytest, pytest-asyncio |
| Linting | Ruff |

## Important Files

- `src/copilota/cli.py`: Main CLI entry point with all commands
- `src/copilota/config.py`: Configuration loading and validation
- `src/copilota/core/rag.py`: RAG pipeline orchestration
- `src/copilota/core/indexer.py`: Repository indexing logic
- `src/copilota/parser/registry.py`: Parser registration and lookup
- `src/copilota/llm/factory.py`: LLM provider factory
- `config/default.yaml`: Default configuration values

## Current Status

- **Version**: 0.2.0
- **Test suite**: 26 tests passing
- **Supported languages**: Python, JavaScript, TypeScript, PHP, Go, Rust
- **LLM providers**: Ollama (mock + real modes)
=======

# Instalar dependencias
pip install -e .
pip install -e ".[dev]"  # dependencias de desarrollo
```

### Comandos de la CLI

```bash
# Indexar un repositorio
copilota index /path/to/repo --mock-embeddings

# Buscar codigo relevante
copilota search "como funciona auth" --mock-embeddings
copilota search "database connection" -l python -k 10 --mock-embeddings

# Preguntar con RAG
copilota ask "Como funciona el sistema de login?" --mock-embeddings

# Ver informacion del indice
copilota info --mock-embeddings
```

### Ejecucion de Tests

```bash
python -m pytest tests/ -v
```

---

## Convenciones de Desarrollo

### Estilo de Codigo

- **Formateo**: No hay configuracion de black o isort explicita; se usa ruff para linting.
- **Longitud de linea**: 100 caracteres (definido en pyproject.toml).
- **Linting**: ruff con reglas E (pycodestyle), F (pyflakes), I (isort).

### Patrones de Diseno

1. **Registro Dinamico de Parsers**: Los parsers se registran mediante decorador @ParserRegistry.register para descubrimiento automatico.

2. **Factory Pattern**: La clase create_llm() en llm/factory.py crea instancias de LLM segun la configuracion.

3. **Strategy Pattern**: Los parsers implementan BaseParser con metodos abstractos parse_file() y get_chunk_text().

4. **Mock/Real Dual Mode**: El sistema soporta tanto embeddings mock (para testing) como reales (sentence-transformers).

### Pruebas

- Los tests estan en tests/ y usan pytest.
- Se usa pytest-asyncio para tests asincronos.
- Los tests deben pasar antes de cualquier cambio significativo.

### Configuracion

- El archivo config/default.yaml controla la configuracion del LLM.
- Por defecto, llm.enabled = false usa un stub de prueba.
- Para usar LLM real, establecer llm.enabled = true y configurar provider, model, base_url.

---

## Extensibilidad

### Agregar un Nuevo Lenguaje

1. Crear un parser en src/copilota/parser/mi_lenguaje.py que implemente BaseParser.
2. Instalar el grammar de tree-sitter: pip install tree-sitter-mylang.
3. Importar en src/copilota/cli.py dentro de _import_parsers().

### Agregar un Nuevo Proveedor LLM

1. Crear src/copilota/llm/mi_proveedor.py que implemente BaseLLM.
2. Registrar en src/copilota/llm/factory.py dentro de create_llm().
3. Configurar en config/default.yaml con provider: mi_proveedor.

---

## Notas Importantes

### Modo Mock vs Modo Real

- **Mock** (--mock-embeddings): Usa vectores hash en vez de sentence-transformers. Ideal para testing sin descargar modelos.
- **Real**: Requiere sentence-transformers y ollama con el modelo especificado en la config.

### Seguridad

- Nunca exponer credenciales o API keys en el codigo.
- El LLM real usa Ollama local; no hay exposicion a servicios externos si se configura correctamente.

### Git

- El proyecto esta versionado con Git.
- Los cambios deben estar probados antes de hacer commit.
- Revisar git status y git diff antes de cada commit.

---

## Recursos

- **README**: README_es.md (documentacion en español)
- **Configuracion**: config/default.yaml
- **Tests**: tests/
>>>>>>> db90d40305eaa472718595b90050d29e589c6267
