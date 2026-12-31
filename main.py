from contextlib import asynccontextmanager
from copy import deepcopy
from itertools import count
from pathlib import Path
from threading import RLock

from fastapi import FastAPI, HTTPException, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator
import importlib.util


def carregar_pipeline():
    raiz = Path(__file__).resolve().parent
    arquivos = sorted(
        (arquivo for arquivo in raiz.rglob("PROJETO ETL*.py")
         if not any(parte.startswith(".") or parte == "venv" for parte in arquivo.relative_to(raiz).parts)),
        key=lambda arquivo: (len(arquivo.relative_to(raiz).parts), str(arquivo)),
    )
    if not arquivos:
        raise RuntimeError("Arquivo do pipeline ETL não encontrado.")

    spec = importlib.util.spec_from_file_location("etl_module", arquivos[0])
    if spec is None or spec.loader is None:
        raise RuntimeError("Não foi possível carregar o pipeline ETL.")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo.PipelineETLGPU()


pipeline = carregar_pipeline()
pipeline_lock = RLock()
proximo_id = count(1)


def transformar_pipeline():
    if pipeline.gpus:
        pipeline.transform()
    else:
        # O pipeline original calcula médias e extremos de uma lista não vazia.
        pipeline.metrics = {
            "total_gpus": 0,
            "preco_medio": 0,
            "benchmark_medio": 0,
            "benchmark_max": 0,
            "benchmark_min": 0,
            "categorias": {},
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global proximo_id
    pipeline.extract()
    transformar_pipeline()
    proximo_id = count(max((gpu["id"] for gpu in pipeline.gpus), default=0) + 1)
    yield

app = FastAPI(
    title="API Pipeline ETL — GPUs NVIDIA",
    description="API REST que expõe os dados processados e métricas do pipeline ETL de placas de vídeo NVIDIA.",
    version="1.0.0",
    lifespan=lifespan,
)

# Libera o acesso do seu portfólio no GitHub Pages
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://github.io",
        "http://localhost:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GPUCreate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False, extra="forbid")

    modelo: str = Field(min_length=1)
    vram_gb: int = Field(gt=0)
    preco: float = Field(gt=0)
    benchmark: float = Field(ge=0)
    ano: int = Field(gt=0)


class GPUUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False, extra="forbid")

    modelo: str | None = Field(default=None, min_length=1)
    vram_gb: int | None = Field(default=None, gt=0)
    preco: float | None = Field(default=None, gt=0)
    benchmark: float | None = Field(default=None, ge=0)
    ano: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def campos_informados_nao_podem_ser_nulos(self):
        if any(getattr(self, campo) is None for campo in self.model_fields_set):
            raise ValueError("Campos informados não podem ser nulos.")
        return self


def encontrar_gpu(gpu_id: int):
    for gpu in pipeline.gpus:
        if gpu["id"] == gpu_id:
            return gpu
    raise HTTPException(status_code=404, detail="GPU não encontrada")

@app.get("/")
def root():
    return {
        "status": "online",
        "projeto": "Pipeline ETL — GPUs NVIDIA",
        "documentacao": "/docs",
        "rotas": ["/gpus", "/metricas", "/gpus/{gpu_id}"]
    }

@app.get("/gpus")
def listar_gpus(categoria: str | None = None):
    with pipeline_lock:
        gpus = pipeline.gpus
        if categoria:
            gpus = [gpu for gpu in gpus if gpu["categoria"].casefold() == categoria.casefold()]
        return {"total": len(gpus), "gpus": deepcopy(gpus)}

@app.get("/gpus/{gpu_id}")
def buscar_gpu(gpu_id: int):
    with pipeline_lock:
        return deepcopy(encontrar_gpu(gpu_id))


@app.post("/gpus", status_code=status.HTTP_201_CREATED)
def criar_gpu(dados: GPUCreate):
    with pipeline_lock:
        gpu = {"id": next(proximo_id), **dados.model_dump()}
        pipeline.gpus.append(gpu)
        transformar_pipeline()
        return deepcopy(gpu)


@app.put("/gpus/{gpu_id}")
def atualizar_gpu(gpu_id: int, dados: GPUUpdate):
    with pipeline_lock:
        gpu = encontrar_gpu(gpu_id)
        gpu.update(dados.model_dump(exclude_unset=True))
        transformar_pipeline()
        return deepcopy(gpu)


@app.delete("/gpus/{gpu_id}", status_code=status.HTTP_204_NO_CONTENT)
def excluir_gpu(gpu_id: int):
    with pipeline_lock:
        gpu = encontrar_gpu(gpu_id)
        pipeline.gpus.remove(gpu)
        transformar_pipeline()
    return Response(status_code=status.HTTP_204_NO_CONTENT)

@app.get("/metricas")
def obter_metricas():
    with pipeline_lock:
        return deepcopy(pipeline.metrics)
