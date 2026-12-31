from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import importlib.util
import glob
import os

app = FastAPI(
    title="API Pipeline ETL — GPUs NVIDIA",
    description="API REST que expõe os dados processados e métricas do pipeline ETL de placas de vídeo NVIDIA.",
    version="1.0.0"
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

# Localiza e carrega automaticamente o arquivo do seu pipeline na subpasta
arquivos_py = [f for f in glob.glob("**/*.py", recursive=True) if os.path.basename(f) != "main.py"]
if not arquivos_py:
    raise RuntimeError("Arquivo do pipeline ETL não encontrado.")

spec = importlib.util.spec_from_file_location("etl_module", arquivos_py[0])
etl_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(etl_module)

def executar_pipeline():
    pipeline = etl_module.PipelineETLGPU()
    pipeline.extract()
    pipeline.transform()
    return pipeline

@app.get("/")
def root():
    return {
        "status": "online",
        "projeto": "Pipeline ETL — GPUs NVIDIA",
        "documentacao": "/docs",
        "rotas": ["/gpus", "/metricas", "/gpus/{gpu_id}"]
    }

@app.get("/gpus")
def listar_gpus(categoria: str = None):
    pipeline = executar_pipeline()
    gpus = pipeline.gpus
    if categoria:
        gpus = [g for g in gpus if g["categoria"].lower() == categoria.lower()]
    return {"total": len(gpus), "gpus": gpus}

@app.get("/gpus/{gpu_id}")
def buscar_gpu(gpu_id: int):
    pipeline = executar_pipeline()
    for gpu in pipeline.gpus:
        if gpu["id"] == gpu_id:
            return gpu
    raise HTTPException(status_code=404, detail="GPU não encontrada")

@app.get("/metricas")
def obter_metricas():
    pipeline = executar_pipeline()
    return pipeline.metrics
