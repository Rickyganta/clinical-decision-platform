# Clinical Decision Platform

Kafka → MinIO lakehouse pipeline for 30-day hospital readmission risk. Synthetic MIMIC-IV vitals, no PhysioNet account needed. Runs locally with Docker.

**Repo:** https://github.com/Rickyganta/clinical-decision-platform

## Architecture

```mermaid
flowchart TD
    P[Stream Producer] -->|patient.vitals.raw| K[Kafka]
    K --> C[Consumer]
    C -->|Parquet| M[(MinIO Bronze)]
    M --> S[PySpark Features]
    S --> FS[(MinIO Silver)]
    A[Airflow] --> S
    FS --> API[FastAPI]
    API --> Client[Client]
    FS --> D[Drift Detector]
    D --> T[train.py]
    T --> API
```

**Stack:** Kafka, MinIO, PySpark, Airflow, FastAPI, scikit-learn. K8s manifests in `serving/k8s/`.

## Run it

```bash
git clone https://github.com/Rickyganta/clinical-decision-platform.git
cd clinical-decision-platform
docker compose up --build -d
```

| Service | URL |
|---------|-----|
| API docs | http://localhost:8000/docs |
| Airflow | http://localhost:8081 (admin / admin) |
| Kafka UI | http://localhost:8080 |
| MinIO | http://localhost:9001 |

After a couple minutes of streaming, build silver features:

```bash
docker exec cdp-airflow-scheduler \
  python -m processing.spark_transform --processing-date $(date +%Y-%m-%d)
```

Train and restart serving:

```bash
docker exec cdp-serving-api python -m mlops.train
docker compose restart serving-api
```

Example prediction:

```bash
curl -X POST http://localhost:8000/v1/predict-readmission \
  -H "Content-Type: application/json" \
  -d '{"subject_id":10001,"hadm_id":20001,"stay_id":30001,"vitals":{"heart_rate":102,"spo2":93,"systolic_bp":145}}'
```

Drift check:

```bash
docker exec cdp-serving-api python -m mlops.drift_detector
```

## Layout

```
config/           settings.yaml
cdp/              shared config, schemas, clients
streaming/        Kafka producer + consumer
processing/       Spark job + feature store
orchestration/    Airflow DAGs
serving/          FastAPI + k8s yaml
mlops/            train.py, drift_detector.py
models/           model.pkl lands here after training
```

## Notes

**Spark vs Pandas at serve time** — batch features are computed in Spark/Airflow. The API reads pre-built silver Parquet through `PandasFeatureStoreClient` so we don't spin up a Spark session per request.

**Kafka offsets** — consumer buffers up to 1000 events or 10s, writes Parquet to MinIO, then commits offsets. If MinIO write fails, offsets stay put.

**Drift** — `drift_detector.py` runs KS tests on silver features vs the training baseline. p < 0.05 logs a warning and prints a retrain payload.

Config lives in `config/settings.yaml`. Override with env vars (`MINIO_ENDPOINT`, etc.) — see `.env.example`. Defaults in docker-compose are for local dev only.

## License

MIT
